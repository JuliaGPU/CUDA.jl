using BFloat16s
using CUDACore: LLVM, GPUCompiler
using SIMD

# Call the intrinsics directly, as not all scalar overlays use them.

llvm_type(::Type{Float16}) = "half"
llvm_type(::Type{BFloat16}) = "bfloat"
llvm_type(::Type{Float32}) = "float"
llvm_type(::Type{Float64}) = "double"
llvm_suffix(::Type{Float16}) = "f16"
llvm_suffix(::Type{BFloat16}) = "bf16"
llvm_suffix(::Type{Float32}) = "f32"
llvm_suffix(::Type{Float64}) = "f64"

# Call `llvm.op` on `N` lanes. `sincos` stores N sines followed by N cosines. Pass values in
# memory, so that this also works for BFloat16 on Julia versions that represent it as `i16`.
@generated function intrinsic_kernel(output::CuDeviceVector{T}, input::CuDeviceVector{T},
                                     ::Val{op}, ::Val{N}, ::Val{flags}) where {T,op,N,flags}
    typ = N == 1 ? llvm_type(T) : "<$N x $(llvm_type(T))>"
    name = "llvm.$op.$(N == 1 ? "" : "v$N")$(llvm_suffix(T))"
    params, args = if op === :powi
        "$typ, i32", "$typ %x, i32 3"
    elseif op in (:pow, :atan2)
        "$typ, $typ", "$typ %x, $typ %x"
    else
        typ, "$typ %x"
    end
    name *= op === :powi ? ".i32" : ""
    result = op === :sincos ? "{$typ, $typ}" : typ
    store = op === :sincos ? """
        %sine = extractvalue $result %y, 0
        %cosine = extractvalue $result %y, 1
        store $typ %sine, $typ* %out, align $(sizeof(T))
        %out2 = getelementptr $typ, $typ* %out, i64 1
        store $typ %cosine, $typ* %out2, align $(sizeof(T))""" :
        "store $typ %y, $typ* %out, align $(sizeof(T))"
    ir = """
        declare $result @$name($params)
        define void @entry(i64 %output, i64 %input) #0 {
            %in = inttoptr i64 %input to $typ*
            %out = inttoptr i64 %output to $typ*
            %x = load $typ, $typ* %in, align $(sizeof(T))
            %y = call $flags $result @$name($args)
            $store
            ret void
        }
        attributes #0 = { alwaysinline }"""
    Base.libllvm_version >= v"17" && (ir = replace(ir, "$typ*" => "ptr"))
    quote
        i = (threadIdx().x - 1) * $N + (blockIdx().x - 1) * blockDim().x * $N
        stride = $(op === :sincos ? 2 : 1)
        Base.llvmcall(($ir, "entry"), Cvoid, Tuple{Int64,Int64},
                      reinterpret(Int64, pointer(output)) + i * stride * $(sizeof(T)),
                      reinterpret(Int64, pointer(input)) + i * $(sizeof(T)))
        return
    end
end

function call_intrinsic(op, xs::Vector{T}; width=1, flags="") where {T}
    input = CuArray(xs)
    output = similar(input, op === :sincos ? 2length(xs) : length(xs))
    n = length(xs) ÷ width
    @cuda threads=min(n, 256) blocks=cld(n, 256) intrinsic_kernel(output, input, Val(op),
                                                                 Val(width), Val(Symbol(flags)))
    return Array(output)
end

has_intrinsic(op) = tryparse(LLVM.Intrinsic, "llvm.$op") !== nothing

# what scalar device code computes. most half-precision functions are computed in Float32.
reference(::Val{op}, x) where {op} = getfield(Base, op)(x)
reference(::Val{:pow}, x) = x^x
reference(::Val{:atan2}, x) = atan(x, x)
reference(::Val{:powi}, x::Union{Float32,Float64}) = CUDACore.powi(x, Int32(3))
const half_ops = (:exp, :exp2, :exp10, :log, :log2, :log10)
@generated reference_type(::Type{T}, ::Val{op}) where {T,op} =
    sizeof(T) == 2 && op ∉ half_ops ? Float32 : T
function reference_kernel(output, input, ::Val{op}) where {op}
    i = threadIdx().x
    x = reference_type(eltype(input), Val(op))(input[i])
    @inbounds output[i] = eltype(output)(reference(Val(op), x))
    return
end
function call_reference(op, xs)
    op === :sincos && return vcat(call_reference(:sin, xs), call_reference(:cos, xs))
    input = CuArray(xs)
    output = similar(input)
    @cuda threads=length(xs) reference_kernel(output, input, Val(op))
    return Array(output)
end

@testset "$T" for T in (Float16, BFloat16, Float32, Float64)
    xs = T[0.25, 0.5, 0.625, 0.75]
    @testset "$op" for op in values(CUDACore.MATH_INTRINSICS)
        has_intrinsic(op) || continue
        expected = call_reference(op, xs)
        # the scalar version interleaves the results of `sincos`
        interleaved = op === :sincos ? vec(permutedims(reshape(expected, :, 2))) : expected
        @test call_intrinsic(op, xs) == interleaved
        @test call_intrinsic(op, xs; width=4) == expected
        rtol = T in (Float16, BFloat16) ? 0.02 : 1e-4
        @test call_intrinsic(op, xs; flags="afn") ≈ interleaved rtol=rtol
        @test call_intrinsic(op, xs; width=4, flags="afn") ≈ expected rtol=rtol
    end
    @testset "negative base" begin
        @test call_intrinsic(:powi, T[-2]; flags="afn") == T[-8]
        @test call_intrinsic(:pow, T[-2]; flags="afn") == T[0.25]
    end
end

@testset "fast versions" begin
    # `afn` selects libdevice's fast version, which rounds differently
    xs = collect(range(0.1f0, 10f0; length=256))
    fast = Array((x -> @fastmath exp(x)).(CuArray(xs)))
    @test fast != Array(exp.(CuArray(xs)))
    @test call_intrinsic(:exp, xs; flags="afn") == fast
    @test call_intrinsic(:exp, xs; width=4, flags="afn") == fast
end

@testset "large arguments" begin
    for T in (Float32, Float64), op in (:sin, :cos, :tan, :sincos)
        has_intrinsic(op) || continue
        xs = T[123456.7]
        @test call_intrinsic(op, xs) == call_reference(op, xs)
    end
end

@testset "SIMD.jl" begin
    function kernel(output, input, f)
        output[1] = f(input[1])
        return
    end
    for T in (Float16, Float32, Float64), f in (sin, exp, log2)
        xs = T[0.25, 0.5, 0.625, 0.75]
        input = CuArray([Vec(xs...)])
        output = similar(input)
        @cuda kernel(output, input, f)
        @test collect(Tuple(Array(output)[1])) == Array(f.(CuArray(xs)))
    end
end

@testset "half precision $f($T)" for T in (Float16, BFloat16), f in (exp, exp2, exp10, log, log2, log10)
    xs = reinterpret(T, collect(typemin(UInt16):typemax(UInt16)))
    islog = f in (log, log2, log10)
    expected = [islog && x < 0 ? T(NaN) : T(f(BigFloat(x))) for x in xs]
    @test isequal(Array(f.(CuArray(xs))), expected)
end
