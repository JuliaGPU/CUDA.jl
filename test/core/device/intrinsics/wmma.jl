if capability(device()) >= v"7.0"

using CUDA.WMMA

using BFloat16s: BFloat16

using Core: LLVMPtr

# Julia 1.11's LLVM can't select vectorized BFloat16 conversions when targeting a CPU with
# AVX512-BF16 (Zen 4+, Cooper Lake, Sapphire Rapids), aborting the process when compiling
# host code like `Float32.(::Array{BFloat16})`. Worked around in 1.12.7 (JuliaLang/julia#62676).
const host_bf16_broken = v"1.11" <= VERSION < v"1.12" && Sys.ARCH === :x86_64 &&
    Base.BinaryPlatforms.CPUID.test_cpu_feature(Base.BinaryPlatforms.CPUID.JL_X86_avx512bf16)

# The operations the WMMA module provides, written out independently of its implementation
# (they mirror LLVM's NVVM_MMA_OPS.all_wmma_ops). The tests derive the names of the
# wrappers from this, so it doubles as the list of names that must keep working.
const cube = [(16, 16, 16), (32, 8, 16), (8, 32, 16)]
const wmma_ops = [
    (shapes=cube,        ab=["f16"],      c=["f16", "f32"], d=["f16", "f32"], cap=v"7.0"),
    (shapes=cube,        ab=["s8", "u8"], c=["s32"],        d=["s32"],        cap=v"7.2"),
    (shapes=cube,        ab=["bf16"],     c=["f32"],        d=["f32"],        cap=v"8.0"),
    (shapes=[(16, 16, 8)], ab=["tf32"],   c=["f32"],        d=["f32"],        cap=v"8.0"),
    (shapes=[(8, 8, 4)], ab=["f64"],      c=["f64"],        d=["f64"],        cap=v"8.0"),
]

const element_type = Dict("f16" => Float16, "bf16" => BFloat16, "tf32" => Float32, "f32" => Float32,
                          "f64" => Float64, "s8" => Int8, "u8" => UInt8, "s32" => Int32)

# the type of the registers the wrappers take and return
const register_type = Dict("f16" => NTuple{2, VecElement{Float16}}, "bf16" => UInt32,
                           "tf32" => UInt32, "s8" => UInt32, "u8" => UInt32, "s32" => Int32,
                           "f32" => Float32, "f64" => Float64)

geometry((M, N, K)) = "m$(M)n$(N)k$(K)"

# TF32 has the precision of Float16
tolerance(ptx) = Base.rtoldefault(ptx == "tf32" ? Float16 : element_type[ptx])

# the nearest TF32 value of a Float32, ties away from zero, as the wrappers require
tf32(x::Float32) = reinterpret(Float32, (reinterpret(UInt32, x) + 0x1000) & 0xffffe000)

# the dimensions of each matrix of an M×N×K operation
dims(mat, (M, N, K)) = mat == "a" ? (M, K) : mat == "b" ? (K, N) : (M, N)

# the number of elements of a matrix that each thread of the warp holds; every thread holds
# 16 elements of f16 inputs, whatever the shape
fragment_length(mat, ptx, shape) =
    ptx == "f16" && mat in ("a", "b") ? 16 : prod(dims(mat, shape)) ÷ 32

register_count(mat, ptx, shape) =
    fragment_length(mat, ptx, shape) * sizeof(element_type[ptx]) ÷ sizeof(register_type[ptx])

# the fragments that can be loaded (a, b, c) or stored (d), with the capability they require
const fragments = Dict{Tuple{String, NTuple{3, Int}, String}, VersionNumber}()
for op in wmma_ops, shape in op.shapes,
    (mat, types) in ("a" => op.ab, "b" => op.ab, "c" => op.c, "d" => op.d), ptx in types
    key = (mat, shape, ptx)
    fragments[key] = min(get(fragments, key, op.cap), op.cap)
end

# GPUCompiler's NVVM back-end requires libNVVM from CUDA 13.5
const codegens = CUDACore.compiler_version() >= v"13.5" ? (:nvptx, :nvvm) : (:nvptx,)

# Launch `kernel` if the device supports `cap`. Otherwise compile it (through ptxas) for the
# oldest architecture that supports it and the toolkit can target, so that every wrapper is
# checked against LLVM's definition of its intrinsic, whatever the device.
function launch_or_compile(kernel, args, cap)
    if capability(device()) >= cap
        @cuda threads=32 kernel(args...)
        return true
    end
    arch = max(cap, minimum(CUDACore.ptxas_compat().cap))
    tt = Tuple{map(Core.Typeof ∘ cudaconvert, args)...}
    config = CUDACore.compiler_config(device(); arch)
    CUDACore.compile(CUDACore.CompilerJob(CUDACore.methodinstance(typeof(kernel), tt), config))
    return false
end

# the shape of a matrix in memory, and its leading dimension
stored_dims(layout, (rows, cols)) = layout == "col" ? (rows, cols) : (cols, rows)

# the wrappers for the generic, global and shared address spaces, which must be exported
function wrappers(prefix, suffix)
    names = [Symbol(prefix, addr_space, suffix) for addr_space in ("", "_global", "_shared")]
    @test all(name -> Base.isexported(WMMA, name), names)
    return getfield.(Ref(WMMA), names)
end

pointers(x) = (reinterpret(LLVMPtr{eltype(x), AS.Generic}, pointer(x)),
               reinterpret(LLVMPtr{eltype(x), AS.Global}, pointer(x)))

# Load a matrix with the three wrappers, which must return the same registers of the
# expected type. Only the global one is checked numerically, by the MMA tests.
function load_kernel(load_generic, load_global, load_shared, generic_ptr, global_ptr, result,
                     ::Type{R}, ::Val{n}, ::Val{dims}) where {R, n, dims}
    buf = CuStaticSharedArray(eltype(global_ptr), dims)
    for i in laneid():32:prod(dims)
        @inbounds buf[i] = unsafe_load(global_ptr, i)
    end
    sync_warp()
    # all lanes have to execute every load, so compare afterwards
    data = load_global(global_ptr, dims[1])
    generic_data = load_generic(generic_ptr, dims[1])
    shared_data = load_shared(pointer(buf), dims[1])
    @inbounds result[laneid()] = data isa NTuple{n, R} && generic_data === data && shared_data === data
    return
end

# Store the same registers with the three wrappers.
function store_kernel(store_generic, store_global, store_shared, generic_ptr, global_ptr, output,
                      data, ::Val{dims}) where {dims}
    buf = CuStaticSharedArray(eltype(output), dims)
    store_generic(generic_ptr, data, dims[1])
    store_global(global_ptr, data, dims[1])
    store_shared(pointer(buf), data, dims[1])
    sync_warp()
    for i in laneid():32:prod(dims)
        @inbounds output[i] = buf[i]
    end
    return
end

# random bit patterns, which (unlike converting values) also works for BFloat16 on hosts
# where Julia can't convert to it
random_bits(T, sz) = collect(reinterpret(T, rand(Dict(1 => UInt8, 2 => UInt16, 4 => UInt32, 8 => UInt64)[sizeof(T)], sz)))

################################################################################

@testset "LLVM intrinsics" begin
    @testset "llvm_wmma_load_$(mat)_$(layout)_$(geometry(shape))_*_stride_$(ptx)" for
            ((mat, shape, ptx), cap) in sort(collect(fragments)),
            layout in ["row", "col"]
        mat == "d" && continue
        funcs = wrappers("llvm_wmma_load_$(mat)_$(layout)_$(geometry(shape))", "_stride_$(ptx)")
        sz = stored_dims(layout, dims(mat, shape))

        input = CuArray(random_bits(element_type[ptx], sz))
        result = CUDA.zeros(Bool, 32)
        args = (funcs..., pointers(input)..., result,
                register_type[ptx], Val(register_count(mat, ptx, shape)), Val(sz))
        if GC.@preserve input launch_or_compile(load_kernel, args, cap)
            @test all(Array(result))
        end
    end

    @testset "llvm_wmma_store_d_$(layout)_$(geometry(shape))_*_stride_$(ptx)" for
            ((mat, shape, ptx), cap) in sort(collect(fragments)),
            layout in ["row", "col"]
        mat == "d" || continue
        funcs = wrappers("llvm_wmma_store_d_$(layout)_$(geometry(shape))", "_stride_$(ptx)")
        T = element_type[ptx]
        sz = stored_dims(layout, dims(mat, shape))
        n = fragment_length(mat, ptx, shape)
        data = Tuple(reinterpret(register_type[ptx], T.(1:n)))

        generic_out, global_out, shared_out = CUDA.zeros(T, sz), CUDA.zeros(T, sz), CUDA.zeros(T, sz)
        args = (funcs..., pointers(generic_out)[1], pointers(global_out)[2], shared_out, data, Val(sz))
        if launch_or_compile(store_kernel, args, cap)
            # every thread stores the same elements, so each of them shows up
            @test sort(unique(Array(global_out))) == T.(1:n)
            @test Array(generic_out) == Array(global_out) == Array(shared_out)
        end
    end

    @testset "llvm_wmma_mma_$(a_layout)_$(b_layout)_$(geometry(shape)), a/b: $ab, c: $c, d: $d$(rnd)" for
            op in wmma_ops, shape in op.shapes, ab in op.ab, c in op.c, d in op.d,
            a_layout in ["row", "col"], b_layout in ["row", "col"],
            rnd in (ab == "f64" ? ["_rn", "_rz", "_rm", "_rp"] : [""])
        ab == "bf16" && host_bf16_broken && continue
        g = geometry(shape)

        # f16 operations are named after the D and C types, the others after A and B, and
        # f64 ones also after their rounding modifier (tested for direction further down)
        name = (ab == "f16" ? "$(d)_$(c)" : ab) * rnd
        mma_func = getfield(WMMA, Symbol("llvm_wmma_mma_$(a_layout)_$(b_layout)_$(g)_$name"))
        lda_func = getfield(WMMA, Symbol("llvm_wmma_load_a_$(a_layout)_$(g)_global_stride_$ab"))
        ldb_func = getfield(WMMA, Symbol("llvm_wmma_load_b_$(b_layout)_$(g)_global_stride_$ab"))
        ldc_func = getfield(WMMA, Symbol("llvm_wmma_load_c_col_$(g)_global_stride_$c"))
        std_func = getfield(WMMA, Symbol("llvm_wmma_store_d_col_$(g)_global_stride_$d"))

        AB, C, D = element_type[ab], element_type[c], element_type[d]
        a = rand(AB, dims("a", shape))
        b = rand(AB, dims("b", shape))
        if ab == "tf32"
            a, b = tf32.(a), tf32.(b)
        end
        c_mat = rand(C, dims("c", shape))

        function kernel(a_dev, b_dev, c_dev, d_dev)
            a_frag = lda_func(pointer(a_dev), size(a_dev, 1))
            b_frag = ldb_func(pointer(b_dev), size(b_dev, 1))
            c_frag = ldc_func(pointer(c_dev), size(c_dev, 1))
            d_frag = mma_func(a_frag, b_frag, c_frag)
            std_func(pointer(d_dev), d_frag, size(d_dev, 1))
            return
        end

        a_dev = CuArray(a_layout == "col" ? a : collect(transpose(a)))
        b_dev = CuArray(b_layout == "col" ? b : collect(transpose(b)))
        d_dev = CUDA.zeros(D, dims("d", shape))
        launch_or_compile(kernel, (a_dev, b_dev, CuArray(c_mat), d_dev), op.cap) || continue
        if AB <: Integer
            # widen to prevent the 8-bit inputs from overflowing
            @test Int32.(a) * Int32.(b) + c_mat == Array(d_dev)
        else
            @test Float64.(a) * Float64.(b) + Float64.(c_mat) ≈ Array(d_dev) rtol=tolerance(ab)
        end
    end
end

################################################################################

@testset "Fragments" begin
    @testset "broadcasting: size=$sz, type=$ty" for sz = [1, 2, 5],
            ty = (host_bf16_broken ? [Float16, Float32] : [Float16, Float32, BFloat16])
        frag = Fragment{16, 16, 16, sz, ty, RowMajor, MatrixA}(ntuple(i -> ty(i), sz))
        @test ty(5) .* frag == Fragment{16, 16, 16, sz, ty, RowMajor, MatrixA}(ntuple(i -> ty(5 * i), sz))
        @test ty(5) .+ frag == Fragment{16, 16, 16, sz, ty, RowMajor, MatrixA}(ntuple(i -> ty(5 + i), sz))
        @test .-frag == Fragment{16, 16, 16, sz, ty, RowMajor, MatrixA}(ntuple(i -> -ty(i), sz))
    end

    @testset "indexing" begin
        frag = Fragment{16, 16, 16, 3, Float32, RowMajor, MatrixA}((1f0, 2f0, 3f0))
        @test frag[1] == 1f0
        @test frag[end] == 3f0
        @test frag.x == (1f0, 2f0, 3f0)
    end

    # GemmKernels spells out the types of these fragments
    @testset "fill_c" begin
        @test fill_c(Float32(1), Config{16, 16, 16, Float32}) ===
              Fragment{16, 16, 16, 8, Float32, Unspecified, Accumulator}(ntuple(_ -> 1f0, 8))
        @test fill_c(Float16(1), Config{32, 8, 16, Float16}) ===
              Fragment{32, 8, 16, 8, Float16, Unspecified, Accumulator}(ntuple(_ -> Float16(1), 8))
        @test fill_c(1.0, Config{8, 8, 4, Float64}) ===
              Fragment{8, 8, 4, 2, Float64, Unspecified, Accumulator}((1.0, 1.0))
    end
end

################################################################################

ld(::Type{ColMajor}, rows, cols) = rows
ld(::Type{RowMajor}, rows, cols) = cols
stored(::Type{ColMajor}, x) = x
stored(::Type{RowMajor}, x) = collect(transpose(x))

scale(::Nothing, frag) = frag
scale(alpha, frag) = alpha .* frag

# A and B are loaded with a configuration of their own element type: loads only look at the
# shape of the configuration, and GPUInspector relies on that.
function kernel_hl(a, b, c, d, lengths, alpha, beta, ::Type{Config{M, N, K, T}},
                   ::Type{LA}, ::Type{LB}, ::Type{LC}, ::Type{LD},
                   mac) where {M, N, K, T, LA, LB, LC, LD}
    conf = Config{M, N, K, T}
    a_frag = load_a(pointer(a), ld(LA, M, K), LA, Config{M, N, K, eltype(a)})
    b_frag = load_b(pointer(b), ld(LB, K, N), LB, Config{M, N, K, eltype(b)})
    c_frag = mac ? load_c(pointer(c), ld(LC, M, N), LC, conf) : fill_c(zero(eltype(c)), conf)
    a_frag = scale(alpha, a_frag)
    c_frag = scale(beta, c_frag)
    d_frag = mma(a_frag, b_frag, c_frag, conf)
    store_d(pointer(d), d_frag, ld(LD, M, N), LD, conf)
    @inbounds lengths[1], lengths[2], lengths[3], lengths[4] =
        length(a_frag.x), length(b_frag.x), length(c_frag.x), length(d_frag.x)
    return
end

@testset "CUDA C-like API" begin
    @testset "$(geometry(shape)), A/B: $ab, C: $c, D: $d, A: $LA, B: $LB" for
            op in wmma_ops, shape in op.shapes, ab in op.ab, c in op.c, d in op.d,
            LA in [ColMajor, RowMajor], LB in [ColMajor, RowMajor]
        capability(device()) >= op.cap || continue
        ab == "bf16" && host_bf16_broken && continue

        AB, C, D = element_type[ab], element_type[c], element_type[d]
        M, N, K = shape
        # C and D layouts only affect the load and store, so cycle them along instead of
        # testing every combination, and alternate between loading C and filling it
        LC, LD, mac = LA, LB, LA == LB

        a = rand(AB, (M, K))
        b = rand(AB, (K, N))
        c_mat = rand(C, (M, N))
        # scaling BFloat16 fragments needs native BFloat16 arithmetic (compute capability 8.9)
        alpha, beta = if AB == Float16 || (AB == BFloat16 && capability(device()) >= v"8.9")
            rand(AB), rand(C)
        else
            nothing, nothing
        end

        d_dev = CUDA.zeros(D, (M, N))
        lengths = CUDA.zeros(Int, 4)
        @cuda threads=32 kernel_hl(CuArray(stored(LA, a)), CuArray(stored(LB, b)),
                                   CuArray(stored(LC, c_mat)), d_dev, lengths, alpha, beta,
                                   Config{M, N, K, D}, LA, LB, LC, LD, mac)
        result = Array(d_dev)
        if LD == RowMajor
            result = permutedims(reshape(result, N, M))
        end

        if AB <: Integer
            # Int32 arithmetic, which wraps around like the tensor cores do
            @test Int32.(a) * Int32.(b) + (mac ? c_mat : zero(c_mat)) == result
        else
            α, β = alpha === nothing ? (1, 1) : (Float64(alpha), Float64(beta))
            expected = α * Float64.(a) * Float64.(b)
            if mac
                expected += β * Float64.(c_mat)
            end
            @test expected ≈ result rtol=tolerance(ab)
        end
        @test Array(lengths) == [fragment_length("a", ab, shape), fragment_length("b", ab, shape),
                                 fragment_length("c", c, shape), fragment_length("d", d, shape)]
    end

    @testset "errors" begin
        ptr = reinterpret(LLVMPtr{Float16, AS.Global}, C_NULL)
        @test_throws "WMMA.load_a: no WMMA operation" load_a(ptr, 16, ColMajor, Config{16, 16, 17, Float32})
        @test_throws "WMMA.load_c: no WMMA operation" load_c(ptr, 16, ColMajor, Config{8, 8, 4, Float64})
        @test_throws "WMMA.fill_c: no WMMA operation" fill_c(1, Config{16, 16, 16, Float32})
        @test_throws "WMMA.fill_c: no WMMA operation" fill_c(1.0, Config{16, 16, 16, Float64})

        a = Fragment{16, 16, 16, 16, Float16, ColMajor, MatrixA}(ntuple(_ -> Float16(0), 16))
        b = Fragment{16, 16, 16, 16, Float16, ColMajor, MatrixB}(ntuple(_ -> Float16(0), 16))
        c = Fragment{16, 16, 16, 8, Float32, Unspecified, Accumulator}(ntuple(_ -> Float32(0), 8))
        bf = Fragment{16, 16, 16, 8, BFloat16, ColMajor, MatrixB}(ntuple(_ -> BFloat16(0), 8))
        conf = Config{16, 16, 16, Float32}
        # inputs of different types
        @test_throws ArgumentError mma(a, bf, c, conf)
        @test_throws "WMMA.mma: unsupported combination" mma(a, bf, c, conf)
        # an accumulator that doesn't go with the inputs
        @test_throws "WMMA.mma: unsupported combination" mma(a, b, fill_c(Int32(0), conf), Config{16, 16, 16, Int32})
        # fragments of another shape than the configuration
        @test_throws "WMMA.mma: unsupported combination" mma(a, b, c, Config{32, 8, 16, Float32})
        # B passed as A
        @test_throws "WMMA.mma: unsupported combination" mma(b, a, c, conf)
        @test_throws "WMMA.store_d: no WMMA operation" store_d(reinterpret(LLVMPtr{Float16, AS.Global}, C_NULL), c, 16, ColMajor, conf)

        # in device code, these are compilation errors rather than exceptions at run time
        function kernel(ptr)
            load_a(ptr, 16, ColMajor, Config{16, 16, 17, Float32})
            return
        end
        job = CUDACore.CompilerJob(CUDACore.methodinstance(typeof(kernel), Tuple{typeof(ptr)}),
                                   CUDACore.compiler_config(device()))
        @test_throws "WMMA.load_a: no WMMA operation" CUDACore.compile(job)
    end
end

################################################################################

if capability(device()) >= v"8.0"
@testset "CUDA C-like API (TF32 rounding)" begin
    # `mma` rounds Float32 inputs to TF32 to nearest, ties away from zero: 1 + 2^-11 is
    # halfway between 1 and 1 + 2^-10, and truncating or rounding to even would give 1.
    # Add it after loading, to check that `mma` itself rounds.
    function kernel_tf32(a, b, d)
        conf = Config{16, 16, 8, Float32}
        a_frag = load_a(pointer(a), 16, ColMajor, conf) .+ 2f0^-11
        b_frag = load_b(pointer(b), 8, ColMajor, conf)
        d_frag = mma(a_frag, b_frag, fill_c(0f0, conf), conf)
        store_d(pointer(d), d_frag, 16, ColMajor, conf)
        return
    end
    b = Float32[k == n for k in 1:8, n in 1:16]
    d = CUDA.zeros(Float32, 16, 16)
    @cuda threads=32 kernel_tf32(CUDA.ones(Float32, 16, 8), CuArray(b), d)
    @test Array(d) == [n <= 8 ? 1 + 2f0^-10 : 0f0 for m in 1:16, n in 1:16]
end
end

if capability(device()) >= v"8.0"
@testset "CUDA C-like API (Float64 rounding)" begin
    # `rounding === nothing` tests the default
    function kernel_f64_rounding(a_dev, b_dev, c_dev, d_dev, rounding)
        conf = Config{8, 8, 4, Float64}
        a_frag = load_a(pointer(a_dev), 8, ColMajor, conf)
        b_frag = load_b(pointer(b_dev), 4, ColMajor, conf)
        c_frag = load_c(pointer(c_dev), 8, ColMajor, conf)
        d_frag = if rounding === nothing
            mma(a_frag, b_frag, c_frag, conf)
        else
            mma(a_frag, b_frag, c_frag, conf, rounding)
        end
        store_d(pointer(d_dev), d_frag, 8, ColMajor, conf)
        return
    end
    function mma_f64(a, b, c, rounding=nothing)
        d_dev = CuArray{Float64}(undef, (8, 8))
        @cuda threads=32 kernel_f64_rounding(CuArray(a), CuArray(b), CuArray(c), d_dev, rounding)
        return Array(d_dev)
    end

    @testset "rounding" begin
        # Mixed signs: compare against the exact result. The hardware rounds every
        # accumulation step, so only RoundDown and RoundUp bound the exact result, and
        # RoundToZero is not simply RoundDown or RoundUp depending on the sign of the result.
        a = randn(Float64, (8, 4))
        b = randn(Float64, (4, 8))
        c = randn(Float64, (8, 8))
        rn, rz, rm, rp = (mma_f64(a, b, c, r) for r in (RoundNearest, RoundToZero, RoundDown, RoundUp))
        exact = big.(a) * big.(b) + big.(c)
        @test rn ≈ a * b + c
        @test all(rm .<= exact .<= rp)
        @test all(rm .<= rn .<= rp)
        @test all(rm .<= rz .<= rp)
        @test any(rm .< rp)

        # A single inexact addition per element, so the result doesn't depend on the order
        # of accumulation: column j computes ±(1 + 3*2^-54), whose four roundings (to 1 or
        # to the next Float64 away from zero) form a different pair for every mode.
        a = zeros(Float64, (8, 4))
        a[:, 1] .= 3 * 2.0^-54
        b = zeros(Float64, (4, 8))
        b[1, :] .= [isodd(j) ? 1.0 : -1.0 for j in 1:8]
        c = repeat(b[1:1, :], 8)
        exact = big.(a) * big.(b) + big.(c)
        @testset "$rounding" for rounding in (RoundNearest, RoundToZero, RoundDown, RoundUp)
            @test isequal(mma_f64(a, b, c, rounding), Float64.(exact, rounding))
        end
        @test isequal(mma_f64(a, b, c), Float64.(exact, RoundNearest))
    end

    @testset "low-level wrappers" begin
        function kernel_f64_llvm(a_dev, b_dev, c_dev, d_dev, mma_func)
            a_frag = llvm_wmma_load_a_col_m8n8k4_global_stride_f64(pointer(a_dev), 8)
            b_frag = llvm_wmma_load_b_col_m8n8k4_global_stride_f64(pointer(b_dev), 4)
            c_frag = llvm_wmma_load_c_col_m8n8k4_global_stride_f64(pointer(c_dev), 8)
            d_frag = mma_func(a_frag, b_frag, c_frag)
            llvm_wmma_store_d_col_m8n8k4_global_stride_f64(pointer(d_dev), d_frag, 8)
            return
        end

        a = randn(Float64, (8, 4))
        b = randn(Float64, (4, 8))
        c = randn(Float64, (8, 8))
        @testset "$mma_func" for (mma_func, rounding) in
                [(llvm_wmma_mma_col_col_m8n8k4_f64_rn, RoundNearest),
                 (llvm_wmma_mma_col_col_m8n8k4_f64_rz, RoundToZero),
                 (llvm_wmma_mma_col_col_m8n8k4_f64_rm, RoundDown),
                 (llvm_wmma_mma_col_col_m8n8k4_f64_rp, RoundUp)]
            d_dev = CuArray{Float64}(undef, (8, 8))
            @cuda threads=32 kernel_f64_llvm(CuArray(a), CuArray(b), CuArray(c), d_dev, mma_func)
            @test isequal(Array(d_dev), mma_f64(a, b, c, rounding))
        end
    end
end
end

################################################################################

@testset "invalid rounding modes" begin
    a = Fragment{16, 16, 16, 16, Float16, ColMajor, MatrixA}(ntuple(_ -> Float16(0), 16))
    b = Fragment{16, 16, 16, 16, Float16, ColMajor, MatrixB}(ntuple(_ -> Float16(0), 16))
    c = Fragment{16, 16, 16, 8, Float32, Unspecified, Accumulator}(ntuple(_ -> Float32(0), 8))
    @test_throws ArgumentError mma(a, b, c, Config{16, 16, 16, Float32}, RoundDown)
    @test_throws "only RoundNearest" mma(a, b, c, Config{16, 16, 16, Float32}, RoundDown)

    a = Fragment{8, 8, 4, 1, Float64, ColMajor, MatrixA}((0.0,))
    b = Fragment{8, 8, 4, 1, Float64, ColMajor, MatrixB}((0.0,))
    c = Fragment{8, 8, 4, 2, Float64, Unspecified, Accumulator}((0.0, 0.0))
    @test_throws "Float64 operations support" mma(a, b, c, Config{8, 8, 4, Float64}, RoundNearestTiesAway)
end

################################################################################

# All threads of a warp have to execute WMMA operations together, even if only some of them
# use the result, but LLVM doesn't know that of the intrinsics.
@testset "divergent control flow" begin
    @inline function product(a)
        conf = Config{16, 16, 16, Float32}
        a_frag = load_a(pointer(a), 16, ColMajor, conf)
        b_frag = load_b(pointer(a), 16, ColMajor, conf)
        return mma(a_frag, b_frag, fill_c(0f0, conf), conf)
    end

    # LLVM 15 used to sink the operations into the branch
    @testset "use in a branch: $codegen" for codegen in codegens
        function kernel(a, result)
            d_frag = product(a)
            if laneid() == 1
                @inbounds result[] = d_frag.x[1]
            end
            return
        end
        function reference(a, expected)
            @inbounds expected[laneid()] = product(a).x[1]
            return
        end
        a = CuArray(Float16.(reshape((1:256) .% 7, 16, 16)))
        result, expected = CUDA.zeros(Float32), CUDA.zeros(Float32, 32)
        @cuda threads=32 codegen=codegen kernel(a, result)
        @cuda threads=32 codegen=codegen reference(a, expected)
        @test Array(result)[] == Array(expected)[1] != 0
    end

    # LLVM used to merge identical operations in the arms of a branch
    @testset "identical operations in both arms: $codegen" for codegen in codegens
        @inline function store_product(a, d)
            store_d(pointer(d), product(a), 16, ColMajor, Config{16, 16, 16, Float32})
        end
        function kernel(a, d)
            if laneid() == 1
                store_product(a, d)
            else
                store_product(a, d)
            end
            return
        end
        tt = Tuple{CuDeviceVector{Float16, AS.Global}, CuDeviceVector{Float32, AS.Global}}
        ptx = sprint(io -> CUDA.code_ptx(io, kernel, tt; codegen))
        for op in ("load.a", "load.b", "mma", "store.d")
            @test count("wmma.$op.sync", ptx) == 2
        end
    end
end

################################################################################

@testset "TF32 codegen" begin
    @test @filecheck CUDA.code_ptx((CuDeviceArray{Float32,1,CUDA.AS.Global},); arch=sm"80") do d
        @check "cvt.rna.tf32.f32"
        @check "{{wmma.mma.sync(.aligned)?.col.row.m16n16k8.f32.tf32}}"
        conf = WMMA.Config{16, 16, 8, Float32}
        a_frag = WMMA.load_a(pointer(d), 16, WMMA.ColMajor, conf)
        b_frag = WMMA.load_b(pointer(d), 16, WMMA.RowMajor, conf)
        d_frag = WMMA.mma(a_frag, b_frag, WMMA.fill_c(0f0, conf), conf)
        WMMA.store_d(pointer(d), d_frag, 16, WMMA.ColMajor, conf)
        return
    end
end

@testset "Codegen addressing" begin
    @testset "Global" begin
        @test @filecheck CUDA.code_ptx((CuDeviceArray{Float32,1,CUDA.AS.Global},)) do d
            @check "{{wmma.store.d.sync(.aligned)?.col.m16n16k16.global.f32}}"
            @check_not "{{wmma.store.d.sync(.aligned)?.col.m16n16k16.f32}}"
            conf = WMMA.Config{16, 16, 16, Float32}
            d_frag = WMMA.fill_c(Float32(0), conf)
            WMMA.store_d(pointer(d), d_frag, 16, WMMA.ColMajor, conf)
            return
        end
    end

    @testset "Shared" begin
        @test @filecheck CUDA.code_ptx(()) do
            @check "{{wmma.store.d.sync(.aligned)?.col.m16n16k16.shared.f32}}"
            @check_not "{{wmma.store.d.sync(.aligned)?.col.m16n16k16.f32}}"
            shmem = CuStaticSharedArray(Float32, (16, 16))
            conf = WMMA.Config{16, 16, 16, Float32}
            d_frag = WMMA.fill_c(Float32(0), conf)
            WMMA.store_d(pointer(shmem), d_frag, 16, WMMA.ColMajor, conf)
            return
        end
    end
end

end
