# Ports of NVIDIA's half-precision math routines, from cuda_fp16.hpp and cuda_bf16.hpp. The
# approximate Float32 instructions give correctly rounded half-precision results for all but
# a few inputs, which need a correction of 1 ulp.
module HalfMath

using ..CUDACore: @asmcall, @device_functions, BFloat16
using GPUCompiler

const LOG2_E = Base.log2(Float32(ℯ))
const LOG2_10 = Base.log2(10f0)

# these contain inline PTX, so they must not be compiled for the host
@device_functions begin

@inline approx_exp2_ftz(value::Float32) =
    @asmcall("ex2.approx.ftz.f32 \$0, \$1;", "=f,f", Float32, Tuple{Float32}, value)
@inline approx_log2_ftz(value::Float32) =
    @asmcall("lg2.approx.ftz.f32 \$0, \$1;", "=f,f", Float32, Tuple{Float32}, value)

@inline function exp(h::Float16)
    r = Float16(approx_exp2_ftz(Float32(h) * LOG2_E))

    r = fma(Float16(h == reinterpret(Float16, 0x1F79)), reinterpret(Float16, 0x9400), r)
    r = fma(Float16(h == reinterpret(Float16, 0x25CF)), reinterpret(Float16, 0x9400), r)
    r = fma(Float16(h == reinterpret(Float16, 0xC13B)), reinterpret(Float16, 0x0400), r)
    r = fma(Float16(h == reinterpret(Float16, 0xC1EF)), reinterpret(Float16, 0x0200), r)

    return r
end

@inline function exp2(h::Float16)
    f = approx_exp2_ftz(Float32(h))
    # ex2.approx.ftz.f32 underestimates by about half an ulp on average, so add 2^-24 of the
    # result before rounding to Float16
    return Float16(muladd(f, 2f0^-24, f))
end

@inline function exp10(h::Float16)
    r = Float16(approx_exp2_ftz(Float32(h) * LOG2_10))

    r = fma(Float16(h == reinterpret(Float16, 0x34DE)), reinterpret(Float16, 0x9800), r)
    r = fma(Float16(h == reinterpret(Float16, 0x9766)), reinterpret(Float16, 0x9000), r)
    r = fma(Float16(h == reinterpret(Float16, 0x9972)), reinterpret(Float16, 0x1000), r)
    r = fma(Float16(h == reinterpret(Float16, 0xA5C4)), reinterpret(Float16, 0x1000), r)
    r = fma(Float16(h == reinterpret(Float16, 0xBF0A)), reinterpret(Float16, 0x8100), r)

    return r
end

@inline function log(h::Float16)
    f = approx_log2_ftz(Float32(h)) * reinterpret(Float32, 0x3f317218)
    r = Float16(f)

    r = fma(Float16(h == reinterpret(Float16, 0x160D)), reinterpret(Float16, 0x9C00), r)
    r = fma(Float16(h == reinterpret(Float16, 0x3BFE)), reinterpret(Float16, 0x8010), r)
    r = fma(Float16(h == reinterpret(Float16, 0x3C0B)), reinterpret(Float16, 0x8080), r)
    r = fma(Float16(h == reinterpret(Float16, 0x6051)), reinterpret(Float16, 0x1C00), r)

    return r
end

@inline function log2(h::Float16)
    r = Float16(approx_log2_ftz(Float32(h)))

    # unlike the other corrections, these depend on the rounded result, not on the input
    r = fma(Float16(r == reinterpret(Float16, 0xA2E2)), reinterpret(Float16, 0x8080), r)
    r = fma(Float16(r == reinterpret(Float16, 0xBF46)), reinterpret(Float16, 0x9400), r)

    return r
end

@inline function log10(h::Float16)
    f = approx_log2_ftz(Float32(h)) * reinterpret(Float32, 0x3e9a209b)
    r = Float16(f)

    r = fma(Float16(h == reinterpret(Float16, 0x338F)), reinterpret(Float16, 0x1000), r)
    r = fma(Float16(h == reinterpret(Float16, 0x33F8)), reinterpret(Float16, 0x9000), r)
    r = fma(Float16(h == reinterpret(Float16, 0x57E1)), reinterpret(Float16, 0x9800), r)
    r = fma(Float16(h == reinterpret(Float16, 0x719D)), reinterpret(Float16, 0x9C00), r)

    return r
end

@inline approx_exp2(value::Float32) =
    @asmcall("ex2.approx.f32 \$0, \$1;", "=f,f", Float32, Tuple{Float32}, value)
@inline approx_log2(value::Float32) =
    @asmcall("lg2.approx.f32 \$0, \$1;", "=f,f", Float32, Tuple{Float32}, value)

@inline exp(value::BFloat16) =
    BFloat16(approx_exp2(Float32(value) * reinterpret(Float32, 0x3fb8aa3c)))
@inline exp2(value::BFloat16) = BFloat16(approx_exp2(Float32(value)))
@inline function exp10(value::BFloat16)
    result = BFloat16(approx_exp2(Float32(value) * reinterpret(Float32, 0x40549a78)))
    ifelse(value == reinterpret(BFloat16, 0xbc95), reinterpret(BFloat16, 0x3f75), result)
end
@inline log2(value::BFloat16) = BFloat16(approx_log2(Float32(value)))
@inline log(value::BFloat16) =
    BFloat16(approx_log2(Float32(value)) * reinterpret(Float32, 0x3f317218))
@inline log10(value::BFloat16) =
    BFloat16(approx_log2(Float32(value)) * reinterpret(Float32, 0x3e9a209b))

end # @device_functions

const METHODS = [
    GPUCompiler.DeviceLibraryMethod(getfield(@__MODULE__, op), T, (T,);
                                    llvm_name="__cuda_$(op)_$suffix", always_inline=true)
    for op in (:exp, :exp2, :exp10, :log, :log2, :log10),
        (T, suffix) in ((Float16, "f16"), (BFloat16, "bf16"))]

library() = GPUCompiler.JuliaLibrary(:cuda_half_math, vec(METHODS))

end
