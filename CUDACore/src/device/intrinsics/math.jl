# math functionality

# we only use libdevice where needed. if possible, we go through LLVM instead,
# ideally relying on Julia's existing definitions.

@public fma, rsqrt, saturate, byte_perm, prmt, dp4a, assume
@public add_rn, add_rz, add_rm, add_rp
@public sub_rn, sub_rz, sub_rm, sub_rp
@public mul_rn, mul_rz, mul_rm, mul_rp
@public div_rn, div_rz, div_rm, div_rp
@public fma_rn, fma_rz, fma_rm, fma_rp
@public sqrt_rn, sqrt_rz, sqrt_rm, sqrt_rp
@public rcp_rn, rcp_rz, rcp_rm, rcp_rp

using Base: FastMath, @assume_effects

## helpers

within(lower, upper) = (val) -> lower <= val <= upper


## functions with an LLVM intrinsic

# Use LLVM's intrinsics where available, so that LLVM can simplify them before
# `legalize_device_ir!` replaces them with libdevice calls.
#
# `sin`, `cos`, and the Float32 versions of `tan` and `pow` call libdevice directly, below.
# LLVM underestimates the cost of their intrinsics, and unrolls loops over them too much.
for op in (:tan, :acos, :asin, :atan, :cosh, :sinh, :tanh, :exp, :exp2, :exp10,
           :log, :log2, :log10), T in (Float32, Float64)
    op === :tan && T === Float32 && continue
    fn = if tryparse(LLVM.Intrinsic, "llvm.$op") !== nothing
        T === Float32 ? "llvm.$op.f32" : "llvm.$op.f64"
    else
        T === Float32 ? "extern __nv_$(op)f" : "extern __nv_$op"
    end
    @eval @device_override Base.$op(x::$T) = ccall($fn, llvmcall, $T, ($T,), x)
end

for op in (:exp, :exp2, :exp10, :log, :log2, :log10), T in (Float16, BFloat16)
    @eval @device_override Base.$op(x::$T) = HalfMath.$op(x)
end


## trigonometric

@device_override Base.cos(x::Float64) = ccall("extern __nv_cos", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.cos(x::Float32) = ccall("extern __nv_cosf", llvmcall, Cfloat, (Cfloat,), x)
@device_override FastMath.cos_fast(x::Float32) = ccall("extern __nv_fast_cosf", llvmcall, Cfloat, (Cfloat,), x)

@device_override Base.cospi(x::Float64) = ccall("extern __nv_cospi", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.cospi(x::Float32) = ccall("extern __nv_cospif", llvmcall, Cfloat, (Cfloat,), x)

@device_override Base.sin(x::Float64) = ccall("extern __nv_sin", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.sin(x::Float32) = ccall("extern __nv_sinf", llvmcall, Cfloat, (Cfloat,), x)
@device_override FastMath.sin_fast(x::Float32) = ccall("extern __nv_fast_sinf", llvmcall, Cfloat, (Cfloat,), x)

@device_override Base.sinpi(x::Float64) = ccall("extern __nv_sinpi", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.sinpi(x::Float32) = ccall("extern __nv_sinpif", llvmcall, Cfloat, (Cfloat,), x)

@device_override Base.tan(x::Float32) = ccall("extern __nv_tanf", llvmcall, Cfloat, (Cfloat,), x)
@device_override FastMath.tan_fast(x::Float32) = ccall("extern __nv_fast_tanf", llvmcall, Cfloat, (Cfloat,), x)

# (before Julia 1.12, a regular `ccall` passes `Ptr` arguments as integers)
@device_override function Base.sincos(x::Float64)
    s = Ref{Cdouble}()
    c = Ref{Cdouble}()
    @typed_ccall("__nv_sincos", llvmcall, Cvoid, (Cdouble, Ptr{Cdouble}, Ptr{Cdouble}), x, s, c)
    return (s[], c[])
end
@device_override function Base.sincos(x::Float32)
    s = Ref{Cfloat}()
    c = Ref{Cfloat}()
    @typed_ccall("__nv_sincosf", llvmcall, Cvoid, (Cfloat, Ptr{Cfloat}, Ptr{Cfloat}), x, s, c)
    return (s[], c[])
end
# Base has sincos_fast fall back to the native implementation which is presumed faster,
# but that is not the case compared to CUDA's intrinsics
@device_override FastMath.sincos_fast(x::Union{Float64,Float32}) = (FastMath.sin_fast(x), FastMath.cos_fast(x))

@device_override function Base.sincospi(x::Float64)
    s = Ref{Cdouble}()
    c = Ref{Cdouble}()
    @typed_ccall("__nv_sincospi", llvmcall, Cvoid, (Cdouble, Ptr{Cdouble}, Ptr{Cdouble}), x, s, c)
    return (s[], c[])
end
@device_override function Base.sincospi(x::Float32)
    s = Ref{Cfloat}()
    c = Ref{Cfloat}()
    @typed_ccall("__nv_sincospif", llvmcall, Cvoid, (Cfloat, Ptr{Cfloat}, Ptr{Cfloat}), x, s, c)
    return (s[], c[])
end


## inverse trigonometric

@device_override Base.atan(x::Float64, y::Float64) = ccall("extern __nv_atan2", llvmcall, Cdouble, (Cdouble, Cdouble), x, y)
@device_override Base.atan(x::Float32, y::Float32) = ccall("extern __nv_atan2f", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)

## hyperbolic

# Base.tanh(::Float16) is inherited from Julia (computes in Float32, which routes
# through __nv_tanhf). Hardware `tanh.approx.f16` is approximate, so it lives in
# FastMath — matching cuda_fp16.hpp where __htanh_approx is separate from __htanh.
@device_override function FastMath.tanh_fast(x::Float16)
    if compute_capability() >= sv"7.5" && ptx_isa_version() >= sv"7.0"
        @asmcall("tanh.approx.f16 \$0, \$1;", "=h,h", Float16, Tuple{Float16}, x)
    else
        Float16(FastMath.tanh_fast(Float32(x)))
    end
end

## inverse hyperbolic

@device_override Base.acosh(x::Float64) = ccall("extern __nv_acosh", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.acosh(x::Float32) = ccall("extern __nv_acoshf", llvmcall, Cfloat, (Cfloat,), x)

@device_override Base.asinh(x::Float64) = ccall("extern __nv_asinh", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.asinh(x::Float32) = ccall("extern __nv_asinhf", llvmcall, Cfloat, (Cfloat,), x)

@device_override Base.atanh(x::Float64) = ccall("extern __nv_atanh", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.atanh(x::Float32) = ccall("extern __nv_atanhf", llvmcall, Cfloat, (Cfloat,), x)


## logarithmic

@device_override FastMath.log_fast(x::Float32) = ccall("extern __nv_fast_logf", llvmcall, Cfloat, (Cfloat,), x)

@device_override FastMath.log10_fast(x::Float32) = ccall("extern __nv_fast_log10f", llvmcall, Cfloat, (Cfloat,), x)

@device_override Base.log1p(x::Float64) = ccall("extern __nv_log1p", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.log1p(x::Float32) = ccall("extern __nv_log1pf", llvmcall, Cfloat, (Cfloat,), x)

@device_override FastMath.log2_fast(x::Float32) = ccall("extern __nv_fast_log2f", llvmcall, Cfloat, (Cfloat,), x)

@device_function logb(x::Float64) = ccall("extern __nv_logb", llvmcall, Cdouble, (Cdouble,), x)
@device_function logb(x::Float32) = ccall("extern __nv_logbf", llvmcall, Cfloat, (Cfloat,), x)

@device_function ilogb(x::Float64) = ccall("extern __nv_ilogb", llvmcall, Int32, (Cdouble,), x)
@device_function ilogb(x::Float32) = ccall("extern __nv_ilogbf", llvmcall, Int32, (Cfloat,), x)


## exponential

@device_override FastMath.exp_fast(x::Float32) = ccall("extern __nv_fast_expf", llvmcall, Cfloat, (Cfloat,), x)

@device_override FastMath.exp2_fast(x::Float64) = exp2(x)
@device_override function FastMath.exp2_fast(x::Float32)
    # LLVM 21 made `ex2.approx` an overloaded intrinsic
    @static if Base.libllvm_version >= v"21"
        ccall("llvm.nvvm.ex2.approx.f32", llvmcall, Float32, (Float32,), x)
    else
        ccall("llvm.nvvm.ex2.approx.f", llvmcall, Float32, (Float32,), x)
    end
end
@device_override function FastMath.exp2_fast(x::Float16)
    if compute_capability() >= sv"7.5" && ptx_isa_version() >= sv"7.0"
        ccall("llvm.nvvm.ex2.approx.f16", llvmcall, Float16, (Float16,), x)
    else
        Float16(FastMath.exp2_fast(Float32(x)))
    end
end

@device_override FastMath.exp10_fast(x::Float32) = ccall("extern __nv_fast_exp10f", llvmcall, Cfloat, (Cfloat,), x)

@device_override Base.expm1(x::Float64) = ccall("extern __nv_expm1", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.expm1(x::Float32) = ccall("extern __nv_expm1f", llvmcall, Cfloat, (Cfloat,), x)
@device_override Base.expm1(x::Float16) = Float16(CUDACore.expm1(Float32(x)))

@device_override Base.ldexp(x::Float64, y::Int32) = ccall("extern __nv_ldexp", llvmcall, Cdouble, (Cdouble, Int32), x, y)
@device_override Base.ldexp(x::Float32, y::Int32) = ccall("extern __nv_ldexpf", llvmcall, Cfloat, (Cfloat, Int32), x, y)


## integer handling (bit twiddling)

# where plain LLVM IR selects the same instructions, use it instead of libdevice, which
# also accepts both signednesses without reinterpreting the arguments.

@device_function brev(x::Union{Int32, UInt32}) = bitreverse(x % UInt32)
@device_function brev(x::Union{Int64, UInt64}) = bitreverse(x % UInt64)

@device_function clz(x::Union{Int32, UInt32, Int64, UInt64}) = leading_zeros(x) % Int32

# libdevice's 32-bit version (brev + bfind.shiftamt) is shorter than any generic form
@device_function ffs(x::Union{Int32, UInt32}) =
    assume(within(UInt32(0), UInt32(32)),
           ccall("extern __nv_ffs", llvmcall, Int32, (UInt32,), x % UInt32))
# the leading zeros of the lowest set bit give its (1-based) position from the right
@device_function ffs(x::Union{Int64, UInt64}) = (64 - leading_zeros(x & -x)) % Int32

@device_function function fns(mask::Union{Int32,UInt32}, base::Integer, offset::Integer=0)
    # Reinterpret the input mask instead of letting `ccall` convert them with a range check
    mask %= UInt32

    # the 0-based position of the bit, or -1 if there is none
    pos = ccall("llvm.nvvm.fns", llvmcall, Int32,
                (UInt32, Int32, Int32), mask, base, offset)
    assume(within(Int32(-1), Int32(31)), pos)
end

@device_function popc(x::Union{Int32, UInt32, Int64, UInt64}) = count_ones(x) % Int32

@device_function function byte_perm(x::Union{Int32, UInt32, Int16, UInt16, Int8, UInt8},
                                    y::Union{Int32, UInt32, Int16, UInt16, Int8, UInt8},
                                    z::Union{Int32, UInt32, Int16, UInt16, Int8, UInt8})
    # Reinterpret the input values instead of letting `ccall` convert them with a range check
    x %= UInt32
    y %= UInt32
    z %= UInt32
    ccall("extern __nv_byte_perm", llvmcall, Int32, (UInt32, UInt32, UInt32), x, y, z)
end

"""
    prmt(x, y, sel)

Select four bytes from the 64-bit value formed by `y` (high) and `x` (low), mapped to the
PTX `prmt` instruction in its default mode. Each of the four low nibbles of `sel` picks
the byte for the matching result position: bits 0-2 index one of the eight input bytes,
and bit 3 replicates the sign (most significant bit) of that byte over all 8 bits
instead of copying it.

Unlike `byte_perm`, which ignores bit 3, this exposes the sign-replication
feature, which is useful for sign-extending packed 8-bit values.
"""
@device_function function prmt(x::Union{Int32, UInt32, Int16, UInt16, Int8, UInt8},
                               y::Union{Int32, UInt32, Int16, UInt16, Int8, UInt8},
                               sel::Union{Int32, UInt32, Int16, UInt16, Int8, UInt8})
    # Reinterpret the input values instead of letting `ccall` convert them with a range check
    x %= UInt32
    y %= UInt32
    sel %= UInt32
    ccall("llvm.nvvm.prmt", llvmcall, UInt32, (UInt32, UInt32, UInt32), x, y, sel)
end

"""
    dp4a(a, b, c)

Packed 4-element int8 (or uint8) dot product with 32-bit accumulation, mapped to a single
PTX `dp4a` instruction on sm_61+.

The semantics depend on the signedness of `a` and `b`:

- `dp4a(a::Int32,  b::Int32,  c::Int32)  -> Int32`  — signed × signed
- `dp4a(a::Int32,  b::UInt32, c::Int32)  -> Int32`  — signed × unsigned
- `dp4a(a::UInt32, b::Int32,  c::Int32)  -> Int32`  — unsigned × signed
- `dp4a(a::UInt32, b::UInt32, c::UInt32) -> UInt32` — unsigned × unsigned

Each 32-bit argument `a` and `b` is interpreted as four packed 8-bit integers. The result
is `c + a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]` where the individual byte
extractions respect the signed/unsigned interpretation of each operand.

!!! note
    Requires compute capability sm_61 or higher.
"""
function dp4a end

@static if LLVM.version() >= v"21"
    # LLVM 21 added @llvm.nvvm.idp4a.[us].[us]; prefer the intrinsic over inline PTX so
    # the instruction participates in optimization and instruction selection.
    @device_function function dp4a(a::Int32, b::Int32, c::Int32)
        require_sm_61()
        ccall("llvm.nvvm.idp4a.s.s", llvmcall, Int32, (Int32, Int32, Int32), a, b, c)
    end

    @device_function function dp4a(a::Int32, b::UInt32, c::Int32)
        require_sm_61()
        ccall("llvm.nvvm.idp4a.s.u", llvmcall, Int32, (Int32, UInt32, Int32), a, b, c)
    end

    @device_function function dp4a(a::UInt32, b::Int32, c::Int32)
        require_sm_61()
        ccall("llvm.nvvm.idp4a.u.s", llvmcall, Int32, (UInt32, Int32, Int32), a, b, c)
    end

    @device_function function dp4a(a::UInt32, b::UInt32, c::UInt32)
        require_sm_61()
        ccall("llvm.nvvm.idp4a.u.u", llvmcall, UInt32, (UInt32, UInt32, UInt32), a, b, c)
    end
else
    @device_function function dp4a(a::Int32, b::Int32, c::Int32)
        require_sm_61()
        @asmcall("dp4a.s32.s32 \$0, \$1, \$2, \$3;", "=r,r,r,r", false,
                 Int32, Tuple{Int32, Int32, Int32}, a, b, c)
    end

    @device_function function dp4a(a::Int32, b::UInt32, c::Int32)
        require_sm_61()
        @asmcall("dp4a.s32.u32 \$0, \$1, \$2, \$3;", "=r,r,r,r", false,
                 Int32, Tuple{Int32, UInt32, Int32}, a, b, c)
    end

    @device_function function dp4a(a::UInt32, b::Int32, c::Int32)
        require_sm_61()
        @asmcall("dp4a.u32.s32 \$0, \$1, \$2, \$3;", "=r,r,r,r", false,
                 Int32, Tuple{UInt32, Int32, Int32}, a, b, c)
    end

    @device_function function dp4a(a::UInt32, b::UInt32, c::UInt32)
        require_sm_61()
        @asmcall("dp4a.u32.u32 \$0, \$1, \$2, \$3;", "=r,r,r,r", false,
                 UInt32, Tuple{UInt32, UInt32, UInt32}, a, b, c)
    end
end


## floating-point handling

# NOTE: not using libdevice's `__nv_nearbyint`, which calls `llvm.nvvm.round.*`: LLVM 15
#       (Julia 1.10) simplifies that to `llvm.round`, which rounds ties away from zero.
@device_function nearbyint(x::Float64) = ccall("llvm.nearbyint.f64", llvmcall, Cdouble, (Cdouble,), x)
@device_function nearbyint(x::Float32) = ccall("llvm.nearbyint.f32", llvmcall, Cfloat, (Cfloat,), x)

@device_function nextafter(x::Float64, y::Float64) = ccall("extern __nv_nextafter", llvmcall, Cdouble, (Cdouble, Cdouble), x, y)
@device_function nextafter(x::Float32, y::Float32) = ccall("extern __nv_nextafterf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)


## roots and powers

# NVPTX has native `rsqrt.approx.{f32,f64}`; call the intrinsic directly. The
# obvious alternative, `@fastmath 1/sqrt(x)`, also lowers to `rsqrt.approx`
# (via `PTXRSqrtFastPass`), but is too aggressive wrt. fast-math behavior.
@device_function rsqrt(x::Float64) = ccall("llvm.nvvm.rsqrt.approx.d", llvmcall, Cdouble, (Cdouble,), x)
@device_function rsqrt(x::Float32) = ccall("llvm.nvvm.rsqrt.approx.f", llvmcall, Cfloat, (Cfloat,), x)
@device_function rsqrt(x::Float16) = Float16(rsqrt(Float32(x)))

@device_override Base.cbrt(x::Float64) = ccall("extern __nv_cbrt", llvmcall, Cdouble, (Cdouble,), x)
@device_override Base.cbrt(x::Float32) = ccall("extern __nv_cbrtf", llvmcall, Cfloat, (Cfloat,), x)

@device_function rcbrt(x::Float64) = ccall("extern __nv_rcbrt", llvmcall, Cdouble, (Cdouble,), x)
@device_function rcbrt(x::Float32) = ccall("extern __nv_rcbrtf", llvmcall, Cfloat, (Cfloat,), x)

@device_override Base.:(^)(x::Float64, y::Float64) = ccall("llvm.pow.f64", llvmcall, Cdouble, (Cdouble, Cdouble), x, y)
@device_override Base.:(^)(x::Float32, y::Float32) = ccall("extern __nv_powf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)
@device_override FastMath.pow_fast(x::Float32, y::Float32) = ccall("extern __nv_fast_powf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)
# pow_fast: Base methods call llvm.powi which NVPTX cannot lower (#3065)
@device_override @assume_effects :foldable @inline function FastMath.pow_fast(x::Float64, y::Integer)
    y == -1 && return inv(x)
    y == 0 && return one(x)
    y == 1 && return x
    y == 2 && return x*x
    y == 3 && return x*x*x
    x ^ y  # no fast variant for Float64; uses __nv_pow
end
@device_override @assume_effects :foldable @inline function FastMath.pow_fast(x::Float32, y::Integer)
    y == -1 && return inv(x)
    y == 0 && return one(x)
    y == 1 && return x
    y == 2 && return x*x
    y == 3 && return x*x*x
    # __nv_fast_powf computes exp2(y * log2(x)), which is NaN for x < 0, so take the power of
    # abs(x) and copy the sign of x for odd y, like LLVM's AMDGPU expansion of fast `pown`.
    # the parity comes from the integer y, since Float32(y) may round to an even number.
    r = FastMath.pow_fast(abs(x), Float32(y))  # uses __nv_fast_powf
    ifelse(isodd(y), copysign(r, x), r)
end
@device_override @assume_effects :foldable @inline function FastMath.pow_fast(x::Float16, y::Integer)
    y == -1 && return inv(x)
    y == 0 && return one(x)
    y == 1 && return x
    y == 2 && return x*x
    y == 3 && return x*x*x
    Float16(FastMath.pow_fast(Float32(x), y))
end

# stay with Base's semantics and avoid the drift of libdevice's integer powers,
# which square at the working precision.
@device_function powi(x::Float64, y::Int32) = ccall("extern __nv_powi", llvmcall, Cdouble, (Cdouble, Int32), x, y)
@device_function powi(x::Float32, y::Int32) = ccall("extern __nv_powif", llvmcall, Cfloat, (Cfloat, Int32), x, y)

# Base's `^(::Float, ::Integer)` calls `power_by_squaring`, whose
# `trailing_zeros` loop emits `cttz_int`, so convert and defer to `__nv_pow`.
# the float exponent may round to an even number, so take the sign from y.
@device_override @assume_effects :foldable @inline function Base.:(^)(x::Float32, y::Integer)
    y == -1 && return inv(x)
    y == 0 && return one(x)
    y == 1 && return x
    y == 2 && return x*x
    y == 3 && return x*x*x
    r = abs(x) ^ Float32(y)
    ifelse(isodd(y), copysign(r, x), r)
end
@device_override @assume_effects :foldable @inline function Base.:(^)(x::Float64, y::Integer)
    y == -1 && return inv(x)
    y == 0 && return one(x)
    y == 1 && return x
    y == 2 && return x*x
    y == 3 && return x*x*x
    r = abs(x) ^ Float64(y)
    ifelse(isodd(y), copysign(r, x), r)
end

## rounding and selection

# Julia's floating-point min/max match IEEE 754-2019 minimum/maximum, i.e.,
# `llvm.minimum`/`llvm.maximum`, which the external back-end legalizes for every
# subtarget: native min.NaN/max.NaN instructions on sm_80+, an expansion with
# NaN/signed-zero fix-ups elsewhere. Don't be tempted to use `llvm.minnum`
# (libdevice's `__nv_fmin`) with a NaN fix-up instead: its loose signed-zero
# semantics leak into constant folding, e.g., folding `min(0.0, -0.0)` to
# `0.0` where the host returns `-0.0` (#2111).
# Julia 1.12+ lowers `Base.min` to `llvm.minimum` by itself; keep the overrides
# for uniform codegen on older versions.
@device_override Base.min(x::Float32, y::Float32) =
    ccall("llvm.minimum.f32", llvmcall, Float32, (Float32, Float32), x, y)
@device_override Base.min(x::Float64, y::Float64) =
    ccall("llvm.minimum.f64", llvmcall, Float64, (Float64, Float64), x, y)

@device_override Base.max(x::Float32, y::Float32) =
    ccall("llvm.maximum.f32", llvmcall, Float32, (Float32, Float32), x, y)
@device_override Base.max(x::Float64, y::Float64) =
    ccall("llvm.maximum.f64", llvmcall, Float64, (Float64, Float64), x, y)

# Base's AbstractFloat minmax simply calls min/max, but Julia 1.10/1.11 had
# open-coded definitions for Float32/Float64; override for uniform codegen.
@device_override Base.minmax(x::Float32, y::Float32) = min(x, y), max(x, y)
@device_override Base.minmax(x::Float64, y::Float64) = min(x, y), max(x, y)

@device_function saturate(x::Float32) = ccall("extern __nv_saturatef", llvmcall, Cfloat, (Cfloat,), x)


## division and remainder

@device_override Base.rem(x::Float64, y::Float64) = ccall("extern __nv_fmod", llvmcall, Cdouble, (Cdouble, Cdouble), x, y)
@device_override Base.rem(x::Float32, y::Float32) = ccall("extern __nv_fmodf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)
@device_override Base.rem(x::Float16, y::Float16) = Float16(rem(Float32(x), Float32(y)))

@device_override Base.rem(x::Float64, y::Float64, ::RoundingMode{:Nearest}) = ccall("extern __nv_remainder", llvmcall, Cdouble, (Cdouble, Cdouble), x, y)
@device_override Base.rem(x::Float32, y::Float32, ::RoundingMode{:Nearest}) = ccall("extern __nv_remainderf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)
@device_override Base.rem(x::Float16, y::Float16, ::RoundingMode{:Nearest}) = Float16(rem(Float32(x), Float32(y), RoundNearest))

# `Base.FastMath.inv_fast(::AbstractFloat)` is unimplemented upstream (only
# `Complex` has a method) and the catch-all fallback drops `afn`
@device_override FastMath.inv_fast(x::Union{Float16, Float32, Float64}) =
    FastMath.div_fast(one(x), x)


## distributions

# TODO: override StatsFun.jl?

@device_function normcdf(x::Float64) = ccall("extern __nv_normcdf", llvmcall, Cdouble, (Cdouble,), x)
@device_function normcdf(x::Float32) = ccall("extern __nv_normcdff", llvmcall, Cfloat, (Cfloat,), x)

@device_function normcdfinv(x::Float64) = ccall("extern __nv_normcdfinv", llvmcall, Cdouble, (Cdouble,), x)
@device_function normcdfinv(x::Float32) = ccall("extern __nv_normcdfinvf", llvmcall, Cfloat, (Cfloat,), x)


#
# Unsorted
#

@device_override Base.hypot(x::Float64, y::Float64) = ccall("extern __nv_hypot", llvmcall, Cdouble, (Cdouble, Cdouble), x, y)
@device_override Base.hypot(x::Float32, y::Float32) = ccall("extern __nv_hypotf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)

# `Base.fma(::Float16,...)` branches on `jl_have_fma`
#
# Float16 uses `Base.llvmcall`: `ccall(..., llvmcall)` roots the memory its arguments were
# loaded from, which keeps e.g. `Complex{Float16}` fields in memory and leads to redundant
# shared memory loads. switch back once JuliaLang/julia#64079 is merged.
#@device_override Base.fma(x::Float16, y::Float16, z::Float16) =
#    ccall("llvm.fma.f16", llvmcall, Float16, (Float16, Float16, Float16), x, y, z)
@device_override Base.fma(x::Float16, y::Float16, z::Float16) = Base.llvmcall(
    ("""
     declare half @llvm.fma.f16(half, half, half)
     define half @entry(half %x, half %y, half %z) #0 {
       %r = call half @llvm.fma.f16(half %x, half %y, half %z)
       ret half %r
     }
     attributes #0 = { alwaysinline }""", "entry"),
    Float16, Tuple{Float16, Float16, Float16}, x, y, z)

# `Base.muladd(x, y, z) = fma(x, y, z)` is the natural choice on GPU: NVPTX
# always lowers `llvm.fmuladd.fXX` to `fma.rn`, and routing through
# `llvm.fmuladd` (rather than Julia's default `fmul contract + fadd contract`)
# keeps the fusion robust under vectorization (per JuliaGPU/CUDA.jl#3149).
@device_override Base.muladd(x::Float64, y::Float64, z::Float64) =
    ccall("llvm.fmuladd.f64", llvmcall, Cdouble, (Cdouble, Cdouble, Cdouble), x, y, z)
@device_override Base.muladd(x::Float32, y::Float32, z::Float32) =
    ccall("llvm.fmuladd.f32", llvmcall, Cfloat, (Cfloat, Cfloat, Cfloat), x, y, z)
# see `fma` above for why this doesn't use `ccall`
#@device_override Base.muladd(x::Float16, y::Float16, z::Float16) =
#    ccall("llvm.fmuladd.f16", llvmcall, Float16, (Float16, Float16, Float16), x, y, z)
@device_override Base.muladd(x::Float16, y::Float16, z::Float16) = Base.llvmcall(
    ("""
     declare half @llvm.fmuladd.f16(half, half, half)
     define half @entry(half %x, half %y, half %z) #0 {
       %r = call half @llvm.fmuladd.f16(half %x, half %y, half %z)
       ret half %r
     }
     attributes #0 = { alwaysinline }""", "entry"),
    Float16, Tuple{Float16, Float16, Float16}, x, y, z)

# Directed rounding for binary arithmetic and fma. NVPTX exposes
# `{add,mul,div,fma}.{rn,rz,rm,rp}.{f32,f64}` directly; there is no `sub`
# intrinsic, so subtraction reuses add(x, -y) (negation is bit-exact for IEEE
# floats). Names match the CUDA C intrinsics (`__fadd_rn`, `__dadd_rn`, ...) so
# users porting from CUDA C can find the corresponding Julia method by dropping
# the `__f`/`__d` prefix. We don't extend `Base.fma` / `Base.:+` etc. with a
# `RoundingMode` argument because Base has no precedent for per-call rounding
# on hardware floats (BigFloat reads a thread-local mode instead).
for rnd in ("rn", "rz", "rm", "rp")
    for op in (:add, :mul, :div)
        fname = Symbol(op, :_, rnd)
        if rnd == "rn" && op !== :div && Base.libllvm_version < v"18"
            # LLVM 17 and older fold these into a plain fadd/fmul, which the back-end then
            # contracts into an fma (llvm/llvm-project#76870)
            asm_f = "$op.rn.f32 \$0, \$1, \$2;"
            asm_d = "$op.rn.f64 \$0, \$1, \$2;"
            @eval @device_function $fname(x::Float32, y::Float32) =
                @asmcall($asm_f, "=f,f,f", Float32, Tuple{Float32, Float32}, x, y)
            @eval @device_function $fname(x::Float64, y::Float64) =
                @asmcall($asm_d, "=d,d,d", Float64, Tuple{Float64, Float64}, x, y)
            continue
        end
        intrinsic_f = "llvm.nvvm.$(op).$(rnd).f"
        intrinsic_d = "llvm.nvvm.$(op).$(rnd).d"
        @eval @device_function $fname(x::Float32, y::Float32) =
            ccall($intrinsic_f, llvmcall, Cfloat, (Cfloat, Cfloat), x, y)
        @eval @device_function $fname(x::Float64, y::Float64) =
            ccall($intrinsic_d, llvmcall, Cdouble, (Cdouble, Cdouble), x, y)
    end

    # NVPTX has no sub.<rnd> intrinsic; reuse add with negated y.
    sub_fname = Symbol(:sub_, rnd)
    add_fname = Symbol(:add_, rnd)
    @eval @device_function $sub_fname(x::T, y::T) where {T<:Union{Float32, Float64}} =
        $add_fname(x, -y)

    fma_fname = Symbol(:fma_, rnd)
    intrinsic_f = "llvm.nvvm.fma.$(rnd).f"
    intrinsic_d = "llvm.nvvm.fma.$(rnd).d"
    @eval @device_function $fma_fname(x::Float32, y::Float32, z::Float32) =
        ccall($intrinsic_f, llvmcall, Cfloat, (Cfloat, Cfloat, Cfloat), x, y, z)
    @eval @device_function $fma_fname(x::Float64, y::Float64, z::Float64) =
        ccall($intrinsic_d, llvmcall, Cdouble, (Cdouble, Cdouble, Cdouble), x, y, z)
end

# Directed rounding for square root and reciprocal (`{sqrt,rcp}.{rn,rz,rm,rp}.{f32,f64}`),
# again named after CUDA C (`__fsqrt_rn`, `__dsqrt_rn`, `__frcp_rn`, ...).
for rnd in ("rn", "rz", "rm", "rp"), op in (:sqrt, :rcp)
    fname = Symbol(op, :_, rnd)
    intrinsic_f = "llvm.nvvm.$(op).$(rnd).f"
    intrinsic_d = "llvm.nvvm.$(op).$(rnd).d"
    @eval @device_function $fname(x::Float32) =
        ccall($intrinsic_f, llvmcall, Cfloat, (Cfloat,), x)
    @eval @device_function $fname(x::Float64) =
        ccall($intrinsic_d, llvmcall, Cdouble, (Cdouble,), x)
end

# Base converts with a directed rounding mode by rounding to nearest and then stepping by
# one ulp, while PTX can convert in any rounding mode (`cvt.{rz,rm,rp}.f32.f64`).
for (mode, rnd) in ((:ToZero, "rz"), (:Down, "rm"), (:Up, "rp"))
    intrinsic = "llvm.nvvm.d2f.$(rnd)"
    @eval @device_override Base.Float32(x::Float64, ::RoundingMode{$(QuoteNode(mode))}) =
        ccall($intrinsic, llvmcall, Cfloat, (Cdouble,), x)
end

@device_function sad(x::Int32, y::Int32, z::Int32) = ccall("extern __nv_sad", llvmcall, Int32, (Int32, Int32, Int32), x, y, z)
# NOTE: the unsigned variants declare unsigned argument and return types (the LLVM types
#       are identical), as converting to and from `Int32` would throw for large values.
@device_function sad(x::UInt32, y::UInt32, z::UInt32) = ccall("extern __nv_usad", llvmcall, UInt32, (UInt32, UInt32, UInt32), x, y, z)

@device_function dim(x::Float64, y::Float64) = ccall("extern __nv_fdim", llvmcall, Cdouble, (Cdouble, Cdouble), x, y)
@device_function dim(x::Float32, y::Float32) = ccall("extern __nv_fdimf", llvmcall, Cfloat, (Cfloat, Cfloat), x, y)

# multiplies the low 24 bits of the inputs, keeping the low 32 bits of the product
@device_function mul24(x::Int32, y::Int32) = ((x << 8) >> 8) * ((y << 8) >> 8)
@device_function mul24(x::UInt32, y::UInt32) = (x & 0x00ffffff) * (y & 0x00ffffff)

@device_function mul64hi(x::T, y::T) where {T<:Union{Int64, UInt64}} = (widemul(x, y) >> 64) % T
@device_function mulhi(x::T, y::T) where {T<:Union{Int32, UInt32}} = (widemul(x, y) >> 32) % T

@device_function hadd(x::T, y::T) where {T<:Union{Int32, UInt32}} = ((widen(x) + widen(y)) >> 1) % T
@device_function rhadd(x::T, y::T) where {T<:Union{Int32, UInt32}} = ((widen(x) + widen(y) + 1) >> 1) % T

@device_function scalbn(x::Float64, y::Int32) = ccall("extern __nv_scalbn", llvmcall, Cdouble, (Cdouble, Int32), x, y)
@device_function scalbn(x::Float32, y::Int32) = ccall("extern __nv_scalbnf", llvmcall, Cfloat, (Cfloat, Int32), x, y)

@device_function norm3df(x::Float32, y::Float32, z::Float32) = ccall("extern __nv_norm3df", llvmcall, Cfloat, (Cfloat, Cfloat, Cfloat), x, y, z)
@device_function rnorm3df(x::Float32, y::Float32, z::Float32) = ccall("extern __nv_rnorm3df", llvmcall, Cfloat, (Cfloat, Cfloat, Cfloat), x, y, z)
