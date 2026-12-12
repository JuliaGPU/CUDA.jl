export WMMA
module WMMA

import ..LLVM
using ..CUDACore: AS, GPUCompiler, @device_function, @device_override,
                  require_sm_70, require_sm_72, require_sm_80
using Core: LLVMPtr
using BFloat16s: BFloat16

################################################################################
# TYPES
################################################################################

export FragmentLayout, RowMajor, ColMajor, Unspecified

"""
    WMMA.FragmentLayout

Abstract type that specifies the storage layout of a matrix.

Possible values are [`WMMA.RowMajor`](@ref), [`WMMA.ColMajor`](@ref) and [`WMMA.Unspecified`](@ref).
"""
abstract type FragmentLayout end

"""
    WMMA.RowMajor

Type that represents a matrix stored in row major (C style) order.
"""
struct RowMajor <: FragmentLayout end

"""
    WMMA.ColMajor

Type that represents a matrix stored in column major (Julia style) order.
"""
struct ColMajor <: FragmentLayout end

"""
    WMMA.Unspecified

Type that represents a matrix stored in an unspecified order.

!!! warning

    This storage format is not valid for all WMMA operations!
"""
struct Unspecified <: FragmentLayout end


export MatrixA, MatrixB, Accumulator

"""
    WMMA.FragmentUse

Abstract type that specifies the role of a fragment in the multiply-accumulate operation
``D = A \\cdot B + C``: [`WMMA.MatrixA`](@ref), [`WMMA.MatrixB`](@ref) or
[`WMMA.Accumulator`](@ref) (for ``C`` and ``D``).
"""
abstract type FragmentUse end

"""
    WMMA.MatrixA

Type that represents a fragment of the matrix ``A``.
"""
struct MatrixA <: FragmentUse end

"""
    WMMA.MatrixB

Type that represents a fragment of the matrix ``B``.
"""
struct MatrixB <: FragmentUse end

"""
    WMMA.Accumulator

Type that represents a fragment of the matrix ``C`` or ``D``.
"""
struct Accumulator <: FragmentUse end


export Fragment

"""
    WMMA.Fragment{M, N, K, FS, T, L, U}

Type that represents per-thread intermediate results of WMMA operations: the `FS` elements
of type `T` that a thread holds of a matrix with use `U` (see [`WMMA.FragmentUse`](@ref))
and layout `L`, in an operation of shape `(M, N, K)`.

You can access individual elements using the `x` member or `[]` operator, but beware that the exact ordering of elements is unspecified.

The number of elements `FS` is determined by the operation: the loads and [`WMMA.fill_c`](@ref) return fragments
of the right size, and [`WMMA.mma`](@ref) and [`WMMA.store_d`](@ref) only accept those.
"""
struct Fragment{M, N, K, FS, T, L <: FragmentLayout, U <: FragmentUse}
    x::NTuple{FS, T}
end

for f in (:getindex, :setindex!, :firstindex, :lastindex)
    @eval Base.$f(frag::Fragment, args...) = $f(frag.x, args...)
end


export Config

"""
    WMMA.Config{M, N, K, d_type}

Type that contains all information for WMMA operations that cannot be inferred from the argument's types.

WMMA instructions calculate the matrix multiply-accumulate operation ``D = A \\cdot B + C``, where ``A`` is a ``M \\times K`` matrix,
``B`` a ``K \\times N`` matrix, and ``C`` and ``D`` are ``M \\times N`` matrices.
`d_type` refers to the type of the elements of matrix ``D``.

The supported combinations are:

| ``A`` and ``B`` | ``C``                | ``D``                | `(M, N, K)`                                | Compute capability |
|:----------------|:---------------------|:---------------------|:-------------------------------------------|:-------------------|
| `Float16`       | `Float16`, `Float32` | `Float16`, `Float32` | `(16, 16, 16)`, `(32, 8, 16)`, `(8, 32, 16)` | 7.0                |
| `Int8`, `UInt8` | `Int32`              | `Int32`              | `(16, 16, 16)`, `(32, 8, 16)`, `(8, 32, 16)` | 7.2                |
| `BFloat16`      | `Float32`            | `Float32`            | `(16, 16, 16)`, `(32, 8, 16)`, `(8, 32, 16)` | 8.0                |
| `Float32` (TF32)| `Float32`            | `Float32`            | `(16, 16, 8)`                              | 8.0                |
| `Float64`       | `Float64`            | `Float64`            | `(8, 8, 4)`                                | 8.0                |

All WMMA operations take a `Config` argument. Loads and [`WMMA.fill_c`](@ref) only use its
shape; the element types come from the pointer or value.

`Float32` matrices ``A`` and ``B`` are multiplied in TensorFloat-32 precision, which has the
range of `Float32` and the precision of `Float16`: [`WMMA.mma`](@ref) rounds their elements
to the nearest TF32 value (ties away from zero).

# Examples
```jldoctest
julia> config = WMMA.Config{16, 16, 16, Float32}
CUDACore.WMMA.Config{16, 16, 16, Float32}
```
"""
struct Config{M, N, K, d_type} end

################################################################################
# SUPPORTED OPERATIONS
################################################################################

# PTX type => (element type in memory and in `Fragment.x`, type of the registers that the
# LLVM intrinsics take and return)
const ptx_types = Dict(
    :f16  => (Float16,  NTuple{2, VecElement{Float16}}),
    :bf16 => (BFloat16, UInt32),
    :tf32 => (Float32,  UInt32),
    :f32  => (Float32,  Float32),
    :f64  => (Float64,  Float64),
    :s8   => (Int8,     UInt32),
    :u8   => (UInt8,    UInt32),
    :s32  => (Int32,    Int32),
)

# The supported operations, after NVVM_MMA_OPS.all_wmma_ops in LLVM's IntrinsicsNVVM.td,
# with the compute capability they require. Only f64 operations take a rounding modifier.
const cube = [(16, 16, 16), (32, 8, 16), (8, 32, 16)]
const ops = [
    (shapes=cube,        ab=[:f16],      c=[:f16, :f32], d=[:f16, :f32], sm=70, rounding=false),
    (shapes=cube,        ab=[:s8, :u8],  c=[:s32],       d=[:s32],       sm=72, rounding=false),
    (shapes=cube,        ab=[:bf16],     c=[:f32],       d=[:f32],       sm=80, rounding=false),
    (shapes=[(16, 16, 8)], ab=[:tf32],   c=[:f32],       d=[:f32],       sm=80, rounding=false),
    (shapes=[(8, 8, 4)], ab=[:f64],      c=[:f64],       d=[:f64],       sm=80, rounding=true),
]

const layouts = [:row => RowMajor, :col => ColMajor]
const address_spaces = ["" => AS.Generic, "shared" => AS.Shared, "global" => AS.Global]
const rounding_modifiers = [:rn => RoundNearest, :rz => RoundToZero, :rm => RoundDown, :rp => RoundUp]

geometry((M, N, K)) = "m$(M)n$(N)k$(K)"

# The elements of a matrix that each thread holds: an equal share, except for f16 inputs,
# which every thread holds 16 elements of.
function fragment_length(mat, ptx, (M, N, K))
    ptx === :f16 && mat in (:a, :b) && return 16
    rows, cols = mat === :a ? (M, K) : mat === :b ? (K, N) : (M, N)
    return rows * cols ÷ 32
end
function register_count(mat, ptx, shape)
    T, R = ptx_types[ptx]
    return fragment_length(mat, ptx, shape) * sizeof(T) ÷ sizeof(R)
end

# The fragments that can be loaded (a, b, c) or stored (d), with the least compute
# capability of the operations that use them: f32 accumulators of f16 and bf16 operations
# need sm_70, not sm_80.
const fragments = let fragments = Dict{Tuple{Symbol, NTuple{3, Int}, Symbol}, Int}()
    for op in ops, shape in op.shapes,
        (mat, types) in (:a => op.ab, :b => op.ab, :c => op.c, :d => op.d), ptx in types
        key = (mat, shape, ptx)
        fragments[key] = min(get(fragments, key, op.sm), op.sm)
    end
    sort!(collect(fragments))
end

################################################################################
# REGISTERS
################################################################################

# The intrinsics return several registers as an LLVM struct, which only a Julia struct with
# as many fields lowers to (an `NTuple` is an LLVM array). See CUDAnative.jl#587.
for n in unique(register_count(mat, ptx, shape) for ((mat, shape, ptx), _) in fragments)
    n == 1 && continue
    name = Symbol(:Registers, n)
    @eval struct $name{R}
        $((:($(Symbol(:x, i))::R) for i in 1:n)...)
    end
    @eval @inline registers(x::$name) = $(Expr(:tuple, (:(x.$(Symbol(:x, i))) for i in 1:n)...))
end
@inline registers(x) = (x,)
return_type(R, n) = n == 1 ? R : :($(Symbol(:Registers, n)){$R})

# Fragments hold elements, the intrinsics take and return registers. Several 8- or 16-bit
# elements are packed in a register, low bits first.
const Packed = Union{Int8, UInt8, BFloat16}
uint(::Type{T}) where {T} = sizeof(T) == 1 ? UInt8 : UInt16

@inline unpack(::Type{T}, regs::NTuple{N, T}) where {N, T} = regs
@inline unpack(::Type{Float16}, regs::NTuple{N, NTuple{2, VecElement{Float16}}}) where {N} =
    ntuple(i -> regs[(i + 1) ÷ 2][2 - i % 2].value, Val(2N))
@inline function unpack(::Type{T}, regs::NTuple{N, UInt32}) where {N, T <: Packed}
    per = 4 ÷ sizeof(T)
    ntuple(Val(N * per)) do i
        reg = regs[(i - 1) ÷ per + 1]
        reinterpret(T, (reg >> (8 * sizeof(T) * ((i - 1) % per))) % uint(T))
    end
end

# TF32 registers hold values in the Float32 encoding
@inline unpack(::Type{Float32}, regs::NTuple{N, UInt32}) where {N} = map(r -> reinterpret(Float32, r), regs)

@inline pack(::Type{R}, x::NTuple{N, R}) where {N, R} = x
@inline pack(::Type{NTuple{2, VecElement{Float16}}}, x::NTuple{N, Float16}) where {N} =
    ntuple(i -> (VecElement(x[2i - 1]), VecElement(x[2i])), Val(N ÷ 2))
@inline function pack(::Type{UInt32}, x::NTuple{N, T}) where {N, T <: Packed}
    per = 4 ÷ sizeof(T)
    ntuple(Val(N ÷ per)) do i
        reg = UInt32(0)
        for j in 1:per
            bits = reinterpret(uint(T), x[(i - 1) * per + j])
            reg |= UInt32(bits) << (8 * sizeof(T) * (j - 1))
        end
        reg
    end
end
# Values have to be converted to TF32 before an operation uses them (what the hardware does
# with other Float32 values is implementation-defined): round like CUDA's `__float_to_tf32`.
@inline pack(::Type{UInt32}, x::NTuple{N, Float32}) where {N} = map(tf32, x)
@device_function @inline tf32(x::Float32) =
    ccall("llvm.nvvm.f2tf32.rna", llvmcall, UInt32, (Float32,), x)

################################################################################
# LOW LEVEL API
################################################################################

@doc """
    WMMA.llvm_wmma_load_{matrix}_{layout}_{shape}_{addr_space}_stride_{elem_type}(src_addr, stride)

Wrapper around the LLVM intrinsic `@llvm.nvvm.wmma.{shape}.load.{matrix}.{layout}.stride.{elem_type}`.

# Arguments
- `src_addr`: The memory address to load from.
- `stride`: The leading dimension of the matrix, in numbers of elements.

# Placeholders
- `{matrix}`: The matrix to load. Can be `a`, `b` or `c`.
- `{layout}`: The storage layout for the matrix. Can be `row` or `col`, for row major (C style) or column major (Julia style), respectively.
- `{shape}`: The overall shape of the MAC operation. Valid values are `m16n16k16`, `m32n8k16` and `m8n32k16`, `m16n16k8` for `tf32`, and `m8n8k4` for `f64`.
- `{addr_space}`: The address space of `src_addr`. Can be empty (generic addressing), `shared` or `global`.
- `{elem_type}`: The type of each element in the matrix. For `a` and `b` matrices, valid values are `f16` (half precision floating point),
                `bf16` (bfloat16), `tf32` (TensorFloat-32, loaded from `Float32` values; see `llvm_wmma_mma` for the values it requires), `s8` (byte signed integer), `u8` (byte unsigned integer)
                and `f64` (double precision floating point).
                For `c` matrices, valid values are `f16`, `f32` (full precision floating point), `s32` (32-bit signed integer) and `f64`.
                See [`WMMA.Config`](@ref) for the supported combinations.
"""
llvm_wmma_load() = error("Cannot call llvm_wmma_load without values for placeholders!")
export llvm_wmma_load

@doc """
    WMMA.llvm_wmma_store_d_{layout}_{shape}_{addr_space}_stride_{elem_type}(dst_addr, data, stride)

Wrapper around the LLVM intrinsic `@llvm.nvvm.wmma.{shape}.store.d.{layout}.stride.{elem_type}`.

# Arguments
- `dst_addr`: The memory address to store to.
- `data`: The ``D`` fragment to store.
- `stride`: The leading dimension of the matrix, in numbers of elements.

# Placeholders
- `{layout}`: The storage layout for the matrix. Can be `row` or `col`, for row major (C style) or column major (Julia style), respectively.
- `{shape}`: The overall shape of the MAC operation. Valid values are `m16n16k16`, `m32n8k16` and `m8n32k16`, `m16n16k8` for `tf32` inputs, and `m8n8k4` for `f64`.
- `{addr_space}`: The address space of `dst_addr`. Can be empty (generic addressing), `shared` or `global`.
- `{elem_type}`: The type of each element in the matrix. Valid values are `f16` (half precision floating point), `f32` (full precision floating point),
                `s32` (32-bit signed integer) and `f64` (double precision floating point).
"""
llvm_wmma_store() = error("Cannot call llvm_wmma_store without values for placeholders!")
export llvm_wmma_store

@doc """
    WMMA.llvm_wmma_mma_{a_layout}_{b_layout}_{shape}_{d_elem_type}_{c_elem_type}(a, b, c) or
    WMMA.llvm_wmma_mma_{a_layout}_{b_layout}_{shape}_{a_elem_type}(a, b, c) or
    WMMA.llvm_wmma_mma_{a_layout}_{b_layout}_{shape}_f64_{rnd}(a, b, c)

For `f16` inputs: wrapper around the LLVM intrinsic `@llvm.nvvm.wmma.{shape}.mma.{a_layout}.{b_layout}.{d_elem_type}.{c_elem_type}`
For `f64` operations: wrapper around the LLVM intrinsic `@llvm.nvvm.wmma.{shape}.mma.{a_layout}.{b_layout}.{rnd}.f64`
For all other operations: wrapper around the LLVM intrinsic `@llvm.nvvm.wmma.{shape}.mma.{a_layout}.{b_layout}.{a_elem_type}`

# Arguments
- `a`: The WMMA fragment corresponding to the matrix ``A``.
- `b`: The WMMA fragment corresponding to the matrix ``B``.
- `c`: The WMMA fragment corresponding to the matrix ``C``.

# Placeholders
- `{a_layout}`: The storage layout for matrix ``A``. Can be `row` or `col`, for row major (C style) or column major (Julia style), respectively. Note that this must match the layout used in the load operation.
- `{b_layout}`: The storage layout for matrix ``B``. Can be `row` or `col`, for row major (C style) or column major (Julia style), respectively. Note that this must match the layout used in the load operation.
- `{shape}`: The overall shape of the MAC operation. Valid values are `m16n16k16`, `m32n8k16` and `m8n32k16`, `m16n16k8` for `tf32`, and `m8n8k4` for `f64`.
- `{a_elem_type}`: The type of each element in the ``A`` matrix. Valid values are `s8` (byte signed integer), `u8` (byte unsigned integer), `bf16` (bfloat16)
                  and `tf32` (TensorFloat-32: the registers hold TF32 values in the `Float32` encoding, e.g. converted with `cvt.rna.tf32.f32`).
- `{d_elem_type}`: The type of each element in the resultant ``D`` matrix. Valid values are `f16` (half precision floating point) and `f32` (full precision floating point).
- `{c_elem_type}`: The type of each element in the ``C`` matrix. Valid values are `f16` (half precision floating point) and `f32` (full precision floating point).
- `{rnd}`: The rounding mode of an `f64` operation: `rn` (to nearest even), `rz` (toward zero), `rm` (toward `-Inf`) or `rp` (toward `+Inf`).

See [`WMMA.Config`](@ref) for the supported combinations.

!!! warning

    Remember that the shape, type and layout of all operations (be it MMA, load or store) **MUST** match.
    Otherwise, the behaviour is undefined!
"""
llvm_wmma_mma() = error("Cannot call llvm_wmma_mma without values for placeholders!")
export llvm_wmma_mma

################################################################################
# CUDA C-LIKE API
################################################################################

export load_a, load_b, load_c, mma, store_d, fill_c

function load_a end
function load_b end
function load_c end

"""
    WMMA.load_a(addr, stride, layout, config)
    WMMA.load_b(addr, stride, layout, config)
    WMMA.load_c(addr, stride, layout, config)

Load the matrix `a`, `b` or `c` from the memory location indicated by `addr`, and return the resulting [`WMMA.Fragment`](@ref).

# Arguments
- `addr`: The address to load the matrix from. Its element type determines that of the fragment.
- `stride`: The leading dimension of the matrix pointed to by `addr`, specified in number of elements.
- `layout`: The storage layout of the matrix. Possible values are [`WMMA.RowMajor`](@ref) and [`WMMA.ColMajor`](@ref).
- `config`: The WMMA configuration that should be used for loading this matrix. See [`WMMA.Config`](@ref).

See also: [`WMMA.Fragment`](@ref), [`WMMA.FragmentLayout`](@ref), [`WMMA.Config`](@ref)

!!! warning

    All threads in a warp **MUST** execute the load operation in lockstep, and have to use exactly the same arguments.
    Failure to do so will result in undefined behaviour.
"""
load_a, load_b, load_c

"""
    WMMA.mma(a, b, c, conf)
    WMMA.mma(a, b, c, conf, rounding)

Perform the matrix multiply-accumulate operation ``D = A \\cdot B + C``.

# Arguments

- `a`: The [`WMMA.Fragment`](@ref) corresponding to the matrix ``A``.
- `b`: The [`WMMA.Fragment`](@ref) corresponding to the matrix ``B``.
- `c`: The [`WMMA.Fragment`](@ref) corresponding to the matrix ``C``.
- `conf`: The [`WMMA.Config`](@ref) that should be used in this WMMA operation.
- `rounding`: The rounding mode of the operation: `RoundNearest` (the default), `RoundToZero`, `RoundDown` or `RoundUp`.
  Only `Float64` operations support modes other than `RoundNearest`.

!!! warning

    All threads in a warp **MUST** execute the `mma` operation in lockstep, and have to use exactly the same arguments.
    Failure to do so will result in undefined behaviour.
"""
function mma end

"""
    WMMA.store_d(addr, d, stride, layout, config)

Store the result matrix `d` to the memory location indicated by `addr`.

# Arguments
- `addr`: The address to store the matrix to.
- `d`: The [`WMMA.Fragment`](@ref) corresponding to the `d` matrix.
- `stride`: The leading dimension of the matrix pointed to by `addr`, specified in number of elements.
- `layout`: The storage layout of the matrix. Possible values are [`WMMA.RowMajor`](@ref) and [`WMMA.ColMajor`](@ref).
- `config`: The WMMA configuration that should be used for storing this matrix. See [`WMMA.Config`](@ref).

See also: [`WMMA.Fragment`](@ref), [`WMMA.FragmentLayout`](@ref), [`WMMA.Config`](@ref)

!!! warning

    All threads in a warp **MUST** execute the `store` operation in lockstep, and have to use exactly the same arguments.
    Failure to do so will result in undefined behaviour.
"""
function store_d end

"""
    WMMA.fill_c(value, config)

Return a [`WMMA.Fragment`](@ref) filled with the value `value`.

This operation is useful if you want to implement a matrix multiplication (and thus want to set ``C = O``).

# Arguments
- `value`: The value used to fill the fragment. Its type is the element type of the fragment, one of the types ``C`` can have (see [`WMMA.Config`](@ref)).
- `config`: The WMMA configuration that should be used for this WMMA operation. See [`WMMA.Config`](@ref).
"""
function fill_c end

# Combinations of arguments that no operation supports throw an error on the host, and fail
# to compile in device code instead of throwing at run time.
@noinline unsupported(::Val{msg}) where {msg} = throw(ArgumentError(String(msg)))
@device_override @generated function unsupported(::Val{msg}) where {msg}
    quote
        GPUCompiler.@static_assert false $(String(msg))
        throw(nothing)
    end
end

for (mat, f) in (:a => :load_a, :b => :load_b, :c => :load_c)
    msg = "WMMA.$f: no WMMA operation loads matrix $(uppercase(string(mat))) of this element type, layout, address space and shape"
    @eval $f(addr::LLVMPtr, stride::Number, layout::Type, config::Type{<:Config}) =
        unsupported($(Val(Symbol(msg))))
end
store_d(addr::LLVMPtr, d::Fragment, stride::Number, layout::Type, config::Type{<:Config}) =
    unsupported(Val(Symbol("WMMA.store_d: no WMMA operation stores a fragment of this type, with this element type, layout, address space and configuration")))
fill_c(value, config::Type{<:Config}) =
    unsupported(Val(Symbol("WMMA.fill_c: no WMMA operation has an accumulator of this element type and shape")))
mma(a::Fragment, b::Fragment, c::Fragment, config::Type{<:Config}, rounding::RoundingMode) =
    unsupported(Val(Symbol("WMMA.mma: unsupported combination of fragments, configuration and rounding mode. Float64 operations support RoundNearest, RoundToZero, RoundDown and RoundUp, all others only RoundNearest")))

@inline mma(a::Fragment, b::Fragment, c::Fragment, config::Type{<:Config}) =
    mma(a, b, c, config, RoundNearest)

################################################################################
# GENERATED METHODS
################################################################################

const uses = Dict(:a => MatrixA, :b => MatrixB, :c => Accumulator, :d => Accumulator)

# On LLVM versions with typed pointers, the intrinsic names include the pointee type.
const pointer_suffix = LLVM.version() < v"17" ? "i8" : ""

# Loads and stores, of every fragment in every layout and address space
for ((mat, shape, ptx), sm) in fragments, (layout, L) in layouts, (as_name, as) in address_spaces
    T, R = ptx_types[ptx]
    M, N, K = shape
    n = register_count(mat, ptx, shape)
    len = fragment_length(mat, ptx, shape)
    as = Int(as)
    op = mat === :d ? :store : :load
    intrinsic = "llvm.nvvm.wmma.$(geometry(shape)).$op.$mat.$layout.stride.$ptx.p$as$pointer_suffix"
    name = Symbol(join(filter(!isempty, string.(["llvm_wmma", op, mat, layout, geometry(shape), as_name, "stride", ptx])), "_"))
    require = Symbol(:require_sm_, sm)

    if mat === :d
        @eval begin
            @device_function function $name(dst_addr, data, stride)
                $require()
                ccall($intrinsic, llvmcall, Nothing, (LLVMPtr{$T, $as}, $(fill(R, n)...), Int32),
                      dst_addr, $((:(data[$i]) for i in 1:n)...), stride)
            end
            @doc (@doc llvm_wmma_store) $name

            @inline function store_d(addr::LLVMPtr{$T, $as}, d::Fragment{$M, $N, $K, $len, $T, Unspecified, Accumulator},
                                     stride::Number, ::Type{$L}, ::Type{Config{$M, $N, $K, $T}})
                $name(addr, pack($R, d.x), stride)
                return
            end
        end
    else
        # the fragment of C doesn't remember the layout it was loaded with
        FL = mat === :c ? Unspecified : L
        @eval begin
            @device_function function $name(src_addr, stride)
                $require()
                registers(ccall($intrinsic, llvmcall, $(return_type(R, n)), (LLVMPtr{$T, $as}, Int32),
                                src_addr, stride))
            end
            @doc (@doc llvm_wmma_load) $name

            @inline $(Symbol(:load_, mat))(addr::LLVMPtr{$T, $as}, stride::Number, ::Type{$L},
                                           ::Type{Config{$M, $N, $K, D}}) where {D} =
                Fragment{$M, $N, $K, $len, $T, $FL, $(uses[mat])}(unpack($T, $name(addr, stride)))
        end
    end
    @eval export $name
end

for ((mat, shape, ptx), _) in fragments
    mat === :c || continue
    T, _ = ptx_types[ptx]
    M, N, K = shape
    len = fragment_length(mat, ptx, shape)
    @eval @inline fill_c(value::$T, ::Type{Config{$M, $N, $K, D}}) where {D} =
        Fragment{$M, $N, $K, $len, $T, Unspecified, Accumulator}(ntuple(_ -> value, Val($len)))
end

# Multiply-accumulate operations, for every combination of layouts and rounding modifiers
for op in ops, shape in op.shapes, ab in op.ab, c in op.c, d in op.d,
    (a_layout, LA) in layouts, (b_layout, LB) in layouts,
    (rnd, mode) in (op.rounding ? rounding_modifiers : [Symbol() => RoundNearest])

    M, N, K = shape
    TA, RA = ptx_types[ab]
    TC, RC = ptx_types[c]
    TD, RD = ptx_types[d]
    na, nb, nc, nd = (register_count(m, t, shape) for (m, t) in ((:a, ab), (:b, ab), (:c, c), (:d, d)))
    la, lb, lc, ld = (fragment_length(m, t, shape) for (m, t) in ((:a, ab), (:b, ab), (:c, c), (:d, d)))

    # as in LLVM's MMA_SIGNATURE: f16 operations are named after D and C, others after A
    types = ab === :f16 ? [d, c] : [ab]
    modifiers = rnd === Symbol() ? [] : [rnd]
    intrinsic = join(["llvm.nvvm.wmma", geometry(shape), "mma", a_layout, b_layout, modifiers..., types...], ".")
    name = Symbol(join(["llvm_wmma_mma", a_layout, b_layout, geometry(shape), types..., modifiers...], "_"))
    require = Symbol(:require_sm_, op.sm)

    @eval begin
        @device_function function $name(a, b, c)
            $require()
            registers(ccall($intrinsic, llvmcall, $(return_type(RD, nd)),
                            ($(fill(RA, na)...), $(fill(RA, nb)...), $(fill(RC, nc)...)),
                            $((:(a[$i]) for i in 1:na)...), $((:(b[$i]) for i in 1:nb)...),
                            $((:(c[$i]) for i in 1:nc)...)))
        end
        @doc (@doc llvm_wmma_mma) $name
        export $name

        @inline mma(a::Fragment{$M, $N, $K, $la, $TA, $LA, MatrixA},
                    b::Fragment{$M, $N, $K, $lb, $TA, $LB, MatrixB},
                    c::Fragment{$M, $N, $K, $lc, $TC, Unspecified, Accumulator},
                    ::Type{Config{$M, $N, $K, $TD}}, ::$(typeof(mode))) =
            Fragment{$M, $N, $K, $ld, $TD, Unspecified, Accumulator}(
                unpack($TD, $name(pack($RA, a.x), pack($RA, b.x), pack($RC, c.x))))
    end
end

################################################################################
# BROADCASTING OVER WMMA FRAGMENTS
################################################################################

# Based on broadcasting implementation of Tuples in
# https://github.com/JuliaLang/julia/blob/master/base/broadcast.jl


# Custom broadcast style for Fragments
struct FragmentBroadcastStyle <: Broadcast.BroadcastStyle end

# Use this broadcasting style for Fragments
Base.BroadcastStyle(::Type{<:Fragment}) = FragmentBroadcastStyle()

# Broadcast style precedence rules
# If we broadcast a fragment with a scalar, we want the Fragment style to take precedence
Base.BroadcastStyle(s::FragmentBroadcastStyle, t::Broadcast.DefaultArrayStyle{0}) = s

# We don't want to convert fragments before broadcasting
Base.broadcastable(frag::Fragment) = frag

# Needed for broadcast machinery
Base.axes(frag::Fragment) = axes(frag.x)

# Helper functions to get element at specified index
@inline get_index(x, i) = x                    # scalar
@inline get_index(frag::Fragment, i) = frag[i] # Fragment

# Helper functions to get first fragment in broadcast call
@inline find_first_fragment(args::Tuple) = find_first_fragment(args[1], Base.tail(args))
@inline find_first_fragment(a::Fragment, tail) = a
@inline find_first_fragment(::Any, tail) = find_first_fragment(tail)

# Custom broadcast implementation that returns a Fragment
@inline function Base.copy(bc::Broadcast.Broadcasted{FragmentBroadcastStyle})
    dim = Broadcast.combine_axes(bc.args...)

    if length(dim) != 1
        throw(DimensionMismatch("WMMA fragment broadcast only supports one dimension!"))
    end

    N = length(dim[1])

    tuple = ntuple(i -> bc.f(map(arg -> get_index(arg, i), bc.args)...), Val(N))

    frag_ty = typeof(find_first_fragment(bc.args))
    return frag_ty(tuple)
end

end
