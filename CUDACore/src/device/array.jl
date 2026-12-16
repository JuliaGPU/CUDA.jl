# Contiguous on-device arrays

export CuDeviceArray, CuDeviceVector, CuDeviceMatrix, ldg


## construction

"""
    CuDeviceArray{T,N,A}(ptr, dims, [maxsize])

Construct an `N`-dimensional dense CUDA device array with element type `T` in address space
`A`, wrapping the pointer `ptr::LLVMPtr{T,A}`. `dims` is a tuple of `N` integers with the
length of each dimension. This is a low-level constructor: device arrays are normally
obtained by passing a `CuArray` to a kernel, or from `CuStaticSharedArray` and
`CuDynamicSharedArray`.

For an array of isbits unions, `maxsize` is the number of bytes from `ptr` to the type tag
bytes that select each element's type. It defaults to the size of the data,
`prod(dims) * Base.aligned_sizeof(T)`, which is right for an array that covers all of its
memory. Pass it when `ptr` or `dims` differ from those of the memory's allocation, as for a
view or a reshape.

Element accesses assume that `ptr` is aligned to the alignment of `T`. In global memory
(`A == AS.Global`), it should also be aligned to the largest power of two, up to 16 bytes,
that divides the element size `Base.aligned_sizeof(T)`, e.g., to 8 bytes for `ComplexF32`
and to 16 bytes for `NTuple{4,Float32}`, unless `T` is a union or has size zero.
Constructing a device array from a less-aligned pointer results in undefined behavior.
"""
CuDeviceArray

struct CuDeviceArray{T,N,A} <: DenseArray{T,N}
    ptr::LLVMPtr{T,A}
    # distance from `ptr` to the selector bytes of an array of isbits unions (see
    # `typetagdata`), which is the size of the data for an array that owns its memory
    maxsize::Int

    dims::Dims{N}
    len::Int

    # inner constructors, fully parameterized, exact types (ie. Int not <:Integer)
    CuDeviceArray{T,N,A}(ptr::LLVMPtr{T,A}, dims::Dims{N},
                         maxsize::Int=prod(dims)*aligned_sizeof(T)) where {T,A,N} =
        new(ptr, maxsize, dims, prod(dims))
end

# outer constructors, converting other integer types
CuDeviceArray{T,N,A}(ptr::LLVMPtr{T,A}, dims::NTuple{N,Integer}) where {T,A,N} =
    CuDeviceArray{T,N,A}(ptr, map(Int, dims))
CuDeviceArray{T,N,A}(ptr::LLVMPtr{T,A}, dims::NTuple{N,Integer},
                     maxsize::Integer) where {T,A,N} =
    CuDeviceArray{T,N,A}(ptr, map(Int, dims), Int(maxsize))

const CuDeviceVector = CuDeviceArray{T,1,A} where {T,A}
const CuDeviceMatrix = CuDeviceArray{T,2,A} where {T,A}


## array interface

Base.elsize(::Type{<:CuDeviceArray{T}}) where {T} = aligned_sizeof(T)

Base.size(g::CuDeviceArray) = g.dims
Base.sizeof(x::CuDeviceArray) = Base.elsize(x) * length(x)

# we store the array length too; computing prod(size) is expensive
Base.size(g::CuDeviceArray{<:Any,1}) = (g.len,)
Base.length(g::CuDeviceArray) = g.len

Base.pointer(x::CuDeviceArray{T,<:Any,A}) where {T,A} = Base.unsafe_convert(LLVMPtr{T,A}, x)
@inline function Base.pointer(x::CuDeviceArray{T,<:Any,A}, i::Integer) where {T,A}
    Base.unsafe_convert(LLVMPtr{T,A}, x) + Base._memory_offset(x, i)
end

typetagdata(a::CuDeviceArray{<:Any,<:Any,A}, i=1) where {A} =
  reinterpret(LLVMPtr{UInt8,A}, a.ptr + a.maxsize) + i - one(i)


## conversions

Base.unsafe_convert(::Type{LLVMPtr{T,A}}, x::CuDeviceArray{T,<:Any,A}) where {T,A} =
  x.ptr


## indexing intrinsics

# the alignment that accesses to elements of type `T` in address space `A` assume. pointers
# that do not come from an allocation (`unsafe_wrap`, `reinterpret` of a view) are checked
# when converting to a device array, see `check_alignment`.
#
# Julia aligns composite types like `ComplexF32` or `NTuple{4,Float32}` to their fields,
# which keeps LLVM from using vector loads and stores for them. allocations are 256-byte
# aligned and views offset them by whole elements, so global arrays can assume the largest
# power of two that divides the element size, like CUDA C's `float2` and `float4`. it is
# capped at 16 bytes, the widest vector access on most devices, which also keeps arrays that
# wrap host memory valid. shared memory keeps the element type's alignment:
# dynamic shared arrays take arbitrary byte offsets, and ptxas already vectorizes static
# shared memory accesses.
@generated function alignment(::Type{T}, ::Val{A}) where {T,A}
    if Base.isbitsunion(T)
        _, sz, al = Base.uniontype_layout(T)
        al
    elseif A == AS.Global && Base.aligned_sizeof(T) > 0
        max(Base.datatype_alignment(T), gcd(16, Base.aligned_sizeof(T)))
    else
        Base.datatype_alignment(T)
    end
end
alignment(::CuDeviceArray{T,<:Any,A}) where {T,A} = alignment(T, Val(A))

# check that `i` indexes into `1:n`. the explicit check avoids the OneTo construction of
# `checkbounds`, which calls `max` and breaks elimination of redundant bounds checks in the
# generated code. the two bounds are checked with separate signed comparisons: folding them
# into a single unsigned one (`(i-1) % UInt < n % UInt`) keeps LLVM from recognizing the
# check as redundant after the kernel's own `i <= length(A)`.
@inline in_bounds(i::Integer, n::Int) = (one(i) <= i) & (i <= n)

# unchecked element accessors; the bounds are checked by the callers (see `getindex`)
@device_function @inline function arrayref(A::CuDeviceArray{T}, index::Integer) where {T}
    if Base.isbitsunion(T)
        arrayref_union(A, index)
    else
        arrayref_bits(A, index)
    end
end

@inline function arrayref_bits(A::CuDeviceArray{T}, index::Integer) where {T}
    align = alignment(A)
    unsafe_load(pointer(A), index, Val(align))
end

# `load` is the function used to read the selector and the value (`unsafe_load` or
# `unsafe_cached_load`)
@inline @generated function arrayref_union(A::CuDeviceArray{T,<:Any,AS}, index::Integer,
                                           load=unsafe_load) where {T,AS}
    typs = Base.uniontypes(T)

    # generate code that conditionally loads a value based on the selector value.
    # lacking noreturn, we return T to avoid inference thinking this can return Nothing.
    ex = :(Base.llvmcall("unreachable", $T, Tuple{}))
    for (sel, typ) in Iterators.reverse(enumerate(typs))
        ex = quote
            if selector == $(sel-1)
                ptr = reinterpret(LLVMPtr{$typ,AS}, data_ptr)
                load(ptr, 1, Val(align))
            else
                $ex
            end
        end
    end

    quote
        selector_ptr = typetagdata(A, index)
        selector = load(selector_ptr)

        align = alignment(A)
        data_ptr = pointer(A, index)

        return $ex
    end
end

@device_function @inline function arrayset(A::CuDeviceArray{T}, x::T, index::Integer) where {T}
    if Base.isbitsunion(T)
        arrayset_union(A, x, index)
    else
        arrayset_bits(A, x, index)
    end
    return A
end

@inline function arrayset_bits(A::CuDeviceArray{T}, x::T, index::Integer) where {T}
    align = alignment(A)
    unsafe_store!(pointer(A), x, index, Val(align))
end

@inline @generated function arrayset_union(A::CuDeviceArray{T,<:Any,AS}, x::T, index::Integer) where {T,AS}
    typs = Base.uniontypes(T)
    sel = findfirst(isequal(x), typs)

    quote
        selector_ptr = typetagdata(A, index)
        unsafe_store!(selector_ptr, $(UInt8(sel-1)))

        align = alignment(A)
        data_ptr = pointer(A, index)

        unsafe_store!(reinterpret(LLVMPtr{$x,AS}, data_ptr), x, 1, Val(align))
        return
    end
end

@device_function @inline function const_arrayref(A::CuDeviceArray{T}, index::Integer) where {T}
    @boundscheck in_bounds(index, length(A)) || Base.throw_boundserror(A, index)

    if Base.isbitsunion(T)
        arrayref_union(A, index, unsafe_cached_load)
    else
        align = alignment(A)
        unsafe_cached_load(pointer(A), index, Val(align))
    end
end


## indexing

Base.IndexStyle(::Type{<:CuDeviceArray}) = Base.IndexLinear()

Base.@propagate_inbounds function Base.getindex(A::CuDeviceArray, i1::Integer)
    @boundscheck in_bounds(i1, length(A)) || Base.throw_boundserror(A, i1)
    arrayref(A, i1)
end
Base.@propagate_inbounds function Base.setindex!(A::CuDeviceArray{T}, x, i1::Integer) where {T}
    @boundscheck in_bounds(i1, length(A)) || Base.throw_boundserror(A, i1)
    arrayset(A, convert(T,x)::T, i1)
end

# preserve the specific integer type when indexing device arrays,
# to avoid extending 32-bit hardware indices to 64-bit.
Base.to_index(::CuDeviceArray, i::Integer) = i

# Base doesn't like Integer indices, so we need our own ND get and setindex! routines.
# See also: https://github.com/JuliaLang/julia/pull/42289
#
# Like Base, every index is checked against its dimension. Checking only the linear index
# would accept out-of-bounds indices that happen to linearize into the array. The linear
# index is then accessed without a check of its own, rather than relying on `@inbounds`,
# which `--check-bounds=yes` ignores (and LLVM cannot prove the linear index in bounds).
Base.@propagate_inbounds function Base.getindex(A::CuDeviceArray,
                                                I::Union{Integer, CartesianIndex}...)
    J = to_indices(A, I)
    @boundscheck checkbounds_nd(A, J)
    arrayref(A, Base._to_linear_index(A, J...))
end
Base.@propagate_inbounds function Base.setindex!(A::CuDeviceArray{T}, x,
                                                 I::Union{Integer, CartesianIndex}...) where {T}
    J = to_indices(A, I)
    @boundscheck checkbounds_nd(A, J)
    arrayset(A, convert(T,x)::T, Base._to_linear_index(A, J...))
end

@inline function checkbounds_nd(A::CuDeviceArray{<:Any,N}, I::Tuple) where {N}
    if length(I) == N
        inbounds = reduce(&, map(in_bounds, I, size(A)); init=true)
        inbounds || Base.throw_boundserror(A, I)
    else
        # fewer or more indices than dimensions
        checkbounds(A, I...)
    end
    return
end


## const indexing

@public Const

"""
    Const(A::CuDeviceArray)

Mark a CuDeviceArray as constant/read-only. The invariant guaranteed is that you will not
modify an CuDeviceArray for the duration of the current kernel.

This API can only be used on devices with compute capability 3.5 or higher.

!!! warning
    Experimental API. Subject to change without deprecation.
"""
struct Const{T,N,AS} <: DenseArray{T,N}
    a::CuDeviceArray{T,N,AS}
end
Base.Experimental.Const(A::CuDeviceArray) = Const(A)

Base.IndexStyle(::Type{<:Const}) = IndexLinear()
Base.size(C::Const) = size(C.a)
Base.@propagate_inbounds Base.getindex(A::Const, i1::Integer) = const_arrayref(A.a, i1)

# deprecated
Base.@propagate_inbounds ldg(A::CuDeviceArray, i1::Integer) = const_arrayref(A, i1)


## other

Base.show(io::IO, a::CuDeviceVector) =
    @printf(io, "%g-element device array at %p", length(a), Int(pointer(a)))
Base.show(io::IO, a::CuDeviceArray) =
    @printf(io, "%s device array at %p", join(a.dims, '×'), Int(pointer(a)))

Base.show(io::IO, mime::MIME"text/plain", a::CuDeviceArray) = show(io, a)

@inline function Base.iterate(A::CuDeviceArray, i=1)
    if (i % UInt) - 1 < length(A)
        (@inbounds A[i], i + 1)
    else
        nothing
    end
end

function Base.reinterpret(::Type{T}, a::CuDeviceArray{S,N,A}) where {T,S,N,A}
  err = GPUArrays._reinterpret_exception(T, a)
  err === nothing || throw(err)

  # `T` may require a stronger alignment than `a` was checked for. this is not a bounds
  # check: the alignment that element accesses assume depends on it.
  if alignment(T, Val(A)) > alignment(S, Val(A)) && !isempty(a) &&
     UInt(a.ptr) % alignment(T, Val(A)) != 0
    throw(ArgumentError("cannot reinterpret an array whose pointer is not aligned for the new element type"))
  end

  if aligned_sizeof(T) == aligned_sizeof(S) # fast case
    return CuDeviceArray{T,N,A}(reinterpret(LLVMPtr{T,A}, a.ptr), size(a), a.maxsize)
  end

  isize = size(a)
  size1 = div(isize[1]*aligned_sizeof(S), aligned_sizeof(T))
  osize = tuple(size1, Base.tail(isize)...)
  return CuDeviceArray{T,N,A}(reinterpret(LLVMPtr{T,A}, a.ptr), osize, a.maxsize)
end


## reshape

function Base.reshape(a::CuDeviceArray{T,M,A}, dims::NTuple{N,Int}) where {T,N,M,A}
  if prod(dims) != length(a)
      throw(DimensionMismatch("new dimensions (argument `dims`) must be consistent with array size (`size(a)`)"))
  end
  if N == M && dims == size(a)
      return a
  end
  _derived_array(a, T, dims)
end

# create a derived device array (reinterpreted or reshaped) that's still a CuDeviceArray
@inline function _derived_array(a::CuDeviceArray{<:Any,<:Any,A}, ::Type{T},
                                osize::Dims{N}) where {T, N, A}
  return CuDeviceArray{T,N,A}(a.ptr, osize, a.maxsize)
end
