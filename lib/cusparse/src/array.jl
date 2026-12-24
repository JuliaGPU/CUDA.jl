export CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixBSR, CuSparseMatrixCOO,
       CuSparseMatrix, AbstractCuSparseMatrix,
       CuSparseArrayCSR,
       CuSparseVector,
       CuSparseVecOrMat

using LinearAlgebra: BlasFloat
using SparseArrays
using SparseArrays: nonzeroinds, nonzeros, rowvals, getcolptr, dimlub
using GPUArrays: GPUSparseVector, GPUSparseMatrixCSR, GPUSparseMatrixCSC, GPUSparseMatrixCOO
import CUDACore: CuArray


## GPUArrays formats

"""
    CuSparseVector{Tv,Ti}

A sparse vector with values of type `Tv` and indices of type `Ti`, in CUDA memory.

Construct it from a `SparseVector` as `CuSparseVector(x)`, or from `CuVector`s as
`CuSparseVector(nzInd, nzVal, len)`, where the indices have to be sorted and unique. The indices
default to `Cint`. Use `CuSparseVector{Tv,Ti}` to specify another index type.
"""
const CuSparseVector{Tv,Ti} = GPUSparseVector{Tv,Ti,<:CuVector{Ti},<:CuVector{Tv}}

"""
    CuSparseMatrixCSR{Tv,Ti}

A sparse matrix in compressed sparse row format, in CUDA memory. Most cuSPARSE routines work
best with this format.

Construct it from a `SparseMatrixCSC`, a dense `CuMatrix`, another sparse matrix, or from its
buffers as `CuSparseMatrixCSR(rowPtr, colVal, nzVal, dims)`, where the column indices have to be
sorted and unique within each row. The indices default to `Cint`. Use
`CuSparseMatrixCSR{Tv,Ti}` to specify another index type.

Both `rowPtr` and `colVal` have elements of type `Ti`. For matrices with more entries than `Ti`
can count, use `GPUArrays.GPUSparseMatrixCSR` with wider row pointers. Those matrices use the
portable kernels of GPUArrays instead of cuSPARSE.
"""
const CuSparseMatrixCSR{Tv,Ti} =
    GPUSparseMatrixCSR{Tv,Ti,<:CuVector{Ti},<:CuVector{Ti},<:CuVector{Tv}}

"""
    CuSparseMatrixCSC{Tv,Ti}

A sparse matrix in compressed sparse column format, in CUDA memory. It has the same layout as
`SparseMatrixCSC`, which `cu` converts to this type.

Construct it from the same inputs as a [`CuSparseMatrixCSR`](@ref), or from its buffers as
`CuSparseMatrixCSC(colPtr, rowVal, nzVal, dims)`, where the row indices have to be sorted and
unique within each column.
"""
const CuSparseMatrixCSC{Tv,Ti} =
    GPUSparseMatrixCSC{Tv,Ti,<:CuVector{Ti},<:CuVector{Ti},<:CuVector{Tv}}

"""
    CuSparseMatrixCOO{Tv,Ti}

A sparse matrix in coordinate format, in CUDA memory.

Construct it with `sparse(I, J, V, m, n; fmt=:coo)` from `CuVector`s, which sorts the entries and
combines duplicates. If the entries are unique, and sorted by row and then by column, you can use
`CuSparseMatrixCOO(rowInd, colInd, nzVal, dims)`.
"""
const CuSparseMatrixCOO{Tv,Ti} = GPUSparseMatrixCOO{Tv,Ti,<:CuVector{Ti},<:CuVector{Tv}}

const CuCanonicalMatrix{Tv,Ti} =
    Union{CuSparseMatrixCSR{Tv,Ti},CuSparseMatrixCSC{Tv,Ti},CuSparseMatrixCOO{Tv,Ti}}

# Includes matrices whose pointers and indices have different types, which cuSPARSE's wrappers
# don't support.
const CuStoredMatrix{Tv,Ti} =
    Union{GPUSparseMatrixCSR{Tv,Ti,<:CuVector,<:CuVector{Ti},<:CuVector{Tv}},
          GPUSparseMatrixCSC{Tv,Ti,<:CuVector,<:CuVector{Ti},<:CuVector{Tv}},
          CuSparseMatrixCOO{Tv,Ti}}
const CuStoredSparse{Tv,Ti} = Union{CuSparseVector{Tv,Ti},CuStoredMatrix{Tv,Ti}}
const CuStoredWrapped{Tv} =
    Union{Transpose{Tv,<:CuStoredMatrix},Adjoint{Tv,<:CuStoredMatrix},
          Symmetric{Tv,<:CuStoredMatrix},Hermitian{Tv,<:CuStoredMatrix}}

const CuStoredTriangular{Tv} = LinearAlgebra.UpperOrLowerTriangular{Tv,
    <:Union{CuStoredMatrix, Transpose{<:Any,<:CuStoredMatrix}, Adjoint{<:Any,<:CuStoredMatrix}}}


## cuSPARSE-specific formats

abstract type AbstractCuVendorSparseMatrix{Tv,Ti} <: GPUArrays.AbstractGPUSparseMatrix{Tv,Ti} end

"""
    CuSparseMatrixBSR{Tv, Ti}

Container to hold sparse matrices in block compressed sparse row (BSR) format on
the GPU. BSR format is also used in Intel MKL, and is suited to matrices that are
"block" sparse - rare blocks of non-sparse regions.

Construct it from another sparse format or a dense `CuMatrix` and a block size, as
`CuSparseMatrixBSR(A, blockDim)`. The blocks are stored row-major, unless converted from a
CSR matrix with `CuSparseMatrixBSR{Tv}(A, blockDim; dir='C')`.
"""
mutable struct CuSparseMatrixBSR{Tv, Ti} <: AbstractCuVendorSparseMatrix{Tv, Ti}
    rowPtr::CuVector{Ti}
    colVal::CuVector{Ti}
    nzVal::CuVector{Tv}
    dims::NTuple{2,Int}
    blockDim::Ti
    dir::SparseChar
    nnzb::Ti

    function CuSparseMatrixBSR{Tv, Ti}(rowPtr::CuVector{<:Integer}, colVal::CuVector{<:Integer},
                                   nzVal::CuVector, dims::NTuple{2,<:Integer},
                                   blockDim::Integer, dir::SparseChar, nnz::Integer) where {Tv, Ti<:Integer}
        new{Tv, Ti}(rowPtr, colVal, nzVal, dims, blockDim, dir, nnz)
    end
end

CuSparseMatrixBSR(A::CuSparseMatrixBSR) = A

function CUDACore.unsafe_free!(xs::CuSparseMatrixBSR)
    unsafe_free!(xs.rowPtr)
    unsafe_free!(xs.colVal)
    unsafe_free!(nonzeros(xs))
    return
end

"""
    CuSparseArrayCSR{Tv, Ti, N}

A batch of CSR matrices of the same size and number of nonzeros on the GPU, with the
matrices along the third and later dimensions. Their row pointers, column indices and
values are the columns of `N-1`-dimensional arrays. Construct it by concatenating CSR
matrices with `cat(As...; dims=3)`. Used by [`bmm!`](@ref).
"""
mutable struct CuSparseArrayCSR{Tv, Ti, N} <: GPUArrays.AbstractGPUSparseArray{Tv, Ti, N}
    rowPtr::CuArray{Ti}
    colVal::CuArray{Ti}
    nzVal::CuArray{Tv}
    dims::NTuple{N,Int}
    nnz::Ti

    function CuSparseArrayCSR{Tv, Ti, N}(rowPtr::CuArray{<:Integer, M}, colVal::CuArray{<:Integer, M}, nzVal::CuArray{Tv, M}, dims::NTuple{N,<:Integer}) where {Tv, Ti<:Integer, M, N}
        @assert M == N - 1 "CuSparseArrayCSR requires ndims(rowPtr) == ndims(colVal) == ndims(nzVal) == length(dims) - 1"
        new{Tv, Ti, N}(rowPtr, colVal, nzVal, dims, length(nzVal))
    end
end

CuSparseArrayCSR(A::CuSparseArrayCSR) = A

function CUDACore.unsafe_free!(xs::CuSparseArrayCSR)
    unsafe_free!(xs.rowPtr)
    unsafe_free!(xs.colVal)
    unsafe_free!(nonzeros(xs))
    return
end

# broadcast over batch-dim if batchsize==1
ptrstride(A::CuSparseArrayCSR) = size(A.rowPtr, 2) > 1 ? stride(A.rowPtr, 2) : 0
valstride(A::CuSparseArrayCSR) = size(A.nzVal, 2) > 1 ? stride(A.nzVal, 2) : 0

"""
    CuSparseMatrix{Tv, Ti}

Utility union type of [`CuSparseMatrixCSC`](@ref), [`CuSparseMatrixCSR`](@ref),
[`CuSparseMatrixBSR`](@ref), [`CuSparseMatrixCOO`](@ref).
"""
const CuSparseMatrix{Tv,Ti} = Union{CuSparseMatrixCSR{Tv,Ti},CuSparseMatrixCSC{Tv,Ti},
                                   CuSparseMatrixCOO{Tv,Ti},CuSparseMatrixBSR{Tv,Ti}}

"""
    AbstractCuSparseMatrix{Tv, Ti}

Union type of all sparse matrix formats, for dispatch. As of CUDA.jl 6.7 it can no longer be
subtyped.
"""
const AbstractCuSparseMatrix{Tv,Ti} =
    Union{CuCanonicalMatrix{Tv,Ti},AbstractCuVendorSparseMatrix{Tv,Ti}}

"""
    CuSparseVecOrMat

Union type of [`CuSparseVector`](@ref) and [`CuSparseMatrix`](@ref).
"""
const CuSparseVecOrMat = Union{CuSparseVector,CuSparseMatrix}


## constructors

# Prefer 32-bit indices, which all cuSPARSE routines support.
GPUArrays.sparse_indtype(::Type{<:CuVector}, ::Type{Ti}, n) where {Ti} =
    n <= typemax(Cint) ? Cint : Ti

# From buffers, which are used without a copy if they have the right type. The index type is
# `Cint`, unless given.
for (alias, generic) in ((:CuSparseMatrixCSR, :GPUSparseMatrixCSR),
                         (:CuSparseMatrixCSC, :GPUSparseMatrixCSC),
                         (:CuSparseMatrixCOO, :GPUSparseMatrixCOO))
    @eval begin
        $alias(p::CuVector{<:Integer}, i::CuVector{<:Integer}, v::CuVector,
               dims::NTuple{2,Integer}) =
            $alias{eltype(v),Cint}(p, i, v, dims)
        $alias{Tv}(p::CuVector{<:Integer}, i::CuVector{<:Integer}, v::CuVector,
                   dims::NTuple{2,Integer}) where {Tv} =
            $alias{Tv,Cint}(p, i, v, dims)
        function $alias{Tv,Ti}(p::CuVector{<:Integer}, i::CuVector{<:Integer}, v::CuVector,
                               dims::NTuple{2,Integer}) where {Tv,Ti}
            # Check that the indices fit before the GPU conversion obscures the error.
            GPUArrays.check_sparse_dims(Ti, Dims{2}(dims))
            GPUArrays.check_sparse_nnz(Ti, length(v))
            $generic(convert(CuVector{Ti}, p), convert(CuVector{Ti}, i),
                     convert(CuVector{Tv}, v), dims)
        end
    end
end
CuSparseVector(i::CuVector{<:Integer}, v::CuVector, n::Integer) =
    CuSparseVector{eltype(v),Cint}(i, v, n)
CuSparseVector{Tv}(i::CuVector{<:Integer}, v::CuVector, n::Integer) where {Tv} =
    CuSparseVector{Tv,Cint}(i, v, n)
function CuSparseVector{Tv,Ti}(i::CuVector{<:Integer}, v::CuVector, n::Integer) where {Tv,Ti}
    GPUArrays.check_sparse_dims(Ti, (Int(n),))
    GPUSparseVector(convert(CuVector{Ti}, i), convert(CuVector{Tv}, v), n)
end

CuSparseMatrixCOO(I::CuVector{<:Integer}, J::CuVector{<:Integer}, V::CuVector) =
    CuSparseMatrixCOO(I, J, V, (dimlub(I), dimlub(J)))
CuSparseMatrixCOO{Tv}(I::CuVector{<:Integer}, J::CuVector{<:Integer}, V::CuVector) where {Tv} =
    CuSparseMatrixCOO{Tv}(I, J, V, (dimlub(I), dimlub(J)))
CuSparseMatrixCOO{Tv,Ti}(I::CuVector{<:Integer}, J::CuVector{<:Integer}, V::CuVector) where {Tv,Ti} =
    CuSparseMatrixCOO{Tv,Ti}(I, J, V, (dimlub(I), dimlub(J)))
function coo_prefix(I, J, V, n::Integer)
    0 <= n <= min(length(I), length(J), length(V)) ||
        throw(ArgumentError("$n stored entries exceed the length of the buffers"))
    n == length(I) == length(J) == length(V) && return I, J, V
    return I[1:n], J[1:n], V[1:n]
end
CuSparseMatrixCOO(I::CuVector{<:Integer}, J::CuVector{<:Integer}, V::CuVector,
                  dims::NTuple{2,Integer}, n::Integer) =
    CuSparseMatrixCOO(coo_prefix(I, J, V, n)..., dims)
CuSparseMatrixCOO{Tv}(I::CuVector{<:Integer}, J::CuVector{<:Integer}, V::CuVector,
                      dims::NTuple{2,Integer}, n::Integer) where {Tv} =
    CuSparseMatrixCOO{Tv}(coo_prefix(I, J, V, n)..., dims)
CuSparseMatrixCOO{Tv,Ti}(I::CuVector{<:Integer}, J::CuVector{<:Integer}, V::CuVector,
                         dims::NTuple{2,Integer}, n::Integer) where {Tv,Ti} =
    CuSparseMatrixCOO{Tv,Ti}(coo_prefix(I, J, V, n)..., dims)

# Sparse GPU arrays keep their index and pointer types. Other inputs default to `Cint` when the
# indices fit. Specifying `{Tv,Ti}` sets both types to `Ti`.
cuda_indtype(A::GPUArrays.AbstractGPUSparseArray) = SparseArrays.indtype(A)
cuda_indtype(A::Union{Transpose,Adjoint,HermOrSym,LinearAlgebra.AbstractTriangular}) =
    cuda_indtype(parent(A))
function cuda_indtype(A::AbstractArray)
    n = A isa AbstractSparseArray ? nnz(A) : A isa Diagonal ? size(A, 1) : length(A)
    max(size(A)..., n + 1) <= typemax(Cint) && return Cint
    return A isa AbstractSparseArray ? SparseArrays.indtype(A) : Int
end
cuda_format(::Type{S}, ::Type{Tv}, A) where {S,Tv} = S{Tv,cuda_indtype(A)}
cuda_format(::Type{S}, ::Type{Tv}, ::Union{GPUArrays.GPUSparseArray,GPUArrays.GPUSparseTransposed}) where {S,Tv} =
    S{Tv}
# Materialize wrapped host arrays before uploading them, without making sparse ones dense.
function materialize_host(A::AbstractArray)
    A isa Union{Array,Diagonal,SparseMatrixCSC,SparseVector} && return A
    Adapt.unwrap_type(typeof(A)) <: Union{AbstractGPUArray,GPUArrays.AbstractGPUSparseArray} && return A
    A isa Union{Bidiagonal,Tridiagonal,SymTridiagonal} && return dropzeros!(sparse(A))
    return issparse(A) ? sparse(A) : Array(A)
end
# `index` is the base of the indices in a sparse input and in the result. GPUArrays only supports
# one-based indices.
function cuda_convert(::Type{S}, A::AbstractArray; index::SparseChar='O', sorted::Bool=true,
                      action=nothing, algo=nothing) where {S}
    action === algo === nothing ||
        Base.depwarn("The `action` and `algo` keywords of sparse matrix constructors are deprecated and ignored.", :cuda_convert)
    index == 'O' && return S(adapt(CuArray, materialize_host(A)))
    index == 'Z' && A isa Union{CuStoredSparse,CuMatrix} ||
        throw(ArgumentError("index must be 'O', or 'Z' for dense and sparse GPU arrays"))
    B = A isa CuStoredSparse ? one_based(A, index) : A
    return shift_indices(S(B), -1)
end
for (alias, generic) in ((:CuSparseVector, :GPUSparseVector),
                         (:CuSparseMatrixCSR, :GPUSparseMatrixCSR),
                         (:CuSparseMatrixCSC, :GPUSparseMatrixCSC),
                         (:CuSparseMatrixCOO, :GPUSparseMatrixCOO))
    @eval begin
        # GPUArrays' constructors would copy the buffers.
        $alias(A::$alias; kwargs...) = A
        $alias{Tv}(A::$alias{Tv}; kwargs...) where {Tv} = A
        $alias{Tv,Ti}(A::$alias{Tv,Ti}; kwargs...) where {Tv,Ti} = A
        $alias(A::AbstractArray; kwargs...) = $alias{eltype(A)}(A; kwargs...)
        function $alias{Tv}(A::AbstractArray; kwargs...) where {Tv}
            B = materialize_host(A)
            return cuda_convert(cuda_format($generic, Tv, B), B; kwargs...)
        end
        $alias{Tv,Ti}(A::AbstractArray; kwargs...) where {Tv,Ti} =
            cuda_convert($generic{Tv,Ti}, A; kwargs...)
    end
end

# Convert between zero-based cuSPARSE buffers and one-based GPUArrays storage.
function shift_indices(A::CuStoredSparse, d::Integer)
    buffers = GPUArrays.sparse_buffers(A)
    shifted = map(b -> b .+ eltype(b)(d), Base.front(buffers))
    typeof(A).name.wrapper(shifted..., last(buffers), A isa CuSparseVector ? length(A) : size(A))
end
function one_based(A::CuStoredSparse, index::SparseChar)
    index == 'O' && return A
    index == 'Z' && return shift_indices(A, 1)
    throw(ArgumentError("index must be 'O' or 'Z', not '$index'"))
end

CuSparseArrayCSR(p::CuArray, i::CuArray, v::CuArray{T}, dims::NTuple{N,Integer}) where {T,N} =
    CuSparseArrayCSR{T,Cint,N}(p, i, v, dims)
CuSparseArrayCSR{T}(p::CuArray, i::CuArray, v::CuArray, dims::NTuple{N,Integer}) where {T,N} =
    CuSparseArrayCSR{T,Cint,N}(p, i, v, dims)

CuSparseMatrixBSR{T}(p::CuVector, i::CuVector, v::CuVector, dims, b, dir, n) where {T} =
    CuSparseMatrixBSR{T,Cint}(p, i, v, dims, b, dir, n)
CuSparseMatrixBSR(p::CuVector, i::CuVector, v::CuVector{T}, b, dir, n, dims) where {T} =
    CuSparseMatrixBSR{T,Cint}(p, i, v, dims, b, dir, n)
CuSparseMatrixBSR{T,Ti}(A::CuSparseMatrixBSR{T,Ti}) where {T,Ti} = A
function CuSparseMatrixBSR{T,Ti}(A::CuSparseMatrixBSR) where {T,Ti}
    copied(::Type{S}, x) where {S} = eltype(x) === S ? copy(x) : convert(CuVector{S}, x)
    CuSparseMatrixBSR{T,Ti}(copied(Ti, A.rowPtr), copied(Ti, A.colVal), copied(T, A.nzVal),
                            size(A), A.blockDim, A.dir, A.nnzb)
end
CuSparseMatrixBSR{T}(A::CuSparseMatrixBSR{<:Any,Ti}) where {T,Ti} = CuSparseMatrixBSR{T,Ti}(A)
CuSparseMatrixBSR{T}(A::CuSparseMatrixBSR{T}) where {T} = A
CuSparseMatrixBSR{T,Ti}(A::SparseMatrixCSC, b) where {T,Ti} =
    CuSparseMatrixBSR{T,Ti}(CuSparseMatrixBSR(CuSparseMatrixCSR{T,Cint}(A), b))
CuSparseMatrixBSR{T}(A::SparseMatrixCSC, b) where {T} = CuSparseMatrixBSR{T,Cint}(A, b)
CuSparseMatrixBSR(A::SparseMatrixCSC{T}, b) where {T} = CuSparseMatrixBSR{T,Cint}(A, b)
CuSparseMatrixBSR{T}(A::AbstractSparseMatrix, b) where {T} =
    CuSparseMatrixBSR(CuSparseMatrixCSR{T,Cint}(A), b)
CuSparseMatrixBSR(A::AbstractSparseMatrix{T}, b) where {T} = CuSparseMatrixBSR{T}(A, b)


## `cu` and `adapt`

# GPUArrays would keep the index type of host arrays, but CUDA.jl defaults to `Cint`. The values
# are converted like those of a dense array: `cu` changes Float64 to Float32, and
# `adapt(CuArray{T}, A)` converts to `T`.
cu_indtype(A::AbstractSparseArray) =
    max(size(A)..., nnz(A) + 1) <= typemax(Cint) ? Cint : SparseArrays.indtype(A)
cu_indices(proto::CuVector, ::Type{Ti}, inds::Vector) where {Ti} =
    copyto!(similar(proto, Ti, length(inds)), convert(Vector{Ti}, inds))

# The values need vector storage, even when adapting to `CuMatrix`.
cu_values(to::CUDACore.CuArrayKernelAdaptor, A) = adapt(to, nonzeros(A))
cu_values(to::Type{<:CuArray}, A) =
    CuArray{CUDACore.adapt_eltype(to, A), 1, CUDACore.adapt_memory(to, A)}(nonzeros(A))

const CuAdaptor = Union{CUDACore.CuArrayKernelAdaptor, Type{<:CuArray}}
function Adapt.adapt_structure(to::CuAdaptor, A::SparseMatrixCSC)
    Ti = cu_indtype(A)
    nzVal = cu_values(to, A)
    GPUSparseMatrixCSC(cu_indices(nzVal, Ti, getcolptr(A)), cu_indices(nzVal, Ti, rowvals(A)),
                       nzVal, size(A))
end
function Adapt.adapt_structure(to::CuAdaptor, x::SparseVector)
    Ti = cu_indtype(x)
    nzVal = cu_values(to, x)
    GPUSparseVector(cu_indices(nzVal, Ti, nonzeroinds(x)), nzVal, length(x))
end

# Avoid scalar indexing in the generic CuArray constructors.
densifiable(A) = A
densifiable(A::CuStoredTriangular) = sparse(A)
for (N, S) in ((1, :CuSparseVector), (2, :CuStoredMatrix), (2, :CuStoredWrapped),
               (2, :CuStoredTriangular))
    @eval begin
        CuArray{T,$N,M}(A::$S) where {T,M} =
            copyto!(CuArray{T,$N,M}(undef, size(A)), densifiable(A))
        CuArray{T,$N,M}(A::$S{T}) where {T,M} =
            copyto!(CuArray{T,$N,M}(undef, size(A)), densifiable(A))
        CuArray{T,$N}(A::$S) where {T} = copyto!(CuArray{T,$N}(undef, size(A)), densifiable(A))
        CuArray{T,$N}(A::$S{T}; index::SparseChar='O') where {T} =
            copyto!(CuArray{T,$N}(undef, size(A)), index == 'O' ? densifiable(A) : one_based(A, index))
        CuArray{T}(A::$S) where {T} = CuArray{T,$N}(A)
        CuArray(A::$S) = CuArray{eltype(A),$N}(A)
    end
end

# Properties deprecated in CUDA.jl 6.7
@inline function Base.getproperty(x::CuSparseVector, s::Symbol)
    if s === :iPtr
        Base.depwarn("`x.iPtr` is deprecated, use `SparseArrays.nonzeroinds(x)` instead.", :iPtr)
        return getfield(x, :nzInd)
    elseif s === :nnz
        Base.depwarn("`x.nnz` is deprecated, use `nnz(x)` instead.", :nnz)
        return convert(SparseArrays.indtype(x), nnz(x))
    end
    return getfield(x, s)
end
Base.setproperty!(x::CuSparseVector, s::Symbol, v) =
    @invoke setproperty!(x::GPUArrays.GPUSparseArray, (s === :iPtr ? :nzInd : s)::Symbol, v)
@inline function Base.getproperty(A::CuCanonicalMatrix, s::Symbol)
    if s === :nnz
        Base.depwarn("`A.nnz` is deprecated, use `nnz(A)` instead.", :nnz)
        return convert(SparseArrays.indtype(A), nnz(A))
    end
    return getfield(A, s)
end

## BSR and batched CSR array interface

Base.size(A::Union{CuSparseMatrixBSR,CuSparseArrayCSR}) = A.dims
function Base.size(A::Union{CuSparseMatrixBSR,CuSparseArrayCSR}, d::Integer)
    d >= 1 || throw(ArgumentError("dimension must be ≥ 1, got $d"))
    return d <= ndims(A) ? A.dims[d] : 1
end
Base.length(A::Union{CuSparseMatrixBSR,CuSparseArrayCSR}) = prod(A.dims)
# The number of values may not fit in the index type.
SparseArrays.nnz(A::CuSparseMatrixBSR) = Int(A.nnzb) * A.blockDim * A.blockDim
SparseArrays.nnz(A::CuSparseArrayCSR) = A.nnz
SparseArrays.nonzeros(A::Union{CuSparseMatrixBSR,CuSparseArrayCSR}) = A.nzVal

Base.similar(A::CuSparseMatrixBSR{Tv,Ti}) where {Tv,Ti} =
    CuSparseMatrixBSR{Tv,Ti}(copy(A.rowPtr), copy(A.colVal), similar(nonzeros(A)), size(A),
                             A.blockDim, A.dir, A.nnzb)
Base.similar(A::CuSparseMatrixBSR{<:Any,Ti}, ::Type{T}) where {T,Ti} =
    CuSparseMatrixBSR{T,Ti}(copy(A.rowPtr), copy(A.colVal), similar(nonzeros(A), T), size(A),
                            A.blockDim, A.dir, A.nnzb)
Base.similar(A::CuSparseMatrixBSR, ::Type{T}, ::Type{Ti}) where {T,Ti} =
    CuSparseMatrixBSR{T,Ti}(convert(CuVector{Ti}, copy(A.rowPtr)), convert(CuVector{Ti}, copy(A.colVal)),
                            similar(nonzeros(A), T), size(A), A.blockDim, A.dir, A.nnzb)
Base.similar(A::CuSparseMatrixBSR, ::Type{T}, ::Type{Ti}, m::Int, n::Int) where {T,Ti} =
    CuSparseMatrixBSR{T,Ti}(fill!(CuVector{Ti}(undef, cld(m, A.blockDim) + 1), one(Ti)),
                            CuVector{Ti}(undef, 0), CuVector{T}(undef, 0), (m, n), A.blockDim,
                            A.dir, 0)
Base.similar(A::CuSparseMatrixBSR{<:Any,Ti}, ::Type{T}, m::Int, n::Int) where {T,Ti} =
    similar(A, T, Ti, m, n)
Base.similar(A::CuSparseMatrixBSR, m::Int, n::Int) = similar(A, eltype(A), m, n)
Base.similar(A::CuSparseMatrixBSR, ::Type{T}, dims::Tuple{Int,Int}) where {T} = similar(A, T, dims...)
Base.similar(A::CuSparseMatrixBSR, ::Type{T}, ::Type{Ti}, dims::Tuple{Int,Int}) where {T,Ti} =
    similar(A, T, Ti, dims...)
Base.similar(A::CuSparseMatrixBSR, dims::Tuple{Int,Int}) = similar(A, dims...)
Base.similar(A::CuSparseArrayCSR) =
    typeof(A)(copy(A.rowPtr), copy(A.colVal), similar(nonzeros(A)), size(A))

Base.copy(A::CuSparseMatrixBSR) =
    CuSparseMatrixBSR{eltype(A),eltype(A.rowPtr)}(copy(A.rowPtr), copy(A.colVal),
                                                  copy(nonzeros(A)), size(A), A.blockDim,
                                                  A.dir, A.nnzb)
Base.copy(A::CuSparseArrayCSR) =
    typeof(A)(copy(A.rowPtr), copy(A.colVal), copy(nonzeros(A)), size(A))

function Base.copyto!(dst::CuSparseMatrixBSR, src::CuSparseMatrixBSR)
    size(dst) == size(src) ||
        throw(DimensionMismatch("destination has size $(size(dst)), source has size $(size(src))"))
    dst === src && return dst
    for (d, s) in ((dst.rowPtr, src.rowPtr), (dst.colVal, src.colVal), (dst.nzVal, src.nzVal))
        resize!(d, length(s))
        copyto!(d, s)
    end
    dst.blockDim = src.blockDim
    dst.dir = src.dir
    dst.nnzb = src.nnzb
    return dst
end

function Base.getindex(A::CuSparseMatrixBSR{T}, i0::Integer, i1::Integer) where T
    @boundscheck checkbounds(A, i0, i1)
    i0_block, i0_idx = fldmod1(i0, A.blockDim)
    i1_block, i1_idx = fldmod1(i1, A.blockDim)
    block_idx = A.dir == 'R' ? (i0_idx-1)*A.blockDim+i1_idx : (i1_idx-1)*A.blockDim+i0_idx
    c1 = Int(A.rowPtr[i0_block])
    c2 = Int(A.rowPtr[i0_block+1]-1)
    for k in c1:c2
        if A.colVal[k] == i1_block
            return nonzeros(A)[(k-1)*A.blockDim*A.blockDim+block_idx]
        end
    end
    return zero(T)
end
Base.getindex(A::CuSparseMatrixBSR, ::Colon) = CuSparseMatrixCSC(A)[:]
Base.getindex(A::CuSparseMatrixBSR, ::Colon, ::Colon) = copy(A)
Base.getindex(A::CuSparseMatrixBSR, I::AbstractUnitRange) = CuSparseMatrixCSC(A)[I]
Base.getindex(A::CuSparseMatrixBSR, I::Union{Integer,AbstractUnitRange,Colon},
              J::Union{AbstractUnitRange,Colon}) = CuSparseMatrixCSR(A)[I, J]
Base.getindex(A::CuSparseMatrixBSR, I::Union{AbstractUnitRange,Colon}, j::Integer) =
    CuSparseMatrixCSC(A)[I, j]

function Base.getindex(A::CuSparseArrayCSR{Tv, Ti, N}, ::Colon, ::Colon, idxs::Integer...) where {Tv, Ti, N}
    @boundscheck checkbounds(A, :, :, idxs...)
    GPUSparseMatrixCSR(A.rowPtr[:,idxs...], A.colVal[:,idxs...], nonzeros(A)[:,idxs...], size(A)[1:2])
end

function Base.getindex(A::CuSparseArrayCSR{Tv, Ti, N}, i0::Integer, i1::Integer, idxs::Integer...) where {Tv, Ti, N}
    @boundscheck checkbounds(A, i0, i1, idxs...)
    GPUSparseMatrixCSR(A.rowPtr[:,idxs...], A.colVal[:,idxs...], nonzeros(A)[:,idxs...], size(A)[1:2])[i0, i1]
end

# BSR matrices go through CSR for host transfers, densification and display
SparseArrays.SparseMatrixCSC(A::CuSparseMatrixBSR) = SparseMatrixCSC(CuSparseMatrixCSR(A))
Base.Array(A::CuSparseMatrixBSR) = Array(CuSparseMatrixCSR(A))
Base.collect(A::CuSparseMatrixBSR) = Array(A)
Base.copyto!(dst::Array, src::CuSparseMatrixBSR) = copyto!(dst, Array(src))
CuArray(A::CuSparseMatrixBSR) = CuArray(CuSparseMatrixCSR(A))
CuArray{T}(A::CuSparseMatrixBSR) where {T} = CuArray{T}(CuSparseMatrixCSR(A))
Adapt.adapt_storage(::Type{Array}, A::CuSparseMatrixBSR) = SparseMatrixCSC(A)

Base.show(io::IO, A::CuSparseMatrixBSR) = show(io, SparseMatrixCSC(A))
function Base.show(io::IO, ::MIME"text/plain", A::CuSparseMatrixBSR)
    xnnz = nnz(A)
    m, n = size(A)
    print(io, m, "×", n, " ", typeof(A), " with ", xnnz, " stored ",
              xnnz == 1 ? "entry" : "entries")
    if !(m == 0 || n == 0)
        println(io, ":")
        Base.print_array(IOContext(io, :typeinfo => eltype(A)), SparseMatrixCSC(A))
    end
end

function Base.show(io::IO, ::MIME"text/plain", A::CuSparseArrayCSR)
    xnnz = nnz(A)
    dims = join(size(A), "×")

    print(io, dims..., " ", typeof(A), " with ", xnnz, " stored ", xnnz == 1 ? "entry" : "entries")

    if all(size(A) .> 0)
        println(io, ":")
        io = IOContext(io, :typeinfo => eltype(A))
        for (k, c) in enumerate(CartesianIndices(size(A)[3:end]))
            k > 1 && println(io, "\n")
            dims = join(c.I, ", ")
            println(io, "[:, :, $dims] =")
            Base.print_array(io, SparseMatrixCSC(A[:,:,c.I...]))
        end
    end
end


## device representations of the cuSPARSE-specific formats

struct CuSparseDeviceMatrixBSR{Tv,Ti,Vi,Vv} <: SparseArrays.AbstractSparseMatrix{Tv,Ti}
    rowPtr::Vi
    colVal::Vi
    nzVal::Vv
    dims::Dims{2}
    blockDim::Ti
    dir::Char
    nnz::Ti
end
struct CuSparseDeviceArrayCSR{Tv,Ti,N,Vi,Vv} <: SparseArrays.AbstractSparseArray{Tv,Ti,N}
    rowPtr::Vi
    colVal::Vi
    nzVal::Vv
    dims::Dims{N}
    nnz::Ti
end
Base.size(A::Union{CuSparseDeviceMatrixBSR,CuSparseDeviceArrayCSR}) = A.dims
SparseArrays.nnz(A::CuSparseDeviceMatrixBSR) = length(A.nzVal)
SparseArrays.nnz(A::CuSparseDeviceArrayCSR) = A.nnz
SparseArrays.nonzeros(A::Union{CuSparseDeviceMatrixBSR,CuSparseDeviceArrayCSR}) = A.nzVal

function Adapt.adapt_structure(to::CUDACore.KernelAdaptor, A::CuSparseMatrixBSR{T,Ti}) where {T,Ti}
    p, i, v = adapt(to, A.rowPtr), adapt(to, A.colVal), adapt(to, A.nzVal)
    CuSparseDeviceMatrixBSR{T,Ti,typeof(p),typeof(v)}(p, i, v, size(A), A.blockDim, A.dir, A.nnzb)
end
function Adapt.adapt_structure(to::CUDACore.KernelAdaptor, A::CuSparseArrayCSR{T,Ti,N}) where {T,Ti,N}
    p, i, v = adapt(to, A.rowPtr), adapt(to, A.colVal), adapt(to, A.nzVal)
    CuSparseDeviceArrayCSR{T,Ti,N,typeof(p),typeof(v)}(p, i, v, size(A), A.nnz)
end
