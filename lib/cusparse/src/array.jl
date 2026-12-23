# custom extension of CuArray in CUDArt for sparse vectors/matrices
# using CSC format for interop with Julia's native sparse functionality

export CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixBSR, CuSparseMatrixCOO,
       CuSparseMatrix, AbstractCuSparseMatrix,
       CuSparseArrayCSR,
       CuSparseVector,
       CuSparseVecOrMat

using LinearAlgebra: BlasFloat
using SparseArrays
using SparseArrays: nonzeroinds, nonzeros, rowvals, getcolptr, dimlub
abstract type AbstractCuSparseVector{Tv, Ti} <: GPUArrays.AbstractGPUSparseArray{Tv, Ti, 1} end

"""
    AbstractCuSparseMatrix{Tv, Ti}

Abstract supertype of [`CuSparseMatrixBSR`](@ref) and [`CuSparseMatrixCOO`](@ref).
[`CuSparseMatrixCSC`](@ref) and [`CuSparseMatrixCSR`](@ref) are subtypes of GPUArrays'
abstract CSC and CSR types instead, so use [`CuSparseMatrix`](@ref) to dispatch on all
sparse matrix formats.
"""
abstract type AbstractCuSparseMatrix{Tv, Ti} <: GPUArrays.AbstractGPUSparseArray{Tv, Ti, 2} end

"""
    CuSparseVector{Tv, Ti}

Sparse vector on the GPU, holding the indices of its nonzeros (`Ti`, `Cint` by default) and
their values (`Tv`), like `SparseVector`. Construct it from a `SparseVector`, as
`CuSparseVector(x)`, or from its parts as `CuSparseVector(nzind::CuVector, nzval::CuVector,
len)`.
"""
mutable struct CuSparseVector{Tv, Ti} <: AbstractCuSparseVector{Tv, Ti}
    iPtr::CuVector{Ti}
    nzVal::CuVector{Tv}
    len::Int
    nnz::Ti

    function CuSparseVector{Tv, Ti}(iPtr::CuVector{<:Integer}, nzVal::CuVector,
                                    len::Integer) where {Tv, Ti <: Integer}
        new{Tv, Ti}(iPtr, nzVal, len, length(nzVal))
    end
end

function CUDACore.unsafe_free!(xs::CuSparseVector)
    unsafe_free!(nonzeroinds(xs))
    unsafe_free!(nonzeros(xs))
    return
end

"""
    CuSparseMatrixCSC{Tv, Ti}

Container to hold sparse matrices in compressed sparse column (CSC) format on the
GPU, like `SparseMatrixCSC`. Construct it from a `SparseMatrixCSC`, a dense `CuMatrix`
(with the `index` keyword), another sparse format, or from its parts as
`CuSparseMatrixCSC(colPtr, rowVal, nzVal, dims)`.

!!! note
    Most CUSPARSE operations work with CSR formatted matrices, rather
    than CSC.
"""
mutable struct CuSparseMatrixCSC{Tv, Ti} <: GPUArrays.AbstractGPUSparseMatrixCSC{Tv, Ti}
    colPtr::CuVector{Ti}
    rowVal::CuVector{Ti}
    nzVal::CuVector{Tv}
    dims::NTuple{2,Int}
    nnz::Ti

    function CuSparseMatrixCSC{Tv, Ti}(colPtr::CuVector{<:Integer}, rowVal::CuVector{<:Integer},
                                   nzVal::CuVector, dims::NTuple{2,<:Integer}) where {Tv, Ti <: Integer}
        new{Tv, Ti}(colPtr, rowVal, nzVal, dims, length(nzVal))
    end
end
CuSparseMatrixCSC{Tv, Ti}(csc::CuSparseMatrixCSC{Tv, Ti}) where {Tv, Ti} = csc

SparseArrays.rowvals(g::T) where {T<:CuSparseVector} = nonzeroinds(g)

SparseArrays.rowvals(g::CuSparseMatrixCSC) = g.rowVal
SparseArrays.getcolptr(S::CuSparseMatrixCSC) = S.colPtr

CuSparseMatrixCSC(A::CuSparseMatrixCSC) = A

function CUDACore.unsafe_free!(xs::CuSparseMatrixCSC)
    unsafe_free!(xs.colPtr)
    unsafe_free!(rowvals(xs))
    unsafe_free!(nonzeros(xs))
    return
end

"""
    CuSparseMatrixCSR{Tv, Ti}

Container to hold sparse matrices in compressed sparse row (CSR) format on the
GPU. Construct it from a `SparseMatrixCSC`, a dense `CuMatrix` (with the `index` keyword),
another sparse format, or from its parts as `CuSparseMatrixCSR(rowPtr, colVal, nzVal, dims)`.

!!! note
    Most CUSPARSE operations work with CSR formatted matrices, rather
    than CSC.

!!! compat "CUDA 11"
    Support of indices type rather than `Cint` (`Int32`) requires at least CUDA 11.
"""
mutable struct CuSparseMatrixCSR{Tv, Ti} <: GPUArrays.AbstractGPUSparseMatrixCSR{Tv, Ti}
    rowPtr::CuVector{Ti}
    colVal::CuVector{Ti}
    nzVal::CuVector{Tv}
    dims::NTuple{2,Int}
    nnz::Ti

    function CuSparseMatrixCSR{Tv, Ti}(rowPtr::CuVector{<:Integer}, colVal::CuVector{<:Integer},
                                   nzVal::CuVector, dims::NTuple{2,<:Integer}) where {Tv, Ti<:Integer}
        new{Tv, Ti}(rowPtr, colVal, nzVal, dims, length(nzVal))
    end
end

CuSparseMatrixCSR{Tv, Ti}(csr::CuSparseMatrixCSR{Tv, Ti}) where {Tv, Ti} = csr
CuSparseMatrixCSR(A::CuSparseMatrixCSR) = A

function CUDACore.unsafe_free!(xs::CuSparseMatrixCSR)
    unsafe_free!(xs.rowPtr)
    unsafe_free!(xs.colVal)
    unsafe_free!(nonzeros(xs))
    return
end

GPUArrays.sparse_array_type(::Type{<:CuSparseMatrixCSC}) = CuSparseMatrixCSC
GPUArrays.sparse_array_type(::Type{<:CuSparseMatrixCSR}) = CuSparseMatrixCSR
GPUArrays.sparse_array_type(::Type{<:CuSparseVector}) = CuSparseVector
GPUArrays.dense_array_type(::Type{<:CuSparseVector}) = CuArray
GPUArrays.dense_array_type(::Type{<:CuSparseMatrixCSC}) = CuArray
GPUArrays.dense_array_type(::Type{<:CuSparseMatrixCSR}) = CuArray

"""
    CuSparseMatrixBSR{Tv, Ti}

Container to hold sparse matrices in block compressed sparse row (BSR) format on
the GPU. BSR format is also used in Intel MKL, and is suited to matrices that are
"block" sparse - rare blocks of non-sparse regions.

Construct it from another sparse format or a dense `CuMatrix` and a block size, as
`CuSparseMatrixBSR(A, blockDim)`. The blocks are stored row-major, unless converted from a
CSR matrix with `CuSparseMatrixBSR{Tv}(A, blockDim; dir='C')`.
"""
mutable struct CuSparseMatrixBSR{Tv, Ti} <: AbstractCuSparseMatrix{Tv, Ti}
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
    CuSparseMatrixCOO{Tv, Ti}

Container to hold sparse matrices in coordinate (COO) format on the GPU. COO
format is mainly useful to initially construct sparse matrices, afterwards
switch to [`CuSparseMatrixCSR`](@ref) for more functionality.

Construct it from its parts as `CuSparseMatrixCOO(rowInd, colInd, nzVal, dims)`, or with
`sparse(I::CuVector, J::CuVector, V::CuVector, m, n; fmt=:coo)`, which also sorts the
entries and combines duplicates.
"""
mutable struct CuSparseMatrixCOO{Tv, Ti} <: AbstractCuSparseMatrix{Tv, Ti}
    rowInd::CuVector{Ti}
    colInd::CuVector{Ti}
    nzVal::CuVector{Tv}
    dims::NTuple{2,Int}
    nnz::Ti

    function CuSparseMatrixCOO{Tv, Ti}(rowInd::CuVector{<:Integer}, colInd::CuVector{<:Integer},
                                   nzVal::CuVector, dims::NTuple{2,<:Integer}=(dimlub(rowInd),dimlub(colInd)),
                                   nnz::Integer=length(nzVal)) where {Tv, Ti}
        new{Tv, Ti}(rowInd,colInd,nzVal,dims,nnz)
    end
end

CuSparseMatrixCOO(A::CuSparseMatrixCOO) = A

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
const CuSparseMatrix{Tv, Ti} = Union{
    CuSparseMatrixCSC{Tv, Ti},
    CuSparseMatrixCSR{Tv, Ti},
    CuSparseMatrixBSR{Tv, Ti},
    CuSparseMatrixCOO{Tv, Ti}
}

"""
    CuSparseVecOrMat

Union type of [`CuSparseVector`](@ref) and [`CuSparseMatrix`](@ref).
"""
const CuSparseVecOrMat = Union{CuSparseVector,CuSparseMatrix}
const CuSparseMatrixAdjOrTrans = Union{
    Transpose{<:Any,<:Union{CuSparseMatrixCSC,CuSparseMatrixCSR,CuSparseMatrixCOO}},
    Adjoint{<:Any,<:Union{CuSparseMatrixCSC,CuSparseMatrixCSR,CuSparseMatrixCOO}}
}
const CuSparseMatrixConvertible = Union{CuSparseMatrix,CuSparseMatrixAdjOrTrans}

GPUArrays.csc_type(::Type{<:CuSparseMatrixConvertible}) = CuSparseMatrixCSC
GPUArrays.csr_type(::Type{<:CuSparseMatrixConvertible}) = CuSparseMatrixCSR
GPUArrays.coo_type(::Type{<:CuSparseMatrixConvertible}) = CuSparseMatrixCOO

GPUArrays.csc_type(A::CuSparseMatrixConvertible) = GPUArrays.csc_type(typeof(A))
GPUArrays.csr_type(A::CuSparseMatrixConvertible) = GPUArrays.csr_type(typeof(A))
GPUArrays.coo_type(A::CuSparseMatrixConvertible) = GPUArrays.coo_type(typeof(A))

# NOTE: we use Cint as default Ti on CUDA instead of Int to provide
# maximum compatiblity to old CUSPARSE APIs
function CuSparseVector{Tv}(iPtr::CuVector{<:Integer}, nzVal::CuVector, len::Integer) where {Tv}
    CuSparseVector{Tv, Cint}(convert(CuVector{Cint}, iPtr), nzVal, len)
end

function CuSparseMatrixCSC{Tv}(colPtr::CuVector{<:Integer}, rowVal::CuVector{<:Integer},
                               nzVal::CuVector, dims::NTuple{2,<:Integer}) where {Tv}
    CuSparseMatrixCSC{Tv, Cint}(colPtr, rowVal, nzVal, dims)
end

function CuSparseMatrixCSR{Tv}(rowPtr::CuVector{<:Integer}, colVal::CuVector{<:Integer},
                               nzVal::CuVector, dims::NTuple{2,<:Integer}) where {Tv}
    CuSparseMatrixCSR{Tv, Cint}(rowPtr, colVal, nzVal, dims)
end

function CuSparseMatrixBSR{Tv}(rowPtr::CuVector{<:Integer}, colVal::CuVector{<:Integer},
                               nzVal::CuVector, dims::NTuple{2,<:Integer},
                               blockDim::Integer, dir::SparseChar, nnz::Integer) where {Tv}
    CuSparseMatrixBSR{Tv, Cint}(rowPtr, colVal, nzVal, dims, blockDim, dir, nnz)
end

function CuSparseMatrixCOO{Tv}(rowInd::CuVector{<:Integer}, colInd::CuVector{<:Integer},
                               nzVal::CuVector, dims::NTuple{2,<:Integer}=(dimlub(rowInd),dimlub(colInd)),
                               nnz::Integer=length(nzVal)) where {Tv}
    CuSparseMatrixCOO{Tv, Cint}(rowInd,colInd,nzVal,dims,nnz)
end

function CuSparseArrayCSR{Tv}(rowPtr::CuArray{<:Integer, M}, colVal::CuArray{<:Integer, M},
                              nzVal::CuArray{Tv, M}, dims::NTuple{N,<:Integer}) where {Tv, M, N}
    CuSparseArrayCSR{Tv, Cint, N}(rowPtr, colVal, nzVal, dims)
end

## convenience constructors
CuSparseVector(iPtr::DenseCuArray{<:Integer}, nzVal::DenseCuArray{T}, len::Integer) where {T} =
    CuSparseVector{T}(iPtr, nzVal, len)

CuSparseMatrixCSC(colPtr::DenseCuArray{<:Integer}, rowVal::DenseCuArray{<:Integer},
                  nzVal::DenseCuArray{T}, dims::NTuple{2,<:Integer}) where {T} =
    CuSparseMatrixCSC{T}(colPtr, rowVal, nzVal, dims)

CuSparseMatrixCSR(rowPtr::DenseCuArray, colVal::DenseCuArray, nzVal::DenseCuArray{T}, dims::NTuple{2,<:Integer}) where T =
    CuSparseMatrixCSR{T}(rowPtr, colVal, nzVal, dims)

CuSparseMatrixBSR(rowPtr::DenseCuArray, colVal::DenseCuArray, nzVal::DenseCuArray{T}, blockDim, dir, nnz,
                  dims::NTuple{2,<:Integer}) where T =
    CuSparseMatrixBSR{T}(rowPtr, colVal, nzVal, dims, blockDim, dir, nnz)

CuSparseMatrixCOO(rowInd::DenseCuArray, colInd::DenseCuArray, nzVal::DenseCuArray{T}, dims::NTuple{2,<:Integer}, nnz::Integer=length(nzVal)) where T =
    CuSparseMatrixCOO{T}(rowInd, colInd, nzVal, dims, nnz)

CuSparseArrayCSR(rowPtr::DenseCuArray, colVal::DenseCuArray, nzVal::DenseCuArray{T}, dims::NTuple{N,<:Integer}) where {T,N} =
    CuSparseArrayCSR{T}(rowPtr, colVal, nzVal, dims)

## conversions between element and index types

# like the identity conversions above, these return the input if the types already match.
# otherwise, all buffers are copied so that the result never partially aliases its input.
CuSparseVector{Tv, Ti}(x::CuSparseVector{Tv, Ti}) where {Tv, Ti} = x
CuSparseVector{Tv, Ti}(x::CuSparseVector) where {Tv, Ti} =
    CuSparseVector{Tv, Ti}(CuVector{Ti}(nonzeroinds(x)), CuVector{Tv}(nonzeros(x)), length(x))
CuSparseMatrixCSC{Tv, Ti}(A::CuSparseMatrixCSC) where {Tv, Ti} =
    CuSparseMatrixCSC{Tv, Ti}(CuVector{Ti}(A.colPtr), CuVector{Ti}(rowvals(A)),
                              CuVector{Tv}(nonzeros(A)), size(A))
CuSparseMatrixCSR{Tv, Ti}(A::CuSparseMatrixCSR) where {Tv, Ti} =
    CuSparseMatrixCSR{Tv, Ti}(CuVector{Ti}(A.rowPtr), CuVector{Ti}(A.colVal),
                              CuVector{Tv}(nonzeros(A)), size(A))
CuSparseMatrixBSR{Tv, Ti}(A::CuSparseMatrixBSR{Tv, Ti}) where {Tv, Ti} = A
CuSparseMatrixBSR{Tv, Ti}(A::CuSparseMatrixBSR) where {Tv, Ti} =
    CuSparseMatrixBSR{Tv, Ti}(CuVector{Ti}(A.rowPtr), CuVector{Ti}(A.colVal),
                              CuVector{Tv}(nonzeros(A)), size(A), A.blockDim, A.dir, A.nnzb)
CuSparseMatrixCOO{Tv, Ti}(A::CuSparseMatrixCOO{Tv, Ti}) where {Tv, Ti} = A
CuSparseMatrixCOO{Tv, Ti}(A::CuSparseMatrixCOO) where {Tv, Ti} =
    CuSparseMatrixCOO{Tv, Ti}(CuVector{Ti}(A.rowInd), CuVector{Ti}(A.colInd),
                              CuVector{Tv}(nonzeros(A)), size(A), nnz(A))

# converting only the element type preserves the index type
for SparseType in (:CuSparseVector, :CuSparseMatrixCSC, :CuSparseMatrixCSR,
                   :CuSparseMatrixBSR, :CuSparseMatrixCOO)
    @eval $SparseType{Tv}(A::$SparseType{<:Any, Ti}) where {Tv, Ti} = $SparseType{Tv, Ti}(A)
end

# conversions between formats that also change types: convert the types first, so that
# the format conversion only has to support matching types
for (SparseType, OtherTypes) in ((:CuSparseMatrixCSC, (:CuSparseMatrixCSR, :CuSparseMatrixBSR, :CuSparseMatrixCOO)),
                                 (:CuSparseMatrixCSR, (:CuSparseMatrixCSC, :CuSparseMatrixBSR, :CuSparseMatrixCOO)),
                                 (:CuSparseMatrixCOO, (:CuSparseMatrixCSC, :CuSparseMatrixCSR, :CuSparseMatrixBSR))),
    OtherType in OtherTypes
    @eval $SparseType{Tv, Ti}(A::$OtherType) where {Tv, Ti} = $SparseType($OtherType{Tv, Ti}(A))
end
for OtherType in (:CuSparseMatrixCSC, :CuSparseMatrixCSR, :CuSparseMatrixCOO)
    @eval CuSparseMatrixBSR{Tv, Ti}(A::$OtherType, blockDim::Integer) where {Tv, Ti} =
        CuSparseMatrixBSR($OtherType{Tv, Ti}(A), blockDim)
end

# Base.similar — mirrors SparseArrays.jl's contract.
#
# Two families of methods exist:
#   - Implicit `Ti` (inherited from the source):
#       similar(M)
#       similar(M, TvNew)
#       similar(M, TvNew, dims::Union{Dims{1}, Dims{2}})  (and Integer-vararg forms)
#   - Explicit `Ti` (caller-supplied, overrides the source):
#       similar(M, TvNew, TiNew)
#       similar(M, TvNew, TiNew, dims::Union{Dims{1}, Dims{2}})  (and Integer-vararg forms)
#
# For shapes that can't be represented as a sparse matrix (N≥3) we fall back to a
# dense `CuArray`, mirroring SparseArrays.jl's fallback to `Array`. The explicit-Ti
# family is restricted to Dims{1}/Dims{2}, matching SparseArrays.jl — for N≥3 the
# index type is irrelevant since the result is dense.
#
# Every method below routes through the fully-parameterized struct constructor
# (e.g. `CuSparseMatrixCSC{Tv, Ti}(...)`). The single-Tv-parameter convenience
# constructors (line ~220) canonicalize `Ti` to `Cint`, which would silently
# discard whatever index type was requested or inherited here.

# --- 0-dim: preserve everything (Tv, Ti, sparsity pattern) ---
Base.similar(Vec::CuSparseVector{Tv, Ti}) where {Tv, Ti} =
    CuSparseVector{Tv, Ti}(copy(nonzeroinds(Vec)), similar(nonzeros(Vec)), length(Vec))
Base.similar(Mat::CuSparseMatrixCSC{Tv, Ti}) where {Tv, Ti} =
    CuSparseMatrixCSC{Tv, Ti}(copy(Mat.colPtr), copy(rowvals(Mat)), similar(nonzeros(Mat)), size(Mat))
Base.similar(Mat::CuSparseMatrixCSR{Tv, Ti}) where {Tv, Ti} =
    CuSparseMatrixCSR{Tv, Ti}(copy(Mat.rowPtr), copy(Mat.colVal), similar(nonzeros(Mat)), size(Mat))
Base.similar(Mat::CuSparseMatrixBSR{Tv, Ti}) where {Tv, Ti} =
    CuSparseMatrixBSR{Tv, Ti}(copy(Mat.rowPtr), copy(Mat.colVal), similar(nonzeros(Mat)), size(Mat), Mat.blockDim, Mat.dir, nnz(Mat))
Base.similar(Mat::CuSparseMatrixCOO{Tv, Ti}) where {Tv, Ti} =
    CuSparseMatrixCOO{Tv, Ti}(copy(Mat.rowInd), copy(Mat.colInd), similar(nonzeros(Mat)), size(Mat), nnz(Mat))

# --- 1 type arg (TvNew): change eltype, preserve Ti and sparsity pattern ---
Base.similar(Vec::CuSparseVector{<:Any, Ti}, ::Type{T}) where {T, Ti} =
    CuSparseVector{T, Ti}(copy(nonzeroinds(Vec)), similar(nonzeros(Vec), T), length(Vec))
Base.similar(Mat::CuSparseMatrixCSC{<:Any, Ti}, ::Type{T}) where {T, Ti} =
    CuSparseMatrixCSC{T, Ti}(copy(Mat.colPtr), copy(rowvals(Mat)), similar(nonzeros(Mat), T), size(Mat))
Base.similar(Mat::CuSparseMatrixCSR{<:Any, Ti}, ::Type{T}) where {T, Ti} =
    CuSparseMatrixCSR{T, Ti}(copy(Mat.rowPtr), copy(Mat.colVal), similar(nonzeros(Mat), T), size(Mat))
Base.similar(Mat::CuSparseMatrixBSR{<:Any, Ti}, ::Type{T}) where {T, Ti} =
    CuSparseMatrixBSR{T, Ti}(copy(Mat.rowPtr), copy(Mat.colVal), similar(nonzeros(Mat), T), size(Mat), Mat.blockDim, Mat.dir, nnz(Mat))
Base.similar(Mat::CuSparseMatrixCOO{<:Any, Ti}, ::Type{T}) where {T, Ti} =
    CuSparseMatrixCOO{T, Ti}(copy(Mat.rowInd), copy(Mat.colInd), similar(nonzeros(Mat), T), size(Mat), nnz(Mat))

# --- 2 type args (TvNew, TiNew): structure-preserving, with explicit index type ---
Base.similar(Vec::CuSparseVector, ::Type{T}, ::Type{Ti}) where {T, Ti} =
    CuSparseVector{T, Ti}(copyto!(similar(nonzeroinds(Vec), Ti), nonzeroinds(Vec)), similar(nonzeros(Vec), T), length(Vec))
Base.similar(Mat::CuSparseMatrixCSC, ::Type{T}, ::Type{Ti}) where {T, Ti} =
    CuSparseMatrixCSC{T, Ti}(copyto!(similar(Mat.colPtr, Ti), Mat.colPtr), copyto!(similar(rowvals(Mat), Ti), rowvals(Mat)), similar(nonzeros(Mat), T), size(Mat))
Base.similar(Mat::CuSparseMatrixCSR, ::Type{T}, ::Type{Ti}) where {T, Ti} =
    CuSparseMatrixCSR{T, Ti}(copyto!(similar(Mat.rowPtr, Ti), Mat.rowPtr), copyto!(similar(Mat.colVal, Ti), Mat.colVal), similar(nonzeros(Mat), T), size(Mat))
Base.similar(Mat::CuSparseMatrixBSR, ::Type{T}, ::Type{Ti}) where {T, Ti} =
    CuSparseMatrixBSR{T, Ti}(copyto!(similar(Mat.rowPtr, Ti), Mat.rowPtr), copyto!(similar(Mat.colVal, Ti), Mat.colVal), similar(nonzeros(Mat), T), size(Mat), Mat.blockDim, Mat.dir, nnz(Mat))
Base.similar(Mat::CuSparseMatrixCOO, ::Type{T}, ::Type{Ti}) where {T, Ti} =
    CuSparseMatrixCOO{T, Ti}(copyto!(similar(Mat.rowInd, Ti), Mat.rowInd), copyto!(similar(Mat.colInd, Ti), Mat.colInd), similar(nonzeros(Mat), T), size(Mat), nnz(Mat))

# --- 2D with shape: empty sparse matrix. `Ti` is inherited from source, or supplied. ---
Base.similar(Mat::CuSparseMatrixCSC{<:Any, Ti}, ::Type{T}, N::Int, M::Int) where {T, Ti} =
    CuSparseMatrixCSC{T, Ti}(CUDACore.zeros(Ti, 1), CUDACore.zeros(Ti, 0), CuVector{T}(undef, 0), (N, M))
Base.similar(Mat::CuSparseMatrixCSR{<:Any, Ti}, ::Type{T}, N::Int, M::Int) where {T, Ti} =
    CuSparseMatrixCSR{T, Ti}(CUDACore.zeros(Ti, 1), CUDACore.zeros(Ti, 0), CuVector{T}(undef, 0), (N, M))
Base.similar(Mat::CuSparseMatrixCOO{<:Any, Ti}, ::Type{T}, N::Int, M::Int) where {T, Ti} =
    CuSparseMatrixCOO{T, Ti}(CUDACore.zeros(Ti, 0), CUDACore.zeros(Ti, 0), CuVector{T}(undef, 0), (N, M))
Base.similar(Mat::CuSparseMatrixBSR{<:Any, Ti}, ::Type{T}, N::Int, M::Int) where {T, Ti} =
    CuSparseMatrixBSR{T, Ti}(CUDACore.zeros(Ti, 1), CUDACore.zeros(Ti, 0), CuVector{T}(undef, 0), (N, M), Mat.blockDim, Mat.dir, 0)

Base.similar(Mat::CuSparseMatrixCSC, ::Type{T}, ::Type{Ti}, N::Int, M::Int) where {T, Ti} =
    CuSparseMatrixCSC{T, Ti}(CUDACore.zeros(Ti, 1), CUDACore.zeros(Ti, 0), CuVector{T}(undef, 0), (N, M))
Base.similar(Mat::CuSparseMatrixCSR, ::Type{T}, ::Type{Ti}, N::Int, M::Int) where {T, Ti} =
    CuSparseMatrixCSR{T, Ti}(CUDACore.zeros(Ti, 1), CUDACore.zeros(Ti, 0), CuVector{T}(undef, 0), (N, M))
Base.similar(Mat::CuSparseMatrixCOO, ::Type{T}, ::Type{Ti}, N::Int, M::Int) where {T, Ti} =
    CuSparseMatrixCOO{T, Ti}(CUDACore.zeros(Ti, 0), CUDACore.zeros(Ti, 0), CuVector{T}(undef, 0), (N, M))
Base.similar(Mat::CuSparseMatrixBSR, ::Type{T}, ::Type{Ti}, N::Int, M::Int) where {T, Ti} =
    CuSparseMatrixBSR{T, Ti}(CUDACore.zeros(Ti, 1), CUDACore.zeros(Ti, 0), CuVector{T}(undef, 0), (N, M), Mat.blockDim, Mat.dir, 0)

# Forwarders: no T (eltype inherited) → (Tv, n, m); tuple shape → varargs.
Base.similar(Mat::CuSparseMatrixCSC{Tv}, N::Int, M::Int) where {Tv} = similar(Mat, Tv, N, M)
Base.similar(Mat::CuSparseMatrixCSR{Tv}, N::Int, M::Int) where {Tv} = similar(Mat, Tv, N, M)
Base.similar(Mat::CuSparseMatrixCOO{Tv}, N::Int, M::Int) where {Tv} = similar(Mat, Tv, N, M)
Base.similar(Mat::CuSparseMatrixBSR{Tv}, N::Int, M::Int) where {Tv} = similar(Mat, Tv, N, M)

Base.similar(Mat::CuSparseMatrixCSC, T::Type, dims::Tuple{Int, Int}) = similar(Mat, T, dims...)
Base.similar(Mat::CuSparseMatrixCSR, T::Type, dims::Tuple{Int, Int}) = similar(Mat, T, dims...)
Base.similar(Mat::CuSparseMatrixCOO, T::Type, dims::Tuple{Int, Int}) = similar(Mat, T, dims...)
Base.similar(Mat::CuSparseMatrixBSR, T::Type, dims::Tuple{Int, Int}) = similar(Mat, T, dims...)

Base.similar(Mat::CuSparseMatrixCSC, T::Type, Ti::Type, dims::Tuple{Int, Int}) = similar(Mat, T, Ti, dims...)
Base.similar(Mat::CuSparseMatrixCSR, T::Type, Ti::Type, dims::Tuple{Int, Int}) = similar(Mat, T, Ti, dims...)
Base.similar(Mat::CuSparseMatrixCOO, T::Type, Ti::Type, dims::Tuple{Int, Int}) = similar(Mat, T, Ti, dims...)
Base.similar(Mat::CuSparseMatrixBSR, T::Type, Ti::Type, dims::Tuple{Int, Int}) = similar(Mat, T, Ti, dims...)

Base.similar(Mat::CuSparseMatrixCSC, dims::Tuple{Int, Int}) = similar(Mat, dims...)
Base.similar(Mat::CuSparseMatrixCSR, dims::Tuple{Int, Int}) = similar(Mat, dims...)
Base.similar(Mat::CuSparseMatrixCOO, dims::Tuple{Int, Int}) = similar(Mat, dims...)
Base.similar(Mat::CuSparseMatrixBSR, dims::Tuple{Int, Int}) = similar(Mat, dims...)

# --- 1D with shape: empty CuSparseVector. `Ti` inherited or supplied. ---
Base.similar(Mat::CuSparseMatrix{<:Any, Ti}, ::Type{T}, dims::Dims{1}) where {Ti, T} =
    CuSparseVector{T, Ti}(CuVector{Ti}(undef, 0), CuVector{T}(undef, 0), dims[1])
Base.similar(Mat::CuSparseMatrix, ::Type{T}, ::Type{Ti}, dims::Dims{1}) where {T, Ti} =
    CuSparseVector{T, Ti}(CuVector{Ti}(undef, 0), CuVector{T}(undef, 0), dims[1])
Base.similar(Mat::CuSparseMatrix, dims::Dims{1}) = similar(Mat, eltype(Mat), dims)

# Integer-vararg forwarders for the explicit-Ti family (SparseArrays.jl has these).
Base.similar(Mat::CuSparseMatrix, T::Type, Ti::Type, m::Integer) = similar(Mat, T, Ti, (Int(m),))

# --- N≥3: dense CuArray (Ti is irrelevant; no explicit-Ti variant per SparseArrays). ---
Base.similar(::CuSparseMatrix, ::Type{T}, dims::Dims) where {T} = CuArray{T}(undef, dims)
Base.similar(Mat::CuSparseMatrix, dims::Dims) = similar(Mat, eltype(Mat), dims)

Base.similar(Mat::CuSparseArrayCSR) = CuSparseArrayCSR(copy(Mat.rowPtr), copy(Mat.colVal), similar(nonzeros(Mat)), size(Mat))

## array interface

Base.length(g::CuSparseVector) = g.len
Base.size(g::CuSparseVector) = (g.len,)

Base.length(g::CuSparseMatrix) = prod(g.dims)
Base.size(g::CuSparseMatrix) = g.dims

Base.length(g::CuSparseArrayCSR) = prod(g.dims)
Base.size(g::CuSparseArrayCSR) = g.dims

function Base.size(g::CuSparseVector, d::Integer)
    if d == 1
        return g.len
    elseif d > 1
        return 1
    else
        throw(ArgumentError("dimension must be ≥ 1, got $d"))
    end
end

function Base.size(g::CuSparseMatrix, d::Integer)
    if 1 <= d <= 2
        return g.dims[d]
    elseif d > 1
        return 1
    else
        throw(ArgumentError("dimension must be ≥ 1, got $d"))
    end
end

function Base.size(g::CuSparseArrayCSR{Tv,Ti,N}, d::Integer) where {Tv,Ti,N}
    if 1 <= d <= N
        return g.dims[d]
    elseif d > 1
        return 1
    else
        throw(ArgumentError("dimension must be ≥ 1, got $d"))
    end
end

## sparse array interface

function SparseArrays.sparsevec(I::CuArray{Ti}, V::CuArray{Tv}, n::Integer) where {Ti,Tv}
    CuSparseVector(I, V, n)
end

SparseArrays.spdiagm(kv::Pair{<:Integer,<:CuVector}...) = _cuda_spdiagm(nothing, kv...)
SparseArrays.spdiagm(m::Integer, n::Integer, kv::Pair{<:Integer,<:CuVector}...) = _cuda_spdiagm((Int(m),Int(n)), kv...)
SparseArrays.spdiagm(v::CuVector) = _cuda_spdiagm(nothing, 0 => v)
SparseArrays.spdiagm(m::Integer, n::Integer, v::CuVector) = _cuda_spdiagm((Int(m), Int(n)), 0 => v)

function _cuda_spdiagm(size, kv::Pair{<:Integer, <:CuVector}...)
    I, J, V, mmax, nmax = _cuda_spdiagm_internal(kv...)
    mnmax = max(mmax, nmax)
    m, n = something(size, (mnmax,mnmax))
    (m ≥ mmax && n ≥ nmax) || throw(DimensionMismatch("invalid size=$size"))
    return sparse(CuVector(I), CuVector(J), V, m, n)
end

function _cuda_spdiagm_internal(kv::Pair{T,<:CuVector}...) where {T<:Integer}
    ncoeffs = 0
    for p in kv
        ncoeffs += SparseArrays._nnz(p.second)
    end
    I = Vector{T}(undef, ncoeffs)
    J = Vector{T}(undef, ncoeffs)
    V = CuArray{promote_type(map(x -> eltype(x.second), kv)...)}(undef, ncoeffs)
    i = 0
    m = 0
    n = 0
    for p in kv
        k = p.first
        v = p.second
        if k < 0
            row = -k
            col = 0
        elseif k > 0
            row = 0
            col = k
        else
            row = 0
            col = 0
        end
        numel = SparseArrays._nnz(v)
        r = 1+i:numel+i
        I_r, J_r = SparseArrays._indices(v, row, col)
        copyto!(view(I, r), I_r)
        copyto!(view(J, r), J_r)
        copyto!(view(V, r), v)
        veclen = length(v)
        m = max(m, row + veclen)
        n = max(n, col + veclen)
        i += numel
    end
    return I, J, V, m, n
end

SparseArrays.nnz(g::CuSparseMatrixBSR) = g.nnzb * g.blockDim * g.blockDim


## indexing

# translations
Base.getindex(A::AbstractCuSparseVector, ::Colon)          = copy(A)
Base.getindex(A::AbstractCuSparseMatrix, ::Colon, ::Colon) = copy(A)
Base.getindex(A::AbstractCuSparseMatrix, i, ::Colon)       = getindex(A, i, 1:size(A, 2))
Base.getindex(A::AbstractCuSparseMatrix, ::Colon, i)       = getindex(A, 1:size(A, 1), i)
Base.getindex(A::AbstractCuSparseMatrix, I::Tuple{Integer,Integer}) = getindex(A, I[1], I[2])

# Indexing paths that produce a 1-D sparse result. These have to bypass
# `Base._unsafe_getindex` — it would otherwise call `setindex!` on the
# `CuSparseVector` returned by `similar`, which we don't define.

# Linearization: write `(j-1)*nrows + rowVal[k]` per entry. CSC storage order is
# already column-major with sorted rows within each column, so the output `iPtr` is
# monotonically increasing without an explicit sort. Other formats convert to CSC.
function _csc_linearize_kernel!(iPtr_out, colPtr, rowVal, nrows)
    Ti = eltype(colPtr)
    j = Ti(threadIdx().x + (blockIdx().x - Int32(1)) * blockDim().x)
    j > Ti(length(colPtr) - 1) && return nothing
    @inbounds for k in colPtr[j]:(colPtr[j + one(Ti)] - one(Ti))
        iPtr_out[k] = (j - one(Ti)) * Ti(nrows) + rowVal[k]
    end
    return nothing
end

function Base.getindex(A::CuSparseMatrixCSC{Tv, Ti}, ::Colon) where {Tv, Ti}
    nnz_A = nnz(A)
    iPtr = CuVector{Ti}(undef, nnz_A)
    if nnz_A > 0
        ncols = size(A, 2)
        threads = min(256, ncols)
        blocks = cld(ncols, threads)
        @cuda threads=threads blocks=blocks _csc_linearize_kernel!(
            iPtr, A.colPtr, A.rowVal, size(A, 1)
        )
    end
    return CuSparseVector(iPtr, copy(nonzeros(A)), prod(size(A)))
end
Base.getindex(A::CuSparseMatrixCSR, ::Colon) = CuSparseMatrixCSC(A)[:]
Base.getindex(A::CuSparseMatrixCOO, ::Colon) = CuSparseMatrixCSC(A)[:]
Base.getindex(A::CuSparseMatrixBSR, ::Colon) = CuSparseMatrixCSC(A)[:]

# Range linearization: slice the full linearization. Wasteful for short ranges, but
# avoids a second specialized kernel.
function Base.getindex(A::CuSparseMatrix{Tv, Ti}, I::AbstractUnitRange) where {Tv, Ti}
    @boundscheck checkbounds(LinearIndices(A), I)
    v = A[:]
    inds = nonzeroinds(v)
    lo, hi = Ti(first(I)), Ti(last(I))
    mask = (inds .>= lo) .& (inds .<= hi)
    return CuSparseVector(inds[mask] .- (lo - one(Ti)), nonzeros(v)[mask], length(I))
end

# Row/column subset of a single column/row: walk one column (CSC) or row (CSR) of
# storage and filter by the range. Two scalar `colPtr`/`rowPtr` reads at the
# boundary, matching the existing `::Colon, j` / `i, ::Colon` methods below —
# callers must enable scalar indexing if those rules are in effect.
function Base.getindex(A::CuSparseMatrixCSC{Tv, Ti}, I::AbstractUnitRange, j::Integer) where {Tv, Ti}
    @boundscheck checkbounds(A, I, j)
    r1 = Int(A.colPtr[j])
    r2 = Int(A.colPtr[j + 1]) - 1
    r1 > r2 && return CuSparseVector(CuVector{Ti}(undef, 0), CuVector{Tv}(undef, 0), length(I))
    rows = rowvals(A)[r1:r2]
    vals = nonzeros(A)[r1:r2]
    lo, hi = Ti(first(I)), Ti(last(I))
    mask = (rows .>= lo) .& (rows .<= hi)
    return CuSparseVector(rows[mask] .- (lo - one(Ti)), vals[mask], length(I))
end

function Base.getindex(A::CuSparseMatrixCSR{Tv, Ti}, i::Integer, J::AbstractUnitRange) where {Tv, Ti}
    @boundscheck checkbounds(A, i, J)
    c1 = Int(A.rowPtr[i])
    c2 = Int(A.rowPtr[i + 1]) - 1
    c1 > c2 && return CuSparseVector(CuVector{Ti}(undef, 0), CuVector{Tv}(undef, 0), length(J))
    cols = A.colVal[c1:c2]
    vals = nonzeros(A)[c1:c2]
    lo, hi = Ti(first(J)), Ti(last(J))
    mask = (cols .>= lo) .& (cols .<= hi)
    return CuSparseVector(cols[mask] .- (lo - one(Ti)), vals[mask], length(J))
end

# Off-axis range slices for the other format: round-trip via CSC.
Base.getindex(A::CuSparseMatrixCSR, I::AbstractUnitRange, j::Integer) = CuSparseMatrixCSC(A)[I, j]
Base.getindex(A::CuSparseMatrixCSC, i::Integer, J::AbstractUnitRange) = CuSparseMatrixCSR(A)[i, J]
Base.getindex(A::CuSparseMatrixCOO, I::AbstractUnitRange, j::Integer) = CuSparseMatrixCSC(A)[I, j]
Base.getindex(A::CuSparseMatrixCOO, i::Integer, J::AbstractUnitRange) = CuSparseMatrixCSR(A)[i, J]
Base.getindex(A::CuSparseMatrixBSR, I::AbstractUnitRange, j::Integer) = CuSparseMatrixCSC(A)[I, j]
Base.getindex(A::CuSparseMatrixBSR, i::Integer, J::AbstractUnitRange) = CuSparseMatrixCSR(A)[i, J]

# column slices
function Base.getindex(x::CuSparseMatrixCSC, ::Colon, j::Integer)
    checkbounds(x, :, j)
    r1 = convert(Int, x.colPtr[j])
    r2 = convert(Int, x.colPtr[j+1]) - 1
    CuSparseVector(rowvals(x)[r1:r2], nonzeros(x)[r1:r2], size(x, 1))
end

function Base.getindex(x::CuSparseMatrixCSR, i::Integer, ::Colon)
    checkbounds(x, i, :)
    c1 = convert(Int, x.rowPtr[i])
    c2 = convert(Int, x.rowPtr[i+1]) - 1
    CuSparseVector(x.colVal[c1:c2], nonzeros(x)[c1:c2], size(x, 2))
end

function Base.getindex(x::CuSparseMatrixCOO{T}, i::Integer, ::Colon) where {T}
    checkbounds(x, i, :)
    if issorted(x.rowInd)
        row_start = searchsortedfirst(x.rowInd, i)
        row_end   = min(searchsortedlast(x.rowInd, i), length(x.rowInd))
        row_start == length(x.rowInd) + 1 && return CuSparseVector(similar(x.rowInd, 0), CUDACore.zeros(T, 0), size(x, 2))
        CuSparseVector(x.colInd[row_start:row_end], x.nzVal[row_start:row_end], size(x, 2))
    else
        row_inds = findall(ix->ix == i, x.rowInd)
        isnothing(row_inds) && return CuSparseVector(similar(x.rowInd, 0), CUDACore.zeros(T, 0), size(x, 2))
        CuSparseVector(x.colInd[row_inds], x.nzVal[row_inds], size(x, 2))
    end
end

function Base.getindex(x::CuSparseMatrixCOO{T}, ::Colon, j::Integer) where {T}
    checkbounds(x, :, j)
    if issorted(x.colInd)
        col_start = searchsortedfirst(x.colInd, j)
        col_end   = min(searchsortedlast(x.colInd, j), length(x.colInd))
        col_start == length(x.colInd) + 1 && return CuSparseVector(similar(x.colInd, 0), CUDACore.zeros(T, 0), size(x, 2))
        CuSparseVector(x.rowInd[col_start:col_end], x.nzVal[col_start:col_end], size(x, 1))
    else
        col_inds = findall(ix->ix == j, x.colInd)
        isnothing(col_inds) && return CuSparseVector(similar(x.colInd, 0), CUDACore.zeros(T, 0), size(x, 1))
        CuSparseVector(x.rowInd[col_inds], x.nzVal[col_inds], size(x, 1))
    end
end

# Off-axis row/column slices: convert to COO (cheap on-device pointer expansion) and
# mask. Output ordering of the result comes from COO's secondary-axis sort:
#   - CSC→COO is sorted by row then col, so masking by row yields col-sorted output;
#   - CSR→COO is sorted by row then col natively, so masking by col yields row-sorted output.
function Base.getindex(A::CuSparseMatrixCSC{Tv, Ti}, i::Integer, ::Colon) where {Tv, Ti}
    @boundscheck checkbounds(A, i, :)
    coo = CuSparseMatrixCOO(A)
    mask = coo.rowInd .== Cint(i)
    return CuSparseVector(coo.colInd[mask], nonzeros(coo)[mask], size(A, 2))
end
function Base.getindex(A::CuSparseMatrixCSR{Tv, Ti}, ::Colon, j::Integer) where {Tv, Ti}
    @boundscheck checkbounds(A, :, j)
    coo = CuSparseMatrixCOO(A)
    mask = coo.colInd .== Cint(j)
    return CuSparseVector(coo.rowInd[mask], nonzeros(coo)[mask], size(A, 1))
end

function Base.getindex(A::CuSparseVector{Tv, Ti}, i::Integer) where {Tv, Ti}
    @boundscheck checkbounds(A, i)
    result = zero(Tv)
    for k in 1:nnz(A)
        A.iPtr[k] == i && (result = sum_duplicate(result, A.nzVal[k]))
    end
    return result
end

# Scalar getindex methods linear-scan the minor axis rather than binary-searching
# and sum across matching entries. cuSPARSE formats don't guarantee sorted indices
# within a major-axis slice (e.g. SpGEMM output may leave CSR columns unsorted
# within a row, and COO is only guaranteed row-sorted), nor uniqueness — duplicate
# (i, j) entries are permitted and their values sum, matching the convention of
# Julia's `sparse()` constructor and SciPy/CuPy. For Bool we OR instead of sum,
# also matching `sparse()`, since Bool + Bool doesn't stay Bool.
sum_duplicate(a, b) = a + b
sum_duplicate(a::Bool, b::Bool) = a | b

function Base.getindex(A::CuSparseMatrixCSC{T}, i0::Integer, i1::Integer) where T
    @boundscheck checkbounds(A, i0, i1)
    r1 = Int(A.colPtr[i1])
    r2 = Int(A.colPtr[i1+1]-1)
    result = zero(T)
    for k in r1:r2
        rowvals(A)[k] == i0 && (result = sum_duplicate(result, nonzeros(A)[k]))
    end
    return result
end

function Base.getindex(A::CuSparseMatrixCSR{T}, i0::Integer, i1::Integer) where T
    @boundscheck checkbounds(A, i0, i1)
    c1 = Int(A.rowPtr[i0])
    c2 = Int(A.rowPtr[i0+1]-1)
    result = zero(T)
    for k in c1:c2
        A.colVal[k] == i1 && (result = sum_duplicate(result, nonzeros(A)[k]))
    end
    return result
end

function Base.getindex(A::CuSparseMatrixCOO{T}, i0::Integer, i1::Integer) where T
    @boundscheck checkbounds(A, i0, i1)
    # cuSPARSE only guarantees COO is sorted by row, so binary-search the row
    # range but linear-scan for the column.
    r1 = searchsortedfirst(A.rowInd, i0, Base.Order.Forward)
    (r1 > length(A.rowInd) || A.rowInd[r1] > i0) && return zero(T)
    r2 = searchsortedlast(A.rowInd, i0, Base.Order.Forward)
    result = zero(T)
    for k in r1:r2
        A.colInd[k] == i1 && (result = sum_duplicate(result, nonzeros(A)[k]))
    end
    return result
end

function Base.getindex(A::CuSparseMatrixBSR{T}, i0::Integer, i1::Integer) where T
    @boundscheck checkbounds(A, i0, i1)
    i0_block, i0_idx = fldmod1(i0, A.blockDim)
    i1_block, i1_idx = fldmod1(i1, A.blockDim)
    block_idx = (i0_idx - 1) * A.blockDim + i1_idx - 1
    c1 = Int(A.rowPtr[i0_block])
    c2 = Int(A.rowPtr[i0_block+1]-1)
    result = zero(T)
    for k in c1:c2
        A.colVal[k] == i1_block && (result = sum_duplicate(result, nonzeros(A)[k+block_idx]))
    end
    return result
end

# matrix slices
function Base.getindex(A::CuSparseArrayCSR{Tv, Ti, N}, ::Colon, ::Colon, idxs::Integer...) where {Tv, Ti, N}
    @boundscheck checkbounds(A, :, :, idxs...)
    CuSparseMatrixCSR(A.rowPtr[:,idxs...], A.colVal[:,idxs...], nonzeros(A)[:,idxs...], size(A)[1:2])
end

function Base.getindex(A::CuSparseArrayCSR{Tv, Ti, N}, i0::Integer, i1::Integer, idxs::Integer...) where {Tv, Ti, N}
    @boundscheck checkbounds(A, i0, i1, idxs...)
    CuSparseMatrixCSR(A.rowPtr[:,idxs...], A.colVal[:,idxs...], nonzeros(A)[:,idxs...], size(A)[1:2])[i0, i1]
end

# slice matrix by masking rows and columns

function Base.getindex(A::CuSparseMatrixCSR{Tv, Ti}, Imask::CuVector{Bool}, Jmask::CuVector{Bool}) where {Tv, Ti}
    @boundscheck checkbounds(A, Imask, Jmask)

    m, n = size(A)
    rowmap = cumsum(Ti.(Imask))
    colmap = cumsum(Ti.(Jmask))
    new_m = m > 0 ? Int(CUDACore.@allowscalar rowmap[end]) : 0
    new_n = n > 0 ? Int(CUDACore.@allowscalar colmap[end]) : 0

    # pass 1: count kept entries per new row
    counts = CUDACore.zeros(Ti, new_m)
    if new_m > 0 && new_n > 0
        threads = min(256, m)
        blocks = cld(m, threads)
        @cuda threads = threads blocks = blocks _csr_count_kernel!(counts, A.rowPtr, A.colVal, Imask, Jmask, rowmap)
    end

    # build new rowPtr from counts: [1, 1+cumsum(counts)...]
    new_rowPtr = vcat(CuVector{Ti}([one(Ti)]), cumsum(counts) .+ one(Ti))
    new_nnz = Int(CUDACore.@allowscalar new_rowPtr[end]) - 1

    # pass 2: fill entries
    new_colVal = CuVector{Ti}(undef, new_nnz)
    new_nzVal = CuVector{Tv}(undef, new_nnz)
    if new_nnz > 0
        threads = min(256, m)
        blocks = cld(m, threads)
        @cuda threads = threads blocks = blocks _csr_fill_kernel!(
            new_colVal, new_nzVal, new_rowPtr, A.rowPtr, A.colVal, A.nzVal,
            Imask, Jmask, rowmap, colmap
        )
    end

    return CuSparseMatrixCSR{Tv, Ti}(new_rowPtr, new_colVal, new_nzVal, (new_m, new_n))
end

# CSR: one thread per original row — count entries where column is selected
function _csr_count_kernel!(counts, rowPtr, colVal, Imask, Jmask, rowmap)
    i = threadIdx().x + (blockIdx().x - Int32(1)) * blockDim().x
    i > length(Imask) && return nothing
    @inbounds begin
        Imask[i] || return nothing
        new_i = rowmap[i]
        c = zero(eltype(counts))
        for j in rowPtr[i]:(rowPtr[i + 1] - one(eltype(rowPtr)))
            if Jmask[colVal[j]]
                c += one(eltype(counts))
            end
        end
        counts[new_i] = c
    end
    return nothing
end

# CSR: one thread per original row — fill entries with remapped column indices
function _csr_fill_kernel!(
        new_colVal, new_nzVal, new_rowPtr, rowPtr, colVal, nzVal,
        Imask, Jmask, rowmap, colmap
    )
    i = threadIdx().x + (blockIdx().x - Int32(1)) * blockDim().x
    i > length(Imask) && return nothing
    @inbounds begin
        Imask[i] || return nothing
        offset = new_rowPtr[rowmap[i]]
        for j in rowPtr[i]:(rowPtr[i + 1] - one(eltype(rowPtr)))
            col = colVal[j]
            if Jmask[col]
                new_colVal[offset] = colmap[col]
                new_nzVal[offset] = nzVal[j]
                offset += one(eltype(new_rowPtr))
            end
        end
    end
    return nothing
end

# CSC: reinterpret as transposed CSR, index with swapped masks, reinterpret back.
# A CSC (colPtr, rowVal, nzVal, (m,n)) is the same layout as CSR (rowPtr, colVal, nzVal, (n,m)).
function Base.getindex(A::CuSparseMatrixCSC{Tv, Ti}, Imask::CuVector{Bool}, Jmask::CuVector{Bool}) where {Tv, Ti}
    @boundscheck checkbounds(A, Imask, Jmask)
    A_as_csr = CuSparseMatrixCSR{Tv, Ti}(A.colPtr, A.rowVal, A.nzVal, reverse(size(A)))
    result_csr = A_as_csr[Jmask, Imask]
    return CuSparseMatrixCSC{Tv, Ti}(result_csr.rowPtr, result_csr.colVal, result_csr.nzVal, reverse(size(result_csr)))
end


## interop with sparse CPU arrays

# cpu to gpu
CuSparseVector{Tv, Ti}(Vec::SparseVector) where {Tv, Ti} =
    CuSparseVector{Tv, Ti}(CuVector{Ti}(Vec.nzind), CuVector{Tv}(Vec.nzval), length(Vec))
CuSparseVector{Tv, Ti}(Mat::SparseMatrixCSC) where {Tv, Ti} =
    size(Mat,2) == 1 ?
        CuSparseVector{Tv, Ti}(CuVector{Ti}(Mat.rowval), CuVector{Tv}(Mat.nzval), size(Mat)[1]) :
        throw(ArgumentError("The input argument must have a single column"))
CuSparseMatrixCSC{Tv, Ti}(Vec::SparseVector) where {Tv, Ti} =
    CuSparseMatrixCSC{Tv, Ti}(CuVector{Ti}([1, nnz(Vec)+1]), CuVector{Ti}(Vec.nzind),
                              CuVector{Tv}(Vec.nzval), (length(Vec), 1))
CuSparseMatrixCSR{Tv, Ti}(Vec::SparseVector) where {Tv, Ti} = CuSparseMatrixCSR(CuSparseMatrixCSC{Tv, Ti}(Vec))
CuSparseMatrixCSC{Tv, Ti}(Mat::SparseMatrixCSC) where {Tv, Ti} =
    CuSparseMatrixCSC{Tv, Ti}(CuVector{Ti}(Mat.colptr), CuVector{Ti}(Mat.rowval),
                              CuVector{Tv}(Mat.nzval), size(Mat))
CuSparseMatrixCSR{Tv, Ti}(Mat::Transpose{<:Any, <:SparseMatrixCSC}) where {Tv, Ti} =
    CuSparseMatrixCSR{Tv, Ti}(CuVector{Ti}(parent(Mat).colptr), CuVector{Ti}(parent(Mat).rowval),
                              CuVector{Tv}(parent(Mat).nzval), size(Mat))
CuSparseMatrixCSR{Tv, Ti}(Mat::Adjoint{<:Any, <:SparseMatrixCSC}) where {Tv, Ti} =
    CuSparseMatrixCSR{Tv, Ti}(CuVector{Ti}(parent(Mat).colptr), CuVector{Ti}(parent(Mat).rowval),
                              CuVector{Tv}(conj.(parent(Mat).nzval)), size(Mat))
CuSparseMatrixCSC{Tv, Ti}(Mat::Union{Transpose{<:Any, <:SparseMatrixCSC}, Adjoint{<:Any, <:SparseMatrixCSC}}) where {Tv, Ti} =
    CuSparseMatrixCSC(CuSparseMatrixCSR{Tv, Ti}(Mat))
CuSparseMatrixCSR{Tv, Ti}(Mat::SparseMatrixCSC) where {Tv, Ti} = CuSparseMatrixCSR(CuSparseMatrixCSC{Tv, Ti}(Mat))
CuSparseMatrixBSR{Tv, Ti}(Mat::SparseMatrixCSC, blockdim) where {Tv, Ti} = CuSparseMatrixBSR(CuSparseMatrixCSR{Tv, Ti}(Mat), blockdim)
CuSparseMatrixCOO{Tv, Ti}(Mat::Union{SparseMatrixCSC, Transpose{<:Any, <:SparseMatrixCSC}, Adjoint{<:Any, <:SparseMatrixCSC}}) where {Tv, Ti} =
    CuSparseMatrixCOO(CuSparseMatrixCSR{Tv, Ti}(Mat))

# NOTE: we eagerly convert the indices to Cint here to avoid additional conversion later on
const CPUSparseMatrix = Union{SparseMatrixCSC, Transpose{<:Any, <:SparseMatrixCSC}, Adjoint{<:Any, <:SparseMatrixCSC}}
CuSparseVector{Tv}(x::Union{SparseVector, SparseMatrixCSC}) where {Tv} = CuSparseVector{Tv, Cint}(x)
CuSparseMatrixCSC{Tv}(x::Union{SparseVector, CPUSparseMatrix}) where {Tv} = CuSparseMatrixCSC{Tv, Cint}(x)
CuSparseMatrixCSR{Tv}(x::Union{SparseVector, CPUSparseMatrix}) where {Tv} = CuSparseMatrixCSR{Tv, Cint}(x)
CuSparseMatrixBSR{Tv}(x::SparseMatrixCSC, blockdim) where {Tv} = CuSparseMatrixBSR{Tv, Cint}(x, blockdim)
CuSparseMatrixCOO{Tv}(x::CPUSparseMatrix) where {Tv} = CuSparseMatrixCOO{Tv, Cint}(x)

# untyped variants
CuSparseVector(x::AbstractSparseArray{Tv}) where {Tv} = CuSparseVector{Tv}(x)
CuSparseMatrixCSC(x::AbstractSparseArray{Tv}) where {Tv} = CuSparseMatrixCSC{Tv}(x)
CuSparseMatrixCSR(x::AbstractSparseArray{Tv}) where {Tv} = CuSparseMatrixCSR{Tv}(x)
CuSparseMatrixBSR(x::AbstractSparseArray{Tv}, blockdim) where {Tv} = CuSparseMatrixBSR{Tv}(x, blockdim)
CuSparseMatrixCOO(x::AbstractSparseArray{Tv}) where {Tv} = CuSparseMatrixCOO{Tv}(x)

# adjoint / transpose
CuSparseMatrixCSR(x::Transpose{T}) where {T} = CuSparseMatrixCSR{T}(x)
CuSparseMatrixCSR(x::Adjoint{T}) where {T} = CuSparseMatrixCSR{T}(x)
CuSparseMatrixCSC(x::Transpose{T}) where {T} = CuSparseMatrixCSC{T}(x)
CuSparseMatrixCSC(x::Adjoint{T}) where {T} = CuSparseMatrixCSC{T}(x)
CuSparseMatrixCOO(x::Transpose{T}) where {T} = CuSparseMatrixCOO{T}(x)
CuSparseMatrixCOO(x::Adjoint{T}) where {T} = CuSparseMatrixCOO{T}(x)

CuSparseMatrixCSR(x::Transpose{T,<:Union{CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO}}) where {T} = CuSparseMatrixCSR(GPUArrays._sptranspose(parent(x)))
CuSparseMatrixCSC(x::Transpose{T,<:Union{CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO}}) where {T} = CuSparseMatrixCSC(GPUArrays._sptranspose(parent(x)))
CuSparseMatrixCOO(x::Transpose{T,<:Union{CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO}}) where {T} = CuSparseMatrixCOO(GPUArrays._sptranspose(parent(x)))
CuSparseMatrixCSR(x::Adjoint{T,<:Union{CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO}}) where {T} = CuSparseMatrixCSR(GPUArrays._spadjoint(parent(x)))
CuSparseMatrixCSC(x::Adjoint{T,<:Union{CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO}}) where {T} = CuSparseMatrixCSC(GPUArrays._spadjoint(parent(x)))
CuSparseMatrixCOO(x::Adjoint{T,<:Union{CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO}}) where {T} = CuSparseMatrixCOO(GPUArrays._spadjoint(parent(x)))

# fully parameterized versions, needed by e.g. `Base.to_power_type` for `A'^p` (#2255)
for SparseMatrixType in (:CuSparseMatrixCSC, :CuSparseMatrixCSR)
    @eval begin
        $SparseMatrixType{Tv, Ti}(x::Transpose{Tv,<:Union{CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO}}) where {Tv, Ti} = $SparseMatrixType{Tv, Ti}($SparseMatrixType(x))
        $SparseMatrixType{Tv, Ti}(x::Adjoint{Tv,<:Union{CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO}}) where {Tv, Ti} = $SparseMatrixType{Tv, Ti}($SparseMatrixType(x))
    end
end

# gpu to cpu
SparseArrays.SparseVector(x::CuSparseVector) = SparseVector(length(x), Array(SparseArrays.nonzeroinds(x)), Array(SparseArrays.nonzeros(x)))
SparseArrays.SparseMatrixCSC(x::CuSparseMatrixCSC) = SparseMatrixCSC(size(x)..., Array(x.colPtr), Array(SparseArrays.rowvals(x)), Array(SparseArrays.nonzeros(x)))
SparseArrays.SparseMatrixCSC(x::CuSparseMatrixCSR) = SparseMatrixCSC(CuSparseMatrixCSC(x))  # no direct conversion (gpu_CSR -> gpu_CSC -> cpu_CSC)
SparseArrays.SparseMatrixCSC(x::CuSparseMatrixBSR) = SparseMatrixCSC(CuSparseMatrixCSR(x))  # no direct conversion (gpu_BSR -> gpu_CSR -> gpu_CSC -> cpu_CSC)
SparseArrays.SparseMatrixCSC(x::CuSparseMatrixCOO) = SparseMatrixCSC(CuSparseMatrixCSC(x))  # no direct conversion (gpu_COO -> gpu_CSC -> cpu_CSC)

# GPU array adaptor, preserving the element and memory type of the target like the dense one
function Adapt.adapt_storage(::Type{A}, xs::SparseVector) where {A<:CuArray}
  T, M = CUDACore.adapt_eltype(A, xs), CUDACore.adapt_memory(A, xs)
  CuSparseVector(CuArray{Cint, 1, M}(xs.nzind), CuArray{T, 1, M}(xs.nzval), length(xs))
end
function Adapt.adapt_storage(::Type{A}, xs::SparseMatrixCSC) where {A<:CuArray}
  T, M = CUDACore.adapt_eltype(A, xs), CUDACore.adapt_memory(A, xs)
  CuSparseMatrixCSC{T}(CuArray{Cint, 1, M}(xs.colptr), CuArray{Cint, 1, M}(xs.rowval),
                       CuArray{T, 1, M}(xs.nzval), size(xs))
end

# Explicit sparse formats
Adapt.adapt_storage(::Type{<:CuSparseVector}, xs::AbstractSparseVector) = CuSparseVector(xs)
Adapt.adapt_storage(::Type{<:CuSparseMatrixCSC}, xs::AbstractSparseMatrix) = CuSparseMatrixCSC(xs)
Adapt.adapt_storage(::Type{<:CuSparseMatrixCSR}, xs::AbstractSparseMatrix) = CuSparseMatrixCSR(xs)
Adapt.adapt_storage(::Type{<:CuSparseMatrixCOO}, xs::AbstractSparseMatrix) = CuSparseMatrixCOO(xs)

## preserve type parameters
Adapt.adapt_storage(::Type{<:CuSparseVector{T}}, xs::AbstractSparseVector) where {T} = CuSparseVector{T}(xs)
Adapt.adapt_storage(::Type{<:CuSparseMatrixCSC{T}}, xs::AbstractSparseMatrix) where {T} = CuSparseMatrixCSC{T}(xs)
Adapt.adapt_storage(::Type{<:CuSparseMatrixCSR{T}}, xs::AbstractSparseMatrix) where {T} = CuSparseMatrixCSR{T}(xs)
Adapt.adapt_storage(::Type{<:CuSparseMatrixCOO{T}}, xs::AbstractSparseMatrix) where {T} = CuSparseMatrixCOO{T}(xs)
Adapt.adapt_storage(::Type{<:CuSparseVector{Tv, Ti}}, xs::AbstractSparseVector) where {Tv, Ti} = CuSparseVector{Tv, Ti}(xs)
Adapt.adapt_storage(::Type{<:CuSparseMatrixCSC{Tv, Ti}}, xs::AbstractSparseMatrix) where {Tv, Ti} = CuSparseMatrixCSC{Tv, Ti}(xs)
Adapt.adapt_storage(::Type{<:CuSparseMatrixCSR{Tv, Ti}}, xs::AbstractSparseMatrix) where {Tv, Ti} = CuSparseMatrixCSR{Tv, Ti}(xs)
Adapt.adapt_storage(::Type{<:CuSparseMatrixCOO{Tv, Ti}}, xs::AbstractSparseMatrix) where {Tv, Ti} = CuSparseMatrixCOO{Tv, Ti}(xs)

# opinionated adaptor
Adapt.adapt_storage(::CUDACore.CuArrayKernelAdaptor{M}, xs::AbstractSparseArray{Tv}) where {M, Tv} =
  adapt(CuArray{Tv, 1, M}, xs)
Adapt.adapt_storage(::CUDACore.CuArrayKernelAdaptor{M}, xs::AbstractSparseArray{<:AbstractFloat}) where {M} =
  adapt(CuArray{Float32, 1, M}, xs)
Adapt.adapt_storage(::CUDACore.CuArrayKernelAdaptor{M}, xs::AbstractSparseArray{<:Complex{<:AbstractFloat}}) where {M} =
  adapt(CuArray{ComplexF32, 1, M}, xs)
## not for Float16
Adapt.adapt_storage(::CUDACore.CuArrayKernelAdaptor{M}, xs::AbstractSparseArray{Tv}) where {M, Tv<:Union{Float16, CUDACore.BFloat16}} =
  adapt(CuArray{Tv, 1, M}, xs)

# CPU array adaptor
Adapt.adapt_storage(::Type{Array}, xs::CuSparseVector) = SparseVector(xs)
Adapt.adapt_storage(::Type{Array}, xs::CuSparseMatrixCSC) = SparseMatrixCSC(xs)


## copying between sparse GPU arrays

function Base.copyto!(dst::CuSparseMatrixCSR, src::CuSparseMatrixCSR)
    if size(dst) != size(src)
        throw(ArgumentError("Inconsistent Sparse Matrix size"))
    end
    resize!(dst.rowPtr, length(src.rowPtr))
    resize!(dst.colVal, length(src.colVal))
    resize!(nonzeros(dst), length(nonzeros(src)))
    copyto!(dst.rowPtr, src.rowPtr)
    copyto!(dst.colVal, src.colVal)
    copyto!(nonzeros(dst), nonzeros(src))
    dst.nnz = src.nnz
    dst
end

function Base.copyto!(dst::CuSparseMatrixBSR, src::CuSparseMatrixBSR)
    if size(dst) != size(src)
        throw(ArgumentError("Inconsistent Sparse Matrix size"))
    end
    resize!(dst.rowPtr, length(src.rowPtr))
    resize!(dst.colVal, length(src.colVal))
    resize!(nonzeros(dst), length(nonzeros(src)))
    copyto!(dst.rowPtr, src.rowPtr)
    copyto!(dst.colVal, src.colVal)
    copyto!(nonzeros(dst), nonzeros(src))
    dst.dir = src.dir
    dst.nnzb = src.nnzb
    dst
end

function Base.copyto!(dst::CuSparseMatrixCOO, src::CuSparseMatrixCOO)
    if size(dst) != size(src)
        throw(ArgumentError("Inconsistent Sparse Matrix size"))
    end
    resize!(dst.rowInd, length(src.rowInd))
    resize!(dst.colInd, length(src.colInd))
    resize!(nonzeros(dst), length(nonzeros(src)))
    copyto!(dst.rowInd, src.rowInd)
    copyto!(dst.colInd, src.colInd)
    copyto!(nonzeros(dst), nonzeros(src))
    dst.nnz = src.nnz
    dst
end

Base.copy(Vec::CuSparseVector) = copyto!(similar(Vec), Vec)
Base.copy(Mat::CuSparseMatrixCSC) = copyto!(similar(Mat), Mat)
Base.copy(Mat::CuSparseMatrixCSR) = copyto!(similar(Mat), Mat)
Base.copy(Mat::CuSparseMatrixBSR) = copyto!(similar(Mat), Mat)
Base.copy(Mat::CuSparseMatrixCOO) = copyto!(similar(Mat), Mat)
Base.copy(Mat::CuSparseArrayCSR) = CuSparseArrayCSR(copy(Mat.rowPtr), copy(Mat.colVal), copy(nonzeros(Mat)), size(Mat))

## copying from sparse GPU arrays to the CPU

function Base.copyto!(dst::SparseVector, src::CuSparseVector)
    if length(dst) != length(src)
        throw(ArgumentError("Inconsistent Sparse Vector size"))
    end
    resize!(nonzeroinds(dst), length(nonzeroinds(src)))
    resize!(nonzeros(dst), length(nonzeros(src)))
    copyto!(nonzeroinds(dst), nonzeroinds(src))
    copyto!(nonzeros(dst), nonzeros(src))
    dst
end

function Base.copyto!(dst::SparseMatrixCSC, src::CuSparseMatrix)
    if size(dst) != size(src)
        throw(ArgumentError("Inconsistent Sparse Matrix size"))
    end
    # converting BSR rounds the size up to whole blocks
    if src isa CuSparseMatrixBSR && any(d -> d % src.blockDim != 0, size(src))
        throw(ArgumentError("Cannot copy a BSR matrix whose size is not a multiple of its block size"))
    end
    if nnz(src) == 0
        # matrices from `similar` with dimensions don't have valid pointers to copy
        fill!(getcolptr(dst), 1)
        resize!(rowvals(dst), 0)
        resize!(nonzeros(dst), 0)
        return dst
    end
    csc = CuSparseMatrixCSC(src)
    resize!(rowvals(dst), length(rowvals(csc)))
    resize!(nonzeros(dst), length(nonzeros(csc)))
    copyto!(getcolptr(dst), getcolptr(csc))
    copyto!(rowvals(dst), rowvals(csc))
    copyto!(nonzeros(dst), nonzeros(csc))
    dst
end

# input/output

for (gpu, cpu) in [:CuSparseVector => :SparseVector]
    @eval function Base.show(io::IO, mime::MIME"text/plain", x::$gpu)
        @allowscalar @invoke show(io, mime, x::AbstractSparseVector)
    end
end

for (gpu, cpu) in [:CuSparseMatrixCSC => :SparseMatrixCSC,
                   :CuSparseMatrixCSR => :SparseMatrixCSC,
                   :CuSparseMatrixBSR => :SparseMatrixCSC,
                   :CuSparseMatrixCOO => :SparseMatrixCSC]
    @eval Base.show(io::IO, x::$gpu) =
        show(io, $cpu(x))

    @eval function Base.show(io::IO, mime::MIME"text/plain", S::$gpu)
        xnnz = nnz(S)
        m, n = size(S)
        print(io, m, "×", n, " ", typeof(S), " with ", xnnz, " stored ",
                  xnnz == 1 ? "entry" : "entries")
        if !(m == 0 || n == 0)
            println(io, ":")
            io = IOContext(io, :typeinfo => eltype(S))
            if ndims(S) == 1
                show(io, $cpu(S))
            else
                # so that we get the nice Braille pattern
                Base.print_array(io, $cpu(S))
            end
        end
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


# interop with device arrays

function GPUArrays.GPUSparseDeviceVector(iPtr::CuDeviceVector{Ti, A},
                                         nzVal::CuDeviceVector{Tv, A},
                                         len::Int,
                                         nnz::Ti) where {Ti, Tv, A}
    GPUArrays.GPUSparseDeviceVector{Tv, Ti, CuDeviceVector{Ti, A}, CuDeviceVector{Tv, A}, A}(iPtr, nzVal, len, nnz)
end

function Adapt.adapt_structure(to::CUDACore.KernelAdaptor, x::CuSparseVector)
    return GPUArrays.GPUSparseDeviceVector(
        adapt(to, x.iPtr),
        adapt(to, x.nzVal),
        length(x), x.nnz
    )
end

function GPUArrays.GPUSparseDeviceMatrixCSR(rowPtr::CuDeviceVector{Ti, A},
                                            colVal::CuDeviceVector{Ti, A},
                                            nzVal::CuDeviceVector{Tv, A},
                                            dims::NTuple{2, Int},
                                            nnz::Ti) where {Ti, Tv, A}
    GPUArrays.GPUSparseDeviceMatrixCSR{Tv, Ti, CuDeviceVector{Ti, A}, CuDeviceVector{Tv, A}, A}(rowPtr, colVal, nzVal, dims, nnz)
end

function Adapt.adapt_structure(to::CUDACore.KernelAdaptor, x::CuSparseMatrixCSR)
    return GPUArrays.GPUSparseDeviceMatrixCSR(
        adapt(to, x.rowPtr),
        adapt(to, x.colVal),
        adapt(to, x.nzVal),
        size(x), x.nnz
    )
end

function GPUArrays.GPUSparseDeviceMatrixCSC(colPtr::CuDeviceVector{Ti, A},
                                            rowVal::CuDeviceVector{Ti, A},
                                            nzVal::CuDeviceVector{Tv, A},
                                            dims::NTuple{2, Int},
                                            nnz::Ti) where {Ti, Tv, A}
    GPUArrays.GPUSparseDeviceMatrixCSC{Tv, Ti, CuDeviceVector{Ti, A}, CuDeviceVector{Tv, A}, A}(colPtr, rowVal, nzVal, dims, nnz)
end

function Adapt.adapt_structure(to::CUDACore.KernelAdaptor, x::CuSparseMatrixCSC)
    return GPUArrays.GPUSparseDeviceMatrixCSC(
        adapt(to, x.colPtr),
        adapt(to, x.rowVal),
        adapt(to, x.nzVal),
        size(x), x.nnz
    )
end

function GPUArrays.GPUSparseDeviceMatrixBSR(rowPtr::CuDeviceVector{Ti, A},
                                            colVal::CuDeviceVector{Ti, A},
                                            nzVal::CuDeviceVector{Tv, A},
                                            dims::NTuple{2, Int},
                                            blockDim::Ti,
                                            dir::Char,
                                            nnz::Ti) where {Ti, Tv, A}
    GPUArrays.GPUSparseDeviceMatrixBSR{Tv, Ti, CuDeviceVector{Ti, A}, CuDeviceVector{Tv, A}, A}(rowPtr, colVal, nzVal, dims, blockDim, dir, nnz)
end

function Adapt.adapt_structure(to::CUDACore.KernelAdaptor, x::CuSparseMatrixBSR)
    return GPUArrays.GPUSparseDeviceMatrixBSR(
        adapt(to, x.rowPtr),
        adapt(to, x.colVal),
        adapt(to, x.nzVal),
        size(x), x.blockDim,
        x.dir, x.nnzb
    )
end

function GPUArrays.GPUSparseDeviceMatrixCOO(rowInd::CuDeviceVector{Ti, A},
                                            colInd::CuDeviceVector{Ti, A},
                                            nzVal::CuDeviceVector{Tv, A},
                                            dims::NTuple{2, Int},
                                            nnz::Ti) where {Ti, Tv, A}
    GPUArrays.GPUSparseDeviceMatrixCOO{Tv, Ti, CuDeviceVector{Ti, A}, CuDeviceVector{Tv, A}, A}(rowInd, colInd, nzVal, dims, nnz)
end

function Adapt.adapt_structure(to::CUDACore.KernelAdaptor, x::CuSparseMatrixCOO)
    return GPUArrays.GPUSparseDeviceMatrixCOO(
        adapt(to, x.rowInd),
        adapt(to, x.colInd),
        adapt(to, x.nzVal),
        size(x), x.nnz
    )
end

function Adapt.adapt_structure(to::CUDACore.KernelAdaptor, x::CuSparseArrayCSR)
    return GPUArrays.GPUSparseDeviceArrayCSR(
        adapt(to, x.rowPtr),
        adapt(to, x.colVal),
        adapt(to, x.nzVal),
        size(x), x.nnz
    )
end
