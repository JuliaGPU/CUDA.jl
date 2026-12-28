# GPUArrays checks dimensions and unwraps operands before calling these hooks. They use its
# portable product kernels for what the installed version of cuSPARSE doesn't support.

# element types accepted by cuSPARSE's generic SpMV/SpMM API (`mv!`, `mm!`, `bmm!`).
# half-precision types are not in `BlasFloat` because CPU BLAS doesn't support them;
# cuSPARSE handles them by accumulating in Float32/ComplexF32 (see `mv!` in generic.jl).
const SpMatMulFloat = Union{Float16, ComplexF16, BlasFloat}

const SpIndex = Union{Int32, Int64}

const CuVendorMatrix{Tv} = Union{CuSparseMatrixCSR{Tv,<:SpIndex},CuSparseMatrixCSC{Tv,<:SpIndex},
                                 CuSparseMatrixCOO{Tv,<:SpIndex}}

# cuSPARSE doesn't support symmetric or Hermitian matrices directly. Before version 12, it doesn't
# support adjoints of complex CSC matrices either.
supported_op(tA, A) = tA in ('N', 'T', 'C') &&
    !(tA == 'C' && A isa CuSparseMatrixCSC && eltype(A) <: Complex && version() < v"12.0")


## products

function GPUArrays.sparse_mv!(tA, α::Union{Bool,T}, A::CuVendorMatrix{T}, x::DenseCuVector{T},
                              β::Union{Bool,T}, y::DenseCuVector{T}) where {T<:SpMatMulFloat}
    # before version 12.6, cuSPARSE rounds intermediate sums to half precision
    accurate = !(T <: Union{Float16, ComplexF16}) || version() >= v"12.6"
    supported_op(tA, A) && accurate ||
        return GPUArrays.generic_spmv!(y, tA, A, x, α, β)
    mv!(tA, α, A, x, β, y)
end

function GPUArrays.sparse_mv!(tA, α::Union{Bool,T}, A::DenseCuMatrix{T}, x::CuSparseVector{T,Cint},
                              β::Union{Bool,T}, y::DenseCuVector{T}) where {T<:BlasFloat}
    # gemvi cannot conjugate complex entries.
    tA == 'N' || tA == 'T' || (tA == 'C' && T <: Real) ||
        return GPUArrays.generic_spmm!(y, tA, 'N', A, GPUSparseMatrixCSC(x), α, β)
    gemvi!(tA, α, A, x, β, y)
end

function GPUArrays.sparse_mm!(tA, tB, α::Union{Bool,T}, A::CuVendorMatrix{T}, B::DenseCuMatrix{T},
                              β::Union{Bool,T}, C::DenseCuMatrix{T}) where {T<:SpMatMulFloat}
    supported_op(tA, A) && supported_spmm(A, tA, false) &&
        (version() >= v"11" || tB == 'N' || A isa CuSparseMatrixCOO) ||
        return GPUArrays.generic_spmm!(C, tA, tB, A, B, α, β)
    mm!(tA, tB, α, A, B, β, C)
end

# Compute D * S as transpose(transpose(S) * transpose(D)), using row-major dense matrices.
function GPUArrays.sparse_mm!(tA, tB, α::Union{Bool,T}, A::DenseCuMatrix{T}, B::CuVendorMatrix{T},
                              β::Union{Bool,T}, C::DenseCuMatrix{T}) where {T<:SpMatMulFloat}
    supported_op(tB, B) && supported_spmm(B, tB, true) && version() >= v"12.0" ||
        return GPUArrays.generic_spmm!(C, tA, tB, A, B, α, β)
    mm!(tA, tB, α, A, B, β, C)
end

# Half-precision SpMM requires a real, untransposed CSR or COO matrix on the left. For D * S,
# this applies to the transpose of S.
supported_spmm(S, t, right::Bool) = true
supported_spmm(S::CuVendorMatrix{ComplexF16}, t, right::Bool) = false
supported_spmm(S::CuVendorMatrix{Float16}, t, right::Bool) =
    S isa CuSparseMatrixCOO ? (t == 'N') != right :
                              t == 'N' && S isa (right ? CuSparseMatrixCSC : CuSparseMatrixCSR)

for S in (:CuSparseMatrixCSR, :CuSparseMatrixCSC)
    @eval function GPUArrays.sparse_gemm(A::$S{T,Cint}, B::$S{T,Cint}) where {T<:BlasFloat}
        version() >= v"11" || return GPUArrays.generic_spgemm(A, B)
        gemm('N', 'N', one(T), A, B)
    end
end
GPUArrays.sparse_gemm(A::CuSparseMatrixCOO{T,Cint}, B::CuSparseMatrixCOO{T,Cint}) where {T<:BlasFloat} =
    CuSparseMatrixCOO(GPUArrays.sparse_gemm(CuSparseMatrixCSR(A), CuSparseMatrixCSR(B)))

check_dot_dims(x, y) = length(x) == length(y) ||
    throw(DimensionMismatch("x has length $(length(x)), y has length $(length(y))"))
LinearAlgebra.dot(x::CuSparseVector{T,<:SpIndex}, y::DenseCuVector{T}) where {T <: BlasFloat} =
    (check_dot_dims(x, y); vv!(T <: Real ? 'N' : 'C', x, y))
LinearAlgebra.dot(x::DenseCuVector{T}, y::CuSparseVector{T,<:SpIndex}) where {T <: BlasFloat} = conj(dot(y, x))


## triangular solves

function GPUArrays.sparse_sv!(uplo, tA, diag, A::CuVendorMatrix{T}, x::DenseCuVector{T},
                              y::DenseCuVector{T}) where {T<:BlasFloat}
    sv!(tA, uplo, diag, one(T), A, x, y)
end
function GPUArrays.sparse_sm!(uplo, tA, diag, A::CuVendorMatrix{T}, X::DenseCuMatrix{T},
                              Y::DenseCuMatrix{T}) where {T<:BlasFloat}
    sm!(tA, 'N', uplo, diag, one(T), A, X, Y)
end


## BSR matrices

# Convert BSR to CSR when cuSPARSE can't compute the product directly.
function GPUArrays.sparse_mv!(tA, α, A::CuSparseMatrixBSR, x::GPUArrays.AnyGPUVector, β, y)
    T = eltype(y)
    if tA in ('N', 'T', 'C') && T <: BlasFloat && eltype(A) === eltype(x) === T &&
       α isa Union{Bool,T} && β isa Union{Bool,T} && x isa DenseCuVector && y isa DenseCuVector &&
       (tA == 'N' || version() >= v"12.6.3")
        mv!(tA, α, A, x, β, y)
    else
        GPUArrays.sparse_mv!(tA, α, CuSparseMatrixCSR(A), x, β, y)
    end
end
function GPUArrays.sparse_mm!(tA, tB, α, A::CuSparseMatrixBSR, B, β, C)
    T = eltype(C)
    if tA in ('N', 'T', 'C') && T <: BlasFloat && eltype(A) === eltype(B) === T &&
       α isa Union{Bool,T} && β isa Union{Bool,T} && B isa DenseCuMatrix && C isa DenseCuMatrix &&
       version() >= v"12.5.1"
        mm!(tA, tB, α, cint_view(A), B, β, C)
    else
        GPUArrays.sparse_mm!(tA, tB, α, CuSparseMatrixCSR(A), B, β, C)
    end
end
GPUArrays.sparse_mm!(tA, tB, α, A, B::CuSparseMatrixBSR, β, C) =
    GPUArrays.sparse_mm!(tA, tB, α, A, CuSparseMatrixCSR(B), β, C)

function GPUArrays.sparse_sv!(uplo, tA, diag, A::CuSparseMatrixBSR{T}, x::DenseCuVector{T},
                              y::DenseCuVector{T}) where {T<:BlasFloat}
    sv2!(tA, uplo, diag, one(T), A, x === y ? y : copyto!(y, x))
end
function GPUArrays.sparse_sm!(uplo, tA, diag, A::CuSparseMatrixBSR{T}, X::DenseCuMatrix{T},
                              Y::DenseCuMatrix{T}) where {T<:BlasFloat}
    sm2!(tA, 'N', uplo, diag, one(T), A, X === Y ? Y : copyto!(Y, X))
end

for op in (:+, :-)
    @eval begin
        Base.$op(A::CuSparseMatrixBSR, B::GPUArrays.GPUSparseMatrix) = $op(CuSparseMatrixCSR(A), B)
        Base.$op(A::GPUArrays.GPUSparseMatrix, B::CuSparseMatrixBSR) = $op(A, CuSparseMatrixCSR(B))
        Base.$op(A::CuSparseMatrixBSR, B::CuSparseMatrixBSR) = $op(CuSparseMatrixCSR(A), CuSparseMatrixCSR(B))
    end
end

LinearAlgebra.istriu(A::CuSparseMatrixBSR, k::Integer=0) = istriu(CuSparseMatrixCSR(A), k)
LinearAlgebra.istril(A::CuSparseMatrixBSR, k::Integer=0) = istril(CuSparseMatrixCSR(A), k)

# `one` and `oneunit`, like SparseArrays does for SparseMatrixCSC
function Base._one(unit::Tv, A::CuSparseMatrixBSR{<:Any,Ti}) where {Tv,Ti}
    size(A, 1) == size(A, 2) || throw(DimensionMismatch("multiplicative identity only defined for square matrices"))
    n = size(A, 1)
    b = Int(A.blockDim)
    mb = cld(n, b)

    # a diagonal block for every block row
    rowPtr = CuVector{Ti}(1:mb+1)
    colVal = CuVector{Ti}(1:mb)

    # the blocks themselves are diagonal, so their layout doesn't depend on `A.dir`
    nzVal = CUDACore.zeros(Tv, b*b*mb)
    diag = view(reshape(nzVal, b*b, mb), 1:b+1:b*b, :)
    diag .= unit
    # when `n` isn't a multiple of the block size, the last block extends past the matrix
    pad = mb*b - n
    pad > 0 && (diag[end-pad+1:end, end] .= zero(Tv))

    CuSparseMatrixBSR{Tv,Ti}(rowPtr, colVal, nzVal, size(A), b, A.dir, mb)
end
