# implementation of LinearAlgebra interfaces

using LinearAlgebra
using LinearAlgebra: BlasComplex, BlasFloat, BlasReal, checksquare
using cuBLAS: CublasFloat

function copy_cublasfloat(As...)
    eltypes = eltype.(As)
    promoted_eltype = reduce(promote_type, eltypes)
    cublasfloat = promote_type(Float32, promoted_eltype)
    if !(cublasfloat <: CublasFloat)
        throw(ArgumentError("cannot promote eltypes $eltypes to a CUBLAS float type"))
    end
    out = _copywitheltype(cublasfloat, As...)
    length(out) == 1 && return first(out)
    return out
end

_copywitheltype(::Type{T}, As...) where {T} = map(A -> copyto!(similar(A, T), A), As)

# matrix division

const CuMatOrAdj{T} = Union{CuMatrix{T},
                            LinearAlgebra.Adjoint{T, <:CuMatrix{T}},
                            LinearAlgebra.Transpose{T, <:CuMatrix{T}}}
const CuOrAdj{T} = Union{CuVecOrMat{T},
                         LinearAlgebra.Adjoint{T, <:CuVecOrMat{T}},
                         LinearAlgebra.Transpose{T, <:CuVecOrMat{T}}}

function Base.:\(_A::CuMatOrAdj, _B::CuOrAdj)
    A, B = copy_cublasfloat(_A, _B)
    T = eltype(A)
    n,m = size(A)
    if n < m
        # LQ decomposition
        At = CuMatrix(A')
        F, tau = geqrf!(At)  # A = RᴴQᴴ
        if B isa CuVector{T}
            cuBLAS.trsv!('U', 'C', 'N', view(F,1:n,1:n), B)
            X = CUDACore.zeros(T, m)
            view(X, 1:n) .= B
        else
            cuBLAS.trsm!('L', 'U', 'C', 'N', one(T), view(F,1:n,1:n), B)
            p = size(B, 2)
            X = CUDACore.zeros(T, m, p)
            view(X, 1:n, :) .= B
        end
        ormqr!('L', 'N', F, tau, X)
    elseif n == m
        # LU decomposition with partial pivoting
        F, p, info = getrf!(A)  # PA = LU
        LinearAlgebra.checknonsingular(info)
        X = getrs!('N', F, p, B)
    else
        # QR decomposition
        F, tau = geqrf!(A)  # A = QR
        ormqr!('L', 'C', F, tau, B)
        if B isa CuVector{T}
            X = B[1:m]
            cuBLAS.trsv!('U', 'N', 'N', view(F,1:m,1:m), X)
        else
            X = B[1:m,:]
            cuBLAS.trsm!('L', 'U', 'N', 'N', one(T), view(F,1:m,1:m), X)
        end
    end
    return X
end

function Base.:\(_A::Symmetric{<:Any,<:CuMatOrAdj}, _B::CuOrAdj)
    uplo = _A.uplo
    A, B = copy_cublasfloat(_A.data, _B)

    # LDLᴴ decomposition with partial pivoting
    factors, ipiv, info = sytrf!(uplo, A)
    check_sytrf_nonsingular(uplo, factors, ipiv)
    ipiv = CuVector{Int64}(ipiv)
    X = sytrs!(uplo, factors, ipiv, B)
    return X
end

# cuSOLVER's sytrf does not report every exactly-zero pivot in `info` (a zero at index 1
# goes unreported, as does one at index 64 of a lower factorization), so look for one in
# the factorization itself. Bunch-Kaufman's 2×2 blocks (negative `ipiv`) are never
# singular, so a zero 1×1 pivot is the only way the factorization can fail.
function check_sytrf_nonsingular(uplo, factors, ipiv)
    singular = iszero.(view(factors, diagind(factors))) .& (ipiv .> 0)
    # report the pivot LAPACK would: the first one the factorization reaches
    i = uplo == 'U' ? findlast(singular) : findfirst(singular)
    i === nothing || throw(SingularException(i))
    return
end

# patch JuliaLang/julia#40899 to create a CuArray
# (see https://github.com/JuliaLang/julia/pull/41331#issuecomment-868374522)
_zeros(::Type{T}, b::AbstractVector, n::Integer) where {T} = CUDACore.zeros(T, max(length(b), n))
_zeros(::Type{T}, B::AbstractMatrix, n::Integer) where {T} = CUDACore.zeros(T, max(size(B, 1), n), size(B, 2))
function Base.:\(F::Union{LinearAlgebra.LAPACKFactorizations{<:Any,<:CuArray},
                          LinearAlgebra.AdjointFactorization{<:Any,<:LinearAlgebra.LAPACKFactorizations{<:Any,<:CuArray}},
                          LinearAlgebra.TransposeFactorization{<:Any,<:LU{<:Any,<:CuArray}}},
                 B::AbstractVecOrMat)
    m, n = size(F)
    if m != size(B, 1)
        throw(DimensionMismatch("arguments must have the same number of rows"))
    end

    TFB = typeof(oneunit(eltype(B)) / oneunit(eltype(F)))
    FF = Factorization{TFB}(F)

    # For wide problem we (often) compute a minimum norm solution. The solution
    # is larger than the right hand side so we use size(F, 2).
    BB = _zeros(TFB, B, n)

    if n > size(B, 1)
        # Underdetermined
        copyto!(view(BB, 1:m, :), B)
    else
        copyto!(BB, B)
    end

    ldiv!(FF, BB)

    # For tall problems, we compute a least squares solution so only part
    # of the rhs should be returned from \ while ldiv! uses (and returns)
    # the complete rhs
    return LinearAlgebra._cut_B(BB, 1:n)
end

# make copyto! for Hermitian and Symmetric dispatch to the Base implementation
# instead of being overridden by GPUArrays' dense copy (because of AnyGPUArray)
Base.copyto!(dst::Symmetric{<:Any,<:CuMatrix}, src::Symmetric{<:Any,<:CuMatrix}) =
    @invoke copyto!(dst::Symmetric, src::Symmetric)
Base.copyto!(dst::Hermitian{<:Any,<:CuMatrix}, src::Hermitian{<:Any,<:CuMatrix}) =
    @invoke copyto!(dst::Hermitian, src::Hermitian)

# eigen

function LinearAlgebra.eigen(A::Symmetric{T,<:CuMatrix}) where {T<:BlasReal}
    A2 = copy(A.data)
    return Eigen(syevd!('V', A.uplo, A2)...)
end
function LinearAlgebra.eigen(A::Hermitian{T,<:CuMatrix}) where {T<:BlasComplex}
    A2 = copy(A.data)
    return Eigen(syevd!('V', A.uplo, A2)...)
end
function LinearAlgebra.eigen(A::Hermitian{T,<:CuMatrix}) where {T<:BlasReal}
    return eigen(Symmetric(A))
end

function LinearAlgebra.eigen(A::CuMatrix{T}) where {T<:BlasReal}
    A2 = copy(A)
    if issymmetric(A)
        return Eigen(syevd!('V', 'U', A2)...)
    else
        W, _, VR = geev!(A2)
        return Eigen(W, VR)
    end
end
function LinearAlgebra.eigen(A::CuMatrix{T}) where {T<:BlasComplex}
    A2 = copy(A)
    if ishermitian(A)
        return Eigen(syevd!('V', 'U', A2)...)
    else
        r = geev!('N', 'V', A2)
        return Eigen(r[1], r[3])
    end
end

# eigvals

function LinearAlgebra.eigvals(A::Symmetric{T, <:CuMatrix}) where {T <: BlasReal}
    A2 = copy(A.data)
    return syevd!('N', A.uplo, A2)
end
function LinearAlgebra.eigvals(A::Hermitian{T, <:CuMatrix}) where {T <: BlasComplex}
    A2 = copy(A.data)
    return syevd!('N', A.uplo, A2)
end
function LinearAlgebra.eigvals(A::Hermitian{T, <:CuMatrix}) where {T <: BlasReal}
    return eigvals(Symmetric(A))
end

function LinearAlgebra.eigvals(A::CuMatrix{T}) where {T <: BlasReal}
    A2 = copy(A)
    if issymmetric(A)
        return syevd!('N', 'U', A2)
    else
        return geev!('N', 'N', A2)[1]
    end
end
function LinearAlgebra.eigvals(A::CuMatrix{T}) where {T <: BlasComplex}
    A2 = copy(A)
    if ishermitian(A)
        return syevd!('N', 'U', A2)
    else
        return geev!('N', 'N', A2)[1]
    end
end

# eigvecs

function LinearAlgebra.eigvecs(A::Symmetric{T, <:CuMatrix}) where {T <: BlasReal}
    E = eigen(A)
    return E.vectors
end
function LinearAlgebra.eigvecs(A::Hermitian{T, <:CuMatrix}) where {T <: BlasComplex}
    E = eigen(A)
    return E.vectors
end
function LinearAlgebra.eigvecs(A::Hermitian{T, <:CuMatrix}) where {T <: BlasReal}
    return eigvecs(Symmetric(A))
end

function LinearAlgebra.eigvecs(A::CuMatrix{T}) where {T <: BlasReal}
    E = eigen(A)
    return E.vectors
end
function LinearAlgebra.eigvecs(A::CuMatrix{T}) where {T <: BlasComplex}
    E = eigen(A)
    return E.vectors
end

# matrix functions
for func in (:(Base.exp), :(Base.cos), :(Base.sin), :(Base.tan), :(Base.cosh), :(Base.sinh), :(Base.tanh), :(Base.atan), :(Base.asinh), :(Base.atanh), :(Base.cbrt))
    @eval begin
        function ($func)(A::Symmetric{T, <:StridedCuMatrix}) where {T<:BlasReal}
            F = eigen(A)
            return Symmetric((F.vectors * Diagonal(($func).(F.values))) * F.vectors')
        end
        function ($func)(A::Hermitian{T, <:StridedCuMatrix}) where {T<:BlasReal}
            F = eigen(A)
            return Hermitian((F.vectors * Diagonal(($func).(F.values))) * F.vectors')
        end
        function ($func)(A::Hermitian{<:Complex, <:StridedCuMatrix})
            F = eigen(A)
            retmat = (F.vectors * Diagonal(($func).(F.values))) * F.vectors'
            @static if VERSION >= v"1.11"
                d_ixs = diagind(retmat, IndexStyle(retmat))
            else
                d_ixs = diagind(retmat)
            end
            @. retmat[d_ixs] = real(retmat[d_ixs])
            return Hermitian(retmat)
        end
    end
end

for wrap_T in (:Hermitian, :Symmetric)
    @eval begin
        function Base.log(A::$wrap_T{T, <:StridedCuMatrix}) where {T<:BlasReal}
            F = eigen(A)
            if all(λ -> λ ≥ 0, F.values)
                retmat = (F.vectors * Diagonal(log.(F.values))) * F.vectors'
                return $wrap_T(retmat)
            else
                return (F.vectors * Diagonal(log.(complex.(F.values)))) * F.vectors'
            end
        end
    end
end
function Base.log(A::Hermitian{T, <:StridedCuMatrix{T}}) where {T<:Complex}
    F = eigen(A)
    if all(λ -> λ ≥ 0, F.values)
        retmat = (F.vectors * Diagonal(log.(F.values))) * F.vectors'
        return Hermitian(retmat)
    else
        return (F.vectors * Diagonal(log.(complex.(F.values)))) * F.vectors'
    end
end

# factorizations

using LinearAlgebra: Factorization, AbstractQ, QRCompactWY, QRCompactWYQ, QRPackedQ

## QR

LinearAlgebra.qr!(A::CuMatrix{T}) where {T<:CublasFloat} = QR(geqrf!(A)...)

# promote to an eltype cuSOLVER supports while making the copy, rather than to the
# (often Float64) eltype LinearAlgebra would pick
LinearAlgebra.qr(A::StridedCuMatrix) = qr!(copy_cublasfloat(A))
LinearAlgebra.qr(A::StridedCuMatrix, pivot::Union{NoPivot,ColumnNorm}; kwargs...) =
    qr!(copy_cublasfloat(A), pivot; kwargs...)

# conversions
CUDACore.CuMatrix(F::Union{QR,QRCompactWY}) = CuArray(AbstractArray(F))
CUDACore.CuArray(F::Union{QR,QRCompactWY}) = CuMatrix(F)
CUDACore.CuMatrix(F::QRPivoted) = CuArray(AbstractArray(F))
CUDACore.CuArray(F::QRPivoted) = CuMatrix(F)

# like LinearAlgebra, `B` has `max(m, n)` rows: the right-hand side in the first `m`,
# and the solution in the first `n` on return
function LinearAlgebra.ldiv!(F::QR{T,<:CuMatrix,<:CuVector}, B::CuMatrix{T}) where {T<:BlasFloat}
    m, n = size(F)
    size(B, 1) == max(m, n) ||
        throw(DimensionMismatch("right-hand side has $(size(B, 1)) rows, but should have $(max(m, n))"))
    ormqr!('L', 'C', F.factors, F.τ, view(B, 1:m, :))
    if m >= n
        # least-squares solution
        cuBLAS.trsm!('L', 'U', 'N', 'N', one(T), view(F.factors, 1:n, 1:n), view(B, 1:n, :))
    else
        # minimum-norm solution, assuming full row rank: with the QR of R', Z T,
        # A = Q T' Z', so x = Z [T' \ Q'b; 0]
        Rt, τ = geqrf!(copy(F.R'))
        cuBLAS.trsm!('L', 'U', 'C', 'N', one(T), view(Rt, 1:m, 1:m), view(B, 1:m, :))
        B[m+1:n, :] .= zero(T)
        ormqr!('L', 'N', Rt, τ, B)
        unsafe_free!(Rt)
        unsafe_free!(τ)
    end
    return B
end
function LinearAlgebra.ldiv!(F::QR{T,<:CuMatrix,<:CuVector}, b::CuVector{T}) where {T<:BlasFloat}
    ldiv!(F, reshape(b, length(b), 1))
    return b
end
# other element types (e.g. a real factorization and a complex right-hand side, or the host
# `τ` of a factorization converted by `F \ b`): solve in the promoted element type
function LinearAlgebra.ldiv!(F::QR{<:Any,<:CuMatrix}, B::CuVecOrMat)
    T = promote_type(eltype(F), eltype(B))
    T <: BlasFloat || throw(ArgumentError("cannot solve with a QR factorization of element type $(eltype(F)) and a right-hand side of $(eltype(B))"))
    B′ = reshape(B, size(B, 1), size(B, 2))
    X = ldiv!(QR(CuMatrix{T}(F.factors), CuVector{T}(F.τ)), CuMatrix{T}(B′))
    n = size(F, 2)
    view(B′, 1:n, :) .= view(X, 1:n, :)
    unsafe_free!(X)
    return B
end

# AbstractQ's `size` is the size of the full matrix,
# while `Matrix(Q)` only gives the compact Q.
# See JuliaLang/julia#26591 and JuliaGPU/CUDA.jl#969.
CUDACore.CuArray(Q::AbstractQ) = CuMatrix(Q)
CUDACore.CuArray{T}(Q::AbstractQ) where {T} = CuMatrix{T}(Q)
CUDACore.CuMatrix(Q::AbstractQ{T}) where {T} = CuMatrix{T}(Q)
# Generate the compact Q directly. Applying the reflectors to an identity matrix
# with `ormqr` can overflow cuSOLVER's 32-bit workspace size for tall matrices (#3234).
function CUDACore.CuMatrix{T}(Q::QRPackedQ{S,<:CuArray,<:CuArray}) where {T,S}
    factors = Q.factors
    k = min(size(factors)...)
    Qk = orgqr!(factors[:, 1:k], Q.τ)
    T === S ? Qk : CuMatrix{T}(Qk)
end
CUDACore.CuMatrix{T}(Q::QRPackedQ{S}) where {T,S} =
    CuMatrix{T}(lmul!(Q, CuMatrix{S}(I, size(Q, 1), min(size(Q.factors)...))))
CUDACore.CuMatrix{T, B}(Q::QRPackedQ{S}) where {T, B, S} = CuMatrix{T}(Q)
CUDACore.CuMatrix{T}(Q::QRCompactWYQ) where {T} = error("QRCompactWY format is not supported")
# avoid the CPU array in the above mul!
Base.Matrix{T}(Q::QRPackedQ{S,<:CuArray,<:CuArray}) where {T,S} = Array(CuMatrix{T}(Q))
Base.Matrix{T}(Q::QRCompactWYQ{S,<:CuArray,<:CuArray}) where {T,S} = Array(CuMatrix{T}(Q))

function Base.getindex(Q::QRPackedQ{<:Any, <:CuArray}, ::Colon, j::Int)
    y = CUDACore.zeros(eltype(Q), size(Q, 2))
    y[j] = 1
    lmul!(Q, y)
end

# multiplication by Q
LinearAlgebra.lmul!(A::QRPackedQ{T,<:CuArray,<:CuArray},
                    B::CuVecOrMat{T}) where {T<:BlasFloat} =
    ormqr!('L', 'N', A.factors, A.τ, B)
LinearAlgebra.lmul!(adjA::Adjoint{T,<:QRPackedQ{T,<:CuArray,<:CuArray}},
                    B::CuVecOrMat{T}) where {T<:BlasReal} =
    ormqr!('L', 'T', parent(adjA).factors, parent(adjA).τ, B)
LinearAlgebra.lmul!(adjA::Adjoint{T,<:QRPackedQ{T,<:CuArray,<:CuArray}},
                    B::CuVecOrMat{T}) where {T<:BlasComplex} =
    ormqr!('L', 'C', parent(adjA).factors, parent(adjA).τ, B)
LinearAlgebra.lmul!(trA::Transpose{T,<:QRPackedQ{T,<:CuArray,<:CuArray}},
                    B::CuVecOrMat{T}) where {T<:BlasFloat} =
    ormqr!('L', 'T', parent(trA).factors, parent(trA).τ, B)

LinearAlgebra.rmul!(A::CuVecOrMat{T},
                    B::QRPackedQ{T,<:CuArray,<:CuArray}) where {T<:BlasFloat} =
    ormqr!('R', 'N', B.factors, B.τ, A)
LinearAlgebra.rmul!(A::CuVecOrMat{T},
                    adjB::Adjoint{<:Any,<:QRPackedQ{T,<:CuArray,<:CuArray}}) where {T<:BlasReal} =
    ormqr!('R', 'T', parent(adjB).factors, parent(adjB).τ, A)
LinearAlgebra.rmul!(A::CuVecOrMat{T},
                    adjB::Adjoint{<:Any,<:QRPackedQ{T,<:CuArray,<:CuArray}}) where {T<:BlasComplex} =
    ormqr!('R', 'C', parent(adjB).factors, parent(adjB).τ, A)
LinearAlgebra.rmul!(A::CuVecOrMat{T},
                    trA::Transpose{<:Any,<:QRPackedQ{T,<:CuArray,<:CuArray}}) where {T<:BlasFloat} =
    ormqr!('R', 'T', parent(trA).factors, parent(trA).τ, A)


## SVD

@public QRAlgorithm, JacobiAlgorithm, ApproximateAlgorithm, CuSVDBatched

abstract type SVDAlgorithm end

"""
    QRAlgorithm()
    JacobiAlgorithm()
    ApproximateAlgorithm()

Algorithms for `svd(A; alg)`, `svd!(A; alg)`, `svdvals(A; alg)` and `svdvals!(A; alg)` with a
`CuMatrix` or a 3-D `CuArray` holding a batch of matrices:

- `QRAlgorithm()`, the default for a matrix, uses QR iteration ([`gesvd!`](@ref)). It
  does not support batches.
- `JacobiAlgorithm()`, the default for a batch, uses the one-sided Jacobi method
  ([`gesvdj!`](@ref) and, for a batch, [`gesvdjBatched!`](@ref)). Matrices too large for
  `gesvdj!` use `gesvd!` instead.
- `ApproximateAlgorithm()` uses [`gesvdaStridedBatched!`](@ref) and only supports batches.

For a single matrix, QR iteration is faster than cuSOLVER's Jacobi method in double
precision, and its singular vectors are closer to orthonormal in every precision. In single
precision, the Jacobi method can be faster at computing singular vectors, mainly of tall or
wide matrices. On some graded matrices, whose columns differ in scale by orders of
magnitude, it also determines the smallest singular values to a higher relative accuracy.

For a batch, the result is a [`CuSVDBatched`](@ref).
"""
struct QRAlgorithm <: SVDAlgorithm end
@doc (@doc QRAlgorithm) struct JacobiAlgorithm <: SVDAlgorithm end
@doc (@doc QRAlgorithm) struct ApproximateAlgorithm <: SVDAlgorithm end

const CuMatOrBatched{T} = Union{CuMatrix{T}, CuArray{T,3}} where T

default_svd_algorithm(::CuMatrix) = QRAlgorithm()
default_svd_algorithm(::CuArray{<:Any,3}) = JacobiAlgorithm()

LinearAlgebra.svd!(A::CuMatOrBatched{T}; full::Bool=false,
                   alg::SVDAlgorithm=default_svd_algorithm(A)) where {T} =
    svd_with!(A, full, alg)
LinearAlgebra.svd(A::CuMatOrBatched; full=false, alg::SVDAlgorithm=default_svd_algorithm(A)) =
    svd_with!(copy_cublasfloat(A), full, alg)

svd_with!(A::CuMatOrBatched, full::Bool, alg::SVDAlgorithm) =
    throw(ArgumentError("Unsupported value for `alg` keyword."))

# gesvd requires m ≥ n, so decompose Aᴴ = V S Uᴴ when A is wide
function svd_with!(A::CuMatrix{T}, full::Bool, alg::QRAlgorithm) where T
    job = full ? 'A' : 'S'
    if size(A, 1) >= size(A, 2)
        U, S, Vt = gesvd!(job, job, A)
    else
        Ah = copy(A')
        U2, S, Vt2 = gesvd!(job, job, Ah)
        unsafe_free!(Ah)
        U = copy(Vt2')
        unsafe_free!(Vt2)
        Vt = copy(U2')
        unsafe_free!(U2)
    end
    return SVD(U, S, Vt)
end

# gesvdj is only available in the 32-bit API, whose workspace size overflows for large
# matrices; use the QR algorithm of the 64-bit API for those
function svd_with!(A::CuMatrix{T}, full::Bool, alg::JacobiAlgorithm) where T
    gesvdj_fits('V', !full, A) || return svd_with!(A, full, QRAlgorithm())
    U, S, V = gesvdj!('V', !full, A)
    return SVD(U, S, V')
end

function svd_with!(A::CuArray{T,3}, full::Bool, alg::JacobiAlgorithm) where T
    U, S, V = gesvdjBatched!('V', A)
    return CuSVDBatched(U, S, V)
end

function svd_with!(A::CuArray{T,3}, full::Bool, alg::ApproximateAlgorithm; rank::Int=min(size(A,1), size(A,2))) where T
    U, S, V = gesvdaStridedBatched!('V', A; rank=rank)
    return CuSVDBatched(U, S, V)
end

"""
    CuSVDBatched

The singular value decompositions of a batch of matrices, returned by `svd(A)` for a 3-D
`CuArray` `A`. The fields `U` and `V` are 3-D arrays and `S` is a matrix, holding the
factors of each matrix `A[:, :, i]` in `U[:, :, i]`, `S[:, i]` and `V[:, :, i]`. Destructures
into `U, S, V`.
"""
struct CuSVDBatched{T,Tr,A<:AbstractArray{T,3}} <: LinearAlgebra.Factorization{T}
    U::CuArray{T,3}
    S::CuMatrix{Tr}
    V::A
end

# iteration for destructuring into components
Base.iterate(S::CuSVDBatched) = (S.U, Val(:S))
Base.iterate(S::CuSVDBatched, ::Val{:S}) = (S.S, Val(:V))
Base.iterate(S::CuSVDBatched, ::Val{:V}) = (S.V, Val(:done))
Base.iterate(S::CuSVDBatched, ::Val{:done}) = nothing

LinearAlgebra.svdvals!(A::CuMatOrBatched{T}; alg::SVDAlgorithm=default_svd_algorithm(A)) where {T} =
    svdvals_with!(A, alg)
LinearAlgebra.svdvals(A::CuMatOrBatched; alg::SVDAlgorithm=default_svd_algorithm(A)) =
    svdvals_with!(copy_cublasfloat(A), alg)

svdvals_with!(A::CuMatOrBatched{T}, alg::SVDAlgorithm) where T =
    throw(ArgumentError("Unsupported value for `alg` keyword."))
function svdvals_with!(A::CuMatrix{T}, alg::QRAlgorithm) where T
    size(A, 1) >= size(A, 2) && return gesvd!('N', 'N', A)[2]
    Ah = copy(A')
    S = gesvd!('N', 'N', Ah)[2]
    unsafe_free!(Ah)
    return S
end
svdvals_with!(A::CuMatrix{T}, alg::JacobiAlgorithm) where T =
    gesvdj_fits('N', true, A) ? gesvdj!('N', true, A)[2] : svdvals_with!(A, QRAlgorithm())
svdvals_with!(A::CuArray{T,3}, alg::JacobiAlgorithm) where T = gesvdjBatched!('N', A::CuArray{T,3})[2]
svdvals_with!(A::CuArray{T,3}, alg::ApproximateAlgorithm; rank=min(size(A,1), size(A,2))) where T = gesvdaStridedBatched!('N', A::CuArray{T,3}; rank=rank)[2]

# like LinearAlgebra, derive the SVD of a Hermitian matrix from its eigendecomposition,
# but without the scalar indexing of the generic implementation
const CuHermOrSym{T} = Union{Symmetric{T,<:CuMatrix{T}}, Hermitian{T,<:CuMatrix{T}},
                             Hermitian{Complex{T},<:CuMatrix{Complex{T}}}} where {T<:BlasReal}

function LinearAlgebra.svd(A::CuHermOrSym; full::Bool=false)
    vals, vecs = eigen(A)
    p = sortperm(abs.(vals); rev=true)
    vals = vals[p]
    U = vecs[:, p]
    # move the sign of negative eigenvalues to the right-singular vectors
    signs = ifelse.(vals .< 0, -one(eltype(vals)), one(eltype(vals)))
    Vt = U' .* signs
    return SVD(U, abs.(vals), Vt)
end

LinearAlgebra.svdvals(A::CuHermOrSym) = sort!(abs.(eigvals(A)); rev=true)

### opnorm2, enabled by svdvals

function LinearAlgebra.opnorm2(A::CuMatrix{T}) where {T}
    # The implementation in Base.LinearAlgebra can be reused verbatim, but it uses a scalar
    # index to access the larges singular value, so must be wrapped in @allowscalar
    return @allowscalar invoke(LinearAlgebra.opnorm2, Tuple{AbstractMatrix{T}}, A)
end


## LU

function _check_lu_success(info, allowsingular)
    if info < 0 # zero pivot error from unpivoted LU
        LinearAlgebra.checknozeropivot(-info)
    else
        allowsingular || LinearAlgebra.checknonsingular(info)
    end
end

function LinearAlgebra.lu!(A::StridedCuMatrix{T}, ::RowMaximum;
                           check::Bool=true, allowsingular::Bool=false) where {T<:CublasFloat}
    lpt = getrf!(A)
    check && _check_lu_success(lpt[3], allowsingular)
    return LU(lpt[1], lpt[2], Int(lpt[3]))
end

LinearAlgebra.lu(A::StridedCuMatrix, pivot::Union{RowMaximum,NoPivot,RowNonZero}=RowMaximum();
                 kwargs...) =
    lu!(copy_cublasfloat(A), pivot; kwargs...)

# GPU-compatible accessors of the LU decomposition properties
function Base.getproperty(F::LU{T,<:StridedCuMatrix}, d::Symbol) where T
    m, n = size(F)
    if d === :L
        L = tril!(getfield(F, :factors)[1:m, 1:min(m,n)])
        L[1:m+1:end] .= one(T)   # set the diagonal (linear indexing trick)
        return L
    else
        invoke(getproperty, Tuple{LU{T}, Symbol}, F, d)
    end
end

# LAPACK's pivoting sequence needs to be iterated sequentially...
# TODO: figure out a GPU-compatible way to get the permutation matrix
LinearAlgebra.ipiv2perm(v::CuVector{T}, maxi::Integer) where T =
    LinearAlgebra.ipiv2perm(Array(v), maxi)

function LinearAlgebra.ldiv!(F::LU{T,<:StridedCuMatrix{T}}, B::CuVecOrMat{T}) where {T}
    return getrs!('N', F.factors, F.ipiv, B)
end

# LinearAlgebra.jl defines a comparable method with these restrictions on T, so we need
#   to define with the same type parameters to resolve method ambiguity for these cases
function LinearAlgebra.ldiv!(F::LU{T,<:StridedCuMatrix{T}}, B::CuVecOrMat{T}) where T <: BlasFloat
    return getrs!('N', F.factors, F.ipiv, B)
end


## cholesky

# convert the whole parent: GPUArrays' `copytrito!`, which LinearAlgebra uses, can't convert
LinearAlgebra.cholcopy(A::StridedCuMatrix) = copy_cublasfloat(A)
LinearAlgebra.cholcopy(A::Hermitian{<:Any,<:StridedCuMatrix}) =
    Hermitian(copy_cublasfloat(parent(A)), Symbol(A.uplo))
LinearAlgebra.cholcopy(A::Symmetric{<:Real,<:StridedCuMatrix}) =
    Symmetric(copy_cublasfloat(parent(A)), Symbol(A.uplo))

## inv

function LinearAlgebra.inv(A::StridedCuMatrix{T}) where T <: BlasFloat
    n = checksquare(A)
    F = copy(A)
    factors, ipiv, info = getrf!(F)
    LinearAlgebra.checknonsingular(info)
    B = CuMatrix{T}(I, n, n)
    getrs!('N', factors, ipiv, B)
    return B
end

function LinearAlgebra.inv(A::Symmetric{T,<:StridedCuMatrix{T}}) where T <: BlasFloat
    n = checksquare(A)
    F = copy(A.data)
    factors, ipiv, info = sytrf!(A.uplo, F)
    check_sytrf_nonsingular(A.uplo, factors, ipiv)
    ipiv = CuVector{Int64}(ipiv)
    B = CuMatrix{T}(I, n, n)
    sytrs!(A.uplo, factors, ipiv, B)
    return B
end
