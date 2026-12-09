# The wrappers in this file use cuSOLVER's 64-bit generic API (cusolverDnX*), which is
# available from cuSOLVER 11. Where the legacy 32-bit API offers the same routine, it is
# used on older versions.

@public potrf!, potrs!, getrf!, getrs!, geqrf!, sytrs!, trtri!, larft!, gesvd!, gesvdp!,
        gesvdr!, syevd!, syevdx!, geev!, syevBatched!

"""
    potrf!(uplo, A) -> A, info

Compute the Cholesky factorization of the Hermitian positive definite matrix `A` in place,
in the triangle selected by `uplo` (`'U'` or `'L'`). `info > 0` means that the leading minor
of that order is not positive definite.

Wraps `cusolverDnXpotrf`, or `cusolverDn<t>potrf` before cuSOLVER 11.
"""
function potrf!(uplo::Char, A::StridedCuMatrix{T}) where {T <: BlasFloat}
    version() < v"11" && return legacy_potrf!(uplo, A)
    chkuplo(uplo)
    n = checksquare(A)
    lda = max(1, stride(A, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXpotrf_bufferSize(dh, params, uplo, n,
                                    T, A, lda, T, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXpotrf(dh, params, uplo, n, T, A, lda, T,
                         buffer_gpu, sizeof(buffer_gpu), buffer_cpu,
                         sizeof(buffer_cpu), dh.info)
    end

    flag = @allowscalar dh.info[1]
    chkargsok(flag |> BlasInt)
    A, flag
end

"""
    potrs!(uplo, A, B; check=true) -> B

Solve `A X = B` in place in `B`, using the Cholesky factorization of `A` computed by
[`potrf!`](@ref) with the same `uplo`.

Wraps `cusolverDnXpotrs`, or `cusolverDn<t>potrs` before cuSOLVER 11.
"""
function potrs!(uplo::Char, A::StridedCuMatrix{T}, B::StridedCuVecOrMat{T};
                check::Bool=check_info_scope[]) where {T <: BlasFloat}
    version() < v"11" && return legacy_potrs!(uplo, A, B; check)
    chkuplo(uplo)
    n = checksquare(A)
    p, nrhs = size(B, 1), size(B, 2)
    (p ≠ n) && throw(DimensionMismatch("first dimension of B, $p, must match second dimension of A, $n"))
    lda = max(1, stride(A, 2))
    ldb = max(1, stride(B, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    cusolverDnXpotrs(dh, params, uplo, n, nrhs, T, A, lda, T, B, ldb, dh.info)

    if check
        flag = @allowscalar dh.info[1]
        chkargsok(flag |> BlasInt)
    end
    B
end

"""
    getrf!(A[, ipiv]) -> A, ipiv, info

Compute the LU factorization of `A` with partial pivoting in place, storing the pivot
indices in `ipiv`, a `CuVector{Int64}` or `CuVector{Cint}` of length `min(size(A)...)`. When
`ipiv` is not given, a `CuVector{Cint}` is allocated. `info > 0` means that `U[info, info]`
is exactly zero.

Wraps `cusolverDnXgetrf` for 64-bit pivots, and `cusolverDn<t>getrf` for 32-bit pivots or
before cuSOLVER 11.
"""
function getrf!(A::StridedCuMatrix{T}, ipiv::CuVector{Int64}) where {T <: BlasFloat}
    if version() < v"11"
        ipiv32 = CuVector{Cint}(undef, length(ipiv))
        _, _, info = getrf!(A, ipiv32)
        ipiv .= ipiv32
        return A, ipiv, info
    end
    m, n = size(A)
    lda = max(1, stride(A, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXgetrf_bufferSize(dh, params, m, n, T,
                                    A, lda, T, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXgetrf(dh, params, m, n, T, A, lda, ipiv,
                         T, buffer_gpu, sizeof(buffer_gpu), buffer_cpu,
                         sizeof(buffer_cpu), dh.info)
    end

    flag = @allowscalar dh.info[1]
    chkargsok(flag |> BlasInt)
    A, ipiv, flag
end

"""
    getrs!(trans, A, ipiv, B; check=true) -> B

Solve `op(A) X = B` in place in `B`, where `trans` selects `op` (`'N'`, `'T'` or `'C'`),
using the LU factorization `A` and pivots `ipiv` computed by [`getrf!`](@ref).

Wraps `cusolverDnXgetrs` for 64-bit pivots, and `cusolverDn<t>getrs` for 32-bit pivots or
before cuSOLVER 11.
"""
function getrs!(trans::Char, A::StridedCuMatrix{T}, ipiv::CuVector{Int64}, B::StridedCuVecOrMat{T};
                check::Bool=check_info_scope[]) where {T <: BlasFloat}
    version() < v"11" && return getrs!(trans, A, CuVector{Cint}(ipiv), B; check)
    # support trans = 'C' for real matrices
    trans = T <: Real && trans == 'C' ? 'T' : trans
    chktrans(trans)
    n = checksquare(A)
    if size(B, 1) != n
        throw(DimensionMismatch("first dimension of B, $(size(B,1)), must match dimension of A, $n"))
    end
    if length(ipiv) != n
        throw(DimensionMismatch("length of ipiv, $(length(ipiv)), must match dimension of A, $n"))
    end
    nrhs = size(B, 2)
    lda = max(1, stride(A, 2))
    ldb = max(1, stride(B, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    cusolverDnXgetrs(dh, params, trans, n, nrhs, T, A, lda, ipiv, T, B, ldb, dh.info)

    if check
        flag = @allowscalar dh.info[1]
        chkargsok(flag |> BlasInt)
    end
    B
end

"""
    geqrf!(A[, tau]; check=true) -> A, tau

Compute the QR factorization of `A` in place: `R` in the upper triangle, and `Q` as
Householder reflectors below it with their scalar factors in `tau`. Use [`orgqr!`](@ref) to
form `Q` and [`ormqr!`](@ref) to multiply by it.

Wraps `cusolverDnXgeqrf`, or `cusolverDn<t>geqrf` before cuSOLVER 11.
"""
function geqrf!(A::StridedCuMatrix{T}, tau::CuVector{T}; check::Bool=check_info_scope[]) where {T <: BlasFloat}
    version() < v"11" && return legacy_geqrf!(A, tau; check)
    m, n = size(A)
    lda = max(1, stride(A, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXgeqrf_bufferSize(dh, params, m, n, T, A,
                                    lda, T, tau, T, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXgeqrf(dh, params, m, n, T, A,
                         lda, T, tau, T, buffer_gpu, sizeof(buffer_gpu),
                         buffer_cpu, sizeof(buffer_cpu), dh.info)
    end

    if check
        flag = @allowscalar dh.info[1]
        chkargsok(flag |> BlasInt)
    end
    A, tau
end

function geqrf!(A::StridedCuMatrix{T}; check::Bool=check_info_scope[]) where {T <: BlasFloat}
    m, n = size(A)
    tau = CuVector{T}(undef, min(m,n))
    geqrf!(A, tau; check)
end

"""
    sytrs!(uplo, A, [ipiv,] B; check=true) -> B

Solve `A X = B` in place in `B`, using the factorization of the symmetric matrix `A`
computed by [`sytrf!`](@ref) with the same `uplo`. `ipiv` is a `CuVector{Int64}`: convert
the pivots `sytrf!` returns with `CuVector{Int64}(ipiv)`. Leave it out for a factorization
computed with `pivoting=false`.

Wraps `cusolverDnXsytrs`. Requires cuSOLVER 11.2 (CUDA 11.4).
"""
function sytrs!(uplo::Char, A::StridedCuMatrix{T}, p::CuVector{Int64}, B::StridedCuVecOrMat{T};
                check::Bool=check_info_scope[]) where {T <: BlasFloat}
    version() < v"11.2" && error("This operation requires cuSOLVER 11.2 or later.")
    chkuplo(uplo)
    n = checksquare(A)
    nrhs = size(B, 2)
    lda = max(1, stride(A, 2))
    ldb = max(1, stride(B, 2))
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXsytrs_bufferSize(dh, uplo, n, nrhs, T, A,
                                    lda, p, T, B, ldb, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu,
                    bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXsytrs(dh, uplo, n, nrhs, T, A, lda, p,
                         T, B, ldb, buffer_gpu, sizeof(buffer_gpu),
                         buffer_cpu, sizeof(buffer_cpu), dh.info)
    end

    if check
        flag = @allowscalar dh.info[1]
        chkargsok(flag |> BlasInt)
    end
    B
end

function sytrs!(uplo::Char, A::StridedCuMatrix{T}, B::StridedCuVecOrMat{T};
                check::Bool=check_info_scope[]) where {T <: BlasFloat}
    version() < v"11.2" && error("This operation requires cuSOLVER 11.2 or later.")
    chkuplo(uplo)
    n = checksquare(A)
    nrhs = size(B, 2)
    lda = max(1, stride(A, 2))
    ldb = max(1, stride(B, 2))
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXsytrs_bufferSize(dh, uplo, n, nrhs, T, A,
                                    lda, CU_NULL, T, B, ldb, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu,
                    bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXsytrs(dh, uplo, n, nrhs, T, A, lda, CU_NULL,
                         T, B, ldb, buffer_gpu, sizeof(buffer_gpu),
                         buffer_cpu, sizeof(buffer_cpu), dh.info)
    end

    if check
        flag = @allowscalar dh.info[1]
        chkargsok(flag |> BlasInt)
    end
    B
end

"""
    trtri!(uplo, diag, A; check=true) -> A

Invert the triangular matrix `A` in place. `uplo` selects the triangle, and `diag` is `'U'`
for a unit diagonal, which is not read, or `'N'`.

Wraps `cusolverDnXtrtri`. Requires cuSOLVER 11.2 (CUDA 11.4).
"""
function trtri!(uplo::Char, diag::Char, A::StridedCuMatrix{T}; check::Bool=check_info_scope[]) where {T <: BlasFloat}
    version() < v"11.2" && error("This operation requires cuSOLVER 11.2 or later.")
    chkuplo(uplo)
    chkdiag(diag)
    n = checksquare(A)
    lda = max(1, stride(A, 2))
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXtrtri_bufferSize(dh, uplo, diag, n, T, A, lda, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXtrtri(dh, uplo, diag, n, T, A, lda,
                         buffer_gpu, sizeof(buffer_gpu), buffer_cpu, sizeof(buffer_cpu),
                         dh.info)
    end

    if check
        flag = @allowscalar dh.info[1]
        chkargsok(flag |> BlasInt)
    end
    A
end

"""
    larft!(direct, storev, V, tau, T) -> T

Form the triangular factor `T` of the block reflector `H = I - V T Vᴴ` of the `k`
elementary reflectors stored in the columns of the `n×k` matrix `V`, with scalar factors
`tau`, as LAPACK's `larft` does. `direct` is `'F'` for `H = H(1)⋯H(k)` and `'B'` for
`H = H(k)⋯H(1)`; `storev` must be `'C'`.

Wraps `cusolverDnXlarft`. Requires cuSOLVER 11.6.
"""
function larft!(direct::Char, storev::Char, v::StridedCuMatrix{T}, tau::StridedCuVector{T}, t::StridedCuMatrix{T}) where {T <: BlasFloat}
    cuSOLVER.version() < v"11.6.0" && throw(ErrorException("This operation is not supported by the current CUDA version."))
    n, k = size(v)
    ktau = length(tau)
    mt, nt = size(t)
    (storev != 'C') && throw(ArgumentError("Only storev = 'C' is supported."))
    (n < k) && throw(ArgumentError("The number of elementary reflectors ($k) must be lower or equal to the order of block reflector H ($n)."))
    (ktau != k) && throw(ArgumentError("The length of tau ($ktau) is not equal to the number of elementary reflectors ($k)."))
    (mt != k || nt != k) && throw(ArgumentError("The size of the triangular factor of the block reflector is ($mt, $nt) and must be ($k, $k)."))
    ldv = max(1, stride(v, 2))
    ldt = max(1, stride(t, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXlarft_bufferSize(dh, params, direct, storev, n, k, T,
                                    v, ldv, T, tau, T, t, ldt, T, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXlarft(dh, params, direct, storev, n, k, T, v, ldv, T, tau, T, t,
                         ldt, T, buffer_gpu, sizeof(buffer_gpu), buffer_cpu, sizeof(buffer_cpu))
    end

    t
end

"""
    gesvd!(jobu, jobvt, A; check=true) -> U, S, Vt

Compute the singular value decomposition `A = U * Diagonal(S) * Vt` of an `m×n` matrix with
`m ≥ n`, using the QR algorithm. `jobu` and `jobvt` select which columns of `U` and rows of
`Vt` to compute: `'A'` for all, `'S'` for the first `min(m, n)`, `'O'` to overwrite `A` with
them, and `'N'` for none. For `'O'` and `'N'`, `CU_NULL` is returned in their place. `A` is
destroyed. Throws a `LAPACKException` if the algorithm does not converge.

Wraps `cusolverDnXgesvd`, or `cusolverDn<t>gesvd` before cuSOLVER 11.
"""
function gesvd!(jobu::Char, jobvt::Char, A::StridedCuMatrix{T}; check::Bool=check_info_scope[]) where {T <: BlasFloat}
    m, n = size(A)
    R = real(T)
    (m < n) && throw(ArgumentError("The number of rows of A ($m) must be greater or equal to the number of columns of A ($n)"))
    version() < v"11" && return legacy_gesvd!(jobu, jobvt, A; check)
    k = min(m, n)
    U = if jobu == 'A'
        CuMatrix{T}(undef, m, m)
    elseif jobu == 'S'
        CuMatrix{T}(undef, m, k)
    elseif jobu == 'N' || jobu == 'O'
        CU_NULL
    else
        throw(ArgumentError("jobu is incorrect. The values accepted are 'A', 'S', 'O' and 'N'."))
    end
    Σ = CuVector{R}(undef, k)
    Vt = if jobvt == 'A'
        CuMatrix{T}(undef, n, n)
    elseif jobvt == 'S'
        CuMatrix{T}(undef, k, n)
    elseif jobvt == 'N' || jobvt == 'O'
        CU_NULL
    else
        throw(ArgumentError("jobvt is incorrect. The values accepted are 'A', 'S', 'O' and 'N'."))
    end
    generic_gesvd!(jobu, jobvt, A, Σ, U, Vt, check)
    U, Σ, Vt
end

"""
    gesvd!(A, S, U, Vᴴ; check=true) -> U, S, Vᴴ

Like `gesvd!(jobu, jobvt, A)`, but write the singular values and vectors of the `m×n`
matrix `A`, with `m ≥ n`, to the arrays that are passed. The shapes of `U` and `Vᴴ` select
what to compute: `U` is `m×min(m, n)` or `m×m`, or empty to not compute it, and `Vᴴ` is
`min(m, n)×n` or `n×n`, or empty. Passing `A` itself as `U` or `Vᴴ` overwrites `A` with
them (`jobu` or `jobvt` `'O'`). `S` has length `min(m, n)`. Without `U`, `Vᴴ` and `S`, they
are allocated with the smaller sizes.
"""
function gesvd!(A::StridedCuMatrix{T},
                S::StridedCuVector{<:Real}=similar(A, real(T), min(size(A)...)),
                U::StridedCuMatrix{T}=similar(A, T, size(A, 1), min(size(A)...)),
                Vᴴ::StridedCuMatrix{T}=similar(A, T, min(size(A)...), size(A, 2));
                check::Bool=check_info_scope[]) where {T <: BlasFloat}
    chkstride1(A, S, U, Vᴴ)
    m, n = size(A)
    (m < n) && throw(ArgumentError("The number of rows of A ($m) must be greater or equal to the number of columns of A ($n)"))
    minmn = min(m, n)
    eltype(S) == real(T) || throw(ArgumentError("S does not have the real element type of A"))
    length(S) == minmn || throw(DimensionMismatch("length mismatch between A and S"))
    U === A && Vᴴ === A && throw(ArgumentError("A cannot hold both U and Vᴴ"))
    U === Vᴴ && !isempty(U) && throw(ArgumentError("U and Vᴴ cannot be the same array"))
    jobu = if isempty(U)
        'N'
    elseif size(U, 1) != m
        throw(DimensionMismatch("row size mismatch between A and U"))
    elseif size(U, 2) == minmn
        U === A ? 'O' : 'S'
    elseif size(U, 2) == m
        'A'
    else
        throw(DimensionMismatch("invalid column size of U"))
    end
    jobvt = if isempty(Vᴴ)
        'N'
    elseif size(Vᴴ, 2) != n
        throw(DimensionMismatch("column size mismatch between A and Vᴴ"))
    elseif size(Vᴴ, 1) == minmn
        Vᴴ === A ? 'O' : 'S'
    elseif size(Vᴴ, 1) == n
        'A'
    else
        throw(DimensionMismatch("invalid row size of Vᴴ"))
    end
    U′ = jobu in ('N', 'O') ? CU_NULL : U
    Vᴴ′ = jobvt in ('N', 'O') ? CU_NULL : Vᴴ
    if version() < v"11"
        legacy_gesvd!(jobu, jobvt, A, S, U′, Vᴴ′; check)
    else
        generic_gesvd!(jobu, jobvt, A, S, U′, Vᴴ′, check)
    end
    U, S, Vᴴ
end

# U and Vt are CU_NULL when they are not referenced
function generic_gesvd!(jobu::Char, jobvt::Char, A::StridedCuMatrix{T}, Σ::StridedCuVector, U, Vt,
                        check::Bool) where {T <: BlasFloat}
    m, n = size(A)
    R = real(T)
    lda = max(1, stride(A, 2))
    ldu = U == CU_NULL ? 1 : max(1, stride(U, 2))
    ldvt = Vt == CU_NULL ? 1 : max(1, stride(Vt, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXgesvd_bufferSize(dh, params, jobu, jobvt,
                                    m, n, T, A, lda, R, Σ, T, U, ldu,
                                    T, Vt, ldvt, T, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXgesvd(dh, params, jobu, jobvt, m, n, T, A,
                         lda, R, Σ, T, U, ldu, T, Vt, ldvt, T, buffer_gpu,
                         sizeof(buffer_gpu), buffer_cpu, sizeof(buffer_cpu), dh.info)
    end

    if check
        flag = @allowscalar dh.info[1]
        chklapackerror(flag |> BlasInt)
    end
    Σ
end

"""
    gesvdp!(jobz, econ, A; check=true) -> U, S, V, err     # jobz = 'V'
    gesvdp!(jobz, econ, A; check=true) -> S, err           # jobz = 'N'

Compute the singular value decomposition `A = U * Diagonal(S) * V'` using the polar
decomposition. With `econ = true`, `U` and `V` have `min(size(A)...)` columns. `err` is an
estimate of the error in the singular values. `A` is destroyed.

Wraps `cusolverDnXgesvdp`. Requires cuSOLVER 11.
"""
function gesvdp!(jobz::Char, econ::Bool, A::StridedCuMatrix{T}; check::Bool=check_info_scope[]) where {T <: BlasFloat}
    m, n = size(A)
    p = min(m, n)
    R = real(T)
    jobz in ('N', 'V') || throw(ArgumentError("jobz is incorrect. The values accepted are 'V' and 'N'."))

    U = CuMatrix{T}(undef, m, econ ? p : m)
    V = CuMatrix{T}(undef, n, econ ? p : n)
    Σ = CuVector{R}(undef, p)
    err = generic_gesvdp!(jobz, econ, A, Σ, U, V, check)
    if jobz == 'N'
        unsafe_free!(U)
        unsafe_free!(V)
        return Σ, err
    elseif jobz == 'V'
        return U, Σ, V, err
    end
end

"""
    gesvdp!(A, S, U, Vᴴ; check=true) -> U, S, Vᴴ, err

Like `gesvdp!(jobz, econ, A)`, but write the singular values and vectors to the arrays that
are passed, and return `Vᴴ` rather than `V`. `U` and `Vᴴ` are either `m×min(m, n)` and
`min(m, n)×n`, or `m×m` and `n×n`, or both empty to compute only `S`, which has length
`min(m, n)`. Without `U`, `Vᴴ` and `S`, they are allocated with the smaller sizes.
"""
function gesvdp!(A::StridedCuMatrix{T},
                 S::StridedCuVector{<:Real}=similar(A, real(T), min(size(A)...)),
                 U::StridedCuMatrix{T}=similar(A, T, size(A, 1), min(size(A)...)),
                 Vᴴ::StridedCuMatrix{T}=similar(A, T, min(size(A)...), size(A, 2));
                 check::Bool=check_info_scope[]) where {T <: BlasFloat}
    chkstride1(A, S, U, Vᴴ)
    m, n = size(A)
    minmn = min(m, n)
    jobz, econ = svd_job(A, S, U, Vᴴ)

    # cuSOLVER computes V, and references U and V also without vectors
    Ũ = jobz == 'V' ? U : similar(A, T, m, minmn)
    Ṽ = similar(A, T, n, jobz == 'V' ? size(Vᴴ, 1) : minmn)
    err = generic_gesvdp!(jobz, econ, A, S, Ũ, Ṽ, check)
    jobz == 'V' && adjoint!(Vᴴ, Ṽ)
    Ũ === U || unsafe_free!(Ũ)
    unsafe_free!(Ṽ)
    U, S, Vᴴ, err
end

# only gesvd! can overwrite A with the singular vectors
function chkdistinct(A, U, Vᴴ)
    (U === A || Vᴴ === A) && throw(ArgumentError("U and Vᴴ cannot be A"))
    U === Vᴴ && throw(ArgumentError("U and Vᴴ cannot be the same array"))
end

# the job of a singular value decomposition, (jobz, econ), from the shapes of the outputs
function svd_job(A, S, U, Vᴴ)
    m, n = size(A)
    minmn = min(m, n)
    eltype(S) == real(eltype(A)) || throw(ArgumentError("S does not have the real element type of A"))
    length(S) == minmn || throw(DimensionMismatch("length mismatch between A and S"))
    isempty(U) && isempty(Vᴴ) && return 'N', true
    chkdistinct(A, U, Vᴴ)
    size(U, 1) == m || throw(DimensionMismatch("row size mismatch between A and U"))
    size(Vᴴ, 2) == n || throw(DimensionMismatch("column size mismatch between A and Vᴴ"))
    if size(U, 2) == size(Vᴴ, 1) == minmn
        return 'V', true
    elseif size(U, 2) == m && size(Vᴴ, 1) == n
        return 'V', false
    else
        throw(DimensionMismatch("invalid column size of U or row size of Vᴴ"))
    end
end

function generic_gesvdp!(jobz::Char, econ::Bool, A::StridedCuMatrix{T}, Σ::StridedCuVector,
                         U::StridedCuMatrix{T}, V::StridedCuMatrix{T}, check::Bool) where {T <: BlasFloat}
    m, n = size(A)
    R = real(T)
    lda = max(1, stride(A, 2))
    ldu = max(1, stride(U, 2))
    ldv = max(1, stride(V, 2))
    h_err_sigma = Ref{Cdouble}(0)
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXgesvdp_bufferSize(dh, params, jobz, econ, m,
                                     n, T, A, lda, R, Σ, T, U, ldu, T, V,
                                     ldv, T, out_gpu, out_cpu)

        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXgesvdp(dh, params, jobz, econ, m, n, T, A, lda, R,
                          Σ, T, U, ldu, T, V, ldv, T, buffer_gpu, sizeof(buffer_gpu),
                          buffer_cpu, sizeof(buffer_cpu), dh.info, h_err_sigma)
    end

    if check
        flag = @allowscalar dh.info[1]
        chklapackerror(flag |> BlasInt)
    end
    h_err_sigma[]
end

"""
    gesvdr!(jobu, jobv, A, k; niters=2, p=2k, check=true) -> U, S, V

Compute a rank-`k` approximation `A ≈ U[:, 1:k] * Diagonal(S[1:k]) * V[:, 1:k]'` of `A`
with a randomized algorithm that uses `p` oversampling vectors and `niters` power
iterations. The singular vectors in `U` and `V` are only computed when `jobu` and `jobv` are
`'S'`, not when they are `'N'`. `A` is destroyed.

Wraps `cusolverDnXgesvdr`. Requires cuSOLVER 11.1 (CUDA 11.2).
"""
function gesvdr!(jobu::Char, jobv::Char, A::StridedCuMatrix{T}, k::Integer;
                  niters::Integer=2, p::Integer=2*k, check::Bool=check_info_scope[]) where {T <: BlasFloat}
    version() < v"11.1" && error("This operation requires cuSOLVER 11.1 or later.")
    m, n = size(A)
    ℓ = min(m,n)
    p = min(p, ℓ-k)  # Ensure that p + k ≤ ℓ
    (1 ≤ k ≤ ℓ) || throw(ArgumentError("illegal choice of parameter k = $k, which must be between 1 and min(m,n) = $ℓ"))
    (k+p ≤ ℓ) || throw(ArgumentError("illegal choice of parameters k = $k and p = $p, which must satisfy k+p ≤ min(m,n) = $ℓ"))
    R = real(T)
    U = if jobu == 'S'
        CuMatrix{T}(undef, m, m)
    elseif jobu == 'N'
        CuMatrix{T}(undef, m, ℓ)
    else
        throw(ArgumentError("jobu is incorrect. The values accepted are 'S' and 'N'."))
    end
    Σ = CuVector{R}(undef, ℓ)
    V = if jobv == 'S'
        CuMatrix{T}(undef, n, n)
    elseif jobv == 'N'
        CuMatrix{T}(undef, n, ℓ)
    else
        throw(ArgumentError("jobv is incorrect. The values accepted are 'S' and 'N'."))
    end
    generic_gesvdr!(jobu, jobv, A, k, p, niters, Σ, U, V, check)
    U, Σ, V
end

"""
    gesvdr!(A, S, U, Vᴴ, k; niters=2, p=2k, check=true) -> U, S, Vᴴ

Like `gesvdr!(jobu, jobv, A, k)`, but write the approximation to the arrays that are
passed, and return `Vᴴ` rather than `V`. `S` holds at least `k` and at most `min(m, n)`
values; `U` has `m` rows and `Vᴴ` has `n` columns, and they hold at least `k` and at most
`m` or `n` vectors. The first `k` values and vectors are those of the approximation. Pass an
empty `U` or `Vᴴ` to not compute it.
"""
function gesvdr!(A::StridedCuMatrix{T}, S::StridedCuVector{<:Real}, U::StridedCuMatrix{T},
                 Vᴴ::StridedCuMatrix{T}, k::Integer;
                 niters::Integer=2, p::Integer=2*k, check::Bool=check_info_scope[]) where {T <: BlasFloat}
    version() < v"11.1" && error("This operation requires cuSOLVER 11.1 or later.")
    chkstride1(A, S, U, Vᴴ)
    m, n = size(A)
    ℓ = min(m, n)
    p = min(p, ℓ-k)  # Ensure that p + k ≤ ℓ
    (1 ≤ k ≤ ℓ) || throw(ArgumentError("illegal choice of parameter k = $k, which must be between 1 and min(m,n) = $ℓ"))
    (k+p ≤ ℓ) || throw(ArgumentError("illegal choice of parameters k = $k and p = $p, which must satisfy k+p ≤ min(m,n) = $ℓ"))
    eltype(S) == real(T) || throw(ArgumentError("S does not have the real element type of A"))
    k ≤ length(S) ≤ ℓ || throw(DimensionMismatch("length of S ($(length(S))) must be between k = $k and min(m,n) = $ℓ"))
    jobu = isempty(U) ? 'N' : 'S'
    jobv = isempty(Vᴴ) ? 'N' : 'S'
    (jobu == 'S' || jobv == 'S') && chkdistinct(A, U, Vᴴ)
    if jobu == 'S'
        size(U, 1) == m || throw(DimensionMismatch("row size mismatch between A and U"))
        k ≤ size(U, 2) ≤ m || throw(DimensionMismatch("U must have between k = $k and m = $m columns"))
    end
    if jobv == 'S'
        size(Vᴴ, 2) == n || throw(DimensionMismatch("column size mismatch between A and Vᴴ"))
        k ≤ size(Vᴴ, 1) ≤ n || throw(DimensionMismatch("Vᴴ must have between k = $k and n = $n rows"))
    end

    # cuSOLVER needs room for all singular values and, with vectors, square U and V
    S̃ = length(S) == ℓ ? S : similar(S, ℓ)
    Ũ = if jobu == 'N'
        similar(A, T, m, ℓ)
    else
        size(U, 2) == m ? U : similar(A, T, m, m)
    end
    Ṽ = similar(A, T, n, jobv == 'N' ? ℓ : n)
    generic_gesvdr!(jobu, jobv, A, k, p, niters, S̃, Ũ, Ṽ, check)

    if S̃ !== S
        copyto!(S, view(S̃, 1:length(S)))
        unsafe_free!(S̃)
    end
    if Ũ !== U
        jobu == 'S' && copyto!(U, view(Ũ, :, 1:size(U, 2)))
        unsafe_free!(Ũ)
    end
    jobv == 'S' && adjoint!(Vᴴ, view(Ṽ, :, 1:size(Vᴴ, 1)))
    unsafe_free!(Ṽ)
    U, S, Vᴴ
end

function generic_gesvdr!(jobu::Char, jobv::Char, A::StridedCuMatrix{T}, k::Integer, p::Integer,
                         niters::Integer, Σ::StridedCuVector, U::StridedCuMatrix{T},
                         V::StridedCuMatrix{T}, check::Bool) where {T <: BlasFloat}
    m, n = size(A)
    R = real(T)
    lda = max(1, stride(A, 2))
    ldu = max(1, stride(U, 2))
    ldv = max(1, stride(V, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXgesvdr_bufferSize(dh, params, jobu, jobv,
                                     m, n, k, p, niters, T, A, lda, R, Σ, T,
                                     U, ldu, T, V, ldv, T, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXgesvdr(dh, params, jobu, jobv, m, n,
                          k, p, niters, T, A, lda, R, Σ, T, U, ldu, T,
                          V, ldv, T, buffer_gpu, sizeof(buffer_gpu),
                          buffer_cpu, sizeof(buffer_cpu), dh.info)
    end

    if check
        flag = @allowscalar dh.info[1]
        chklapackerror(flag |> BlasInt)
    end
    Σ
end

"""
    syevd!(jobz, uplo, A; check=true) -> W         # jobz = 'N'
    syevd!(jobz, uplo, A; check=true) -> W, A      # jobz = 'V'

Compute the eigenvalues `W`, in ascending order, of the symmetric or Hermitian matrix `A`
from the triangle selected by `uplo`, using a divide-and-conquer algorithm. With
`jobz = 'V'`, the eigenvectors overwrite `A`.

Wraps `cusolverDnXsyevd`, or `cusolverDn<t>syevd`/`cusolverDn<t>heevd` before cuSOLVER 11.
"""
function syevd!(jobz::Char, uplo::Char, A::StridedCuMatrix{T}; check::Bool=check_info_scope[]) where {T <: BlasFloat}
    n = checksquare(A)
    W = CuVector{real(T)}(undef, n)
    if version() < v"11"
        legacy_syevd!(jobz, uplo, A, W; check)
    else
        generic_syevd!(jobz, uplo, A, W, check)
    end
    if jobz == 'N'
        return W
    elseif jobz == 'V'
        return W, A
    end
end

"""
    syevd!(A, W, V; uplo='U', check=true) -> W, V

Like `syevd!(jobz, uplo, A)`, but write the eigenvalues to `W`, and the eigenvectors to the
`n×n` matrix `V`, unless it is empty. `V` can be `A` itself. Without `W` and `V`, they are
allocated.
"""
function syevd!(A::StridedCuMatrix{T},
                W::StridedCuVector{<:Real}=similar(A, real(T), checksquare(A)),
                V::StridedCuMatrix{T}=similar(A, T, size(A));
                uplo::Char='U', check::Bool=check_info_scope[]) where {T <: BlasFloat}
    chkstride1(A, W, V)
    jobz = eigh_job(A, W, V)
    if version() < v"11"
        legacy_syevd!(jobz, uplo, A, W; check)
    else
        generic_syevd!(jobz, uplo, A, W, check)
    end
    jobz == 'V' && V !== A && copyto!(V, A)
    W, V
end

# the job of a Hermitian eigendecomposition from the shapes of the outputs
function eigh_job(A, W, V)
    n = checksquare(A)
    eltype(W) == real(eltype(A)) || throw(ArgumentError("W does not have the real element type of A"))
    length(W) == n || throw(DimensionMismatch("length mismatch between A and W"))
    isempty(V) && return 'N'
    size(V) == (n, n) || throw(DimensionMismatch("size mismatch between A and V"))
    return 'V'
end

function generic_syevd!(jobz::Char, uplo::Char, A::StridedCuMatrix{T}, W::StridedCuVector,
                        check::Bool) where {T <: BlasFloat}
    chkuplo(uplo)
    n = checksquare(A)
    R = real(T)
    lda = max(1, stride(A, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXsyevd_bufferSize(dh, params, jobz, uplo, n,
                                    T, A, lda, R, W, T, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXsyevd(dh, params, jobz, uplo, n, T, A,
                         lda, R, W, T, buffer_gpu, sizeof(buffer_gpu),
                         buffer_cpu, sizeof(buffer_cpu), dh.info)
    end

    if check
        flag = @allowscalar dh.info[1]
        chkargsok(flag |> BlasInt)
    end
    W
end

"""
    syevdx!(jobz, range, uplo, A; vl=0.0, vu=Inf, il=1, iu=n, check=true) -> W, m        # jobz = 'N'
    syevdx!(jobz, range, uplo, A; vl=0.0, vu=Inf, il=1, iu=n, check=true) -> W, A, m     # jobz = 'V'

Like [`syevd!`](@ref), but compute only some of the eigenvalues: all of them with
`range = 'A'`, those in the interval `(vl, vu]` with `range = 'V'`, and the `il`-th through
`iu`-th with `range = 'I'`. The first `m` entries of `W`, and columns of `A`, hold the
result.

Wraps `cusolverDnXsyevdx`. Requires cuSOLVER 11.
"""
function syevdx!(jobz::Char, range::Char, uplo::Char, A::StridedCuMatrix{T};
                  vl::Real=0.0, vu::Real=Inf, il::Integer=1, iu::Integer=0,
                  check::Bool=check_info_scope[]) where {T <: BlasFloat}
    chkuplo(uplo)
    n = checksquare(A)
    R = real(T)
    iu = iu == 0 ? n : iu
    (range == 'I') && !(1 ≤ il ≤ iu ≤ n) && throw(ArgumentError("illegal choice of eigenvalue indices (il = $il, iu = $iu), which must be between 1 and n = $n"))
    (range == 'V') && (vl ≥ vu) && throw(ArgumentError("lower boundary, $vl, must be less than upper boundary, $vu"))
    lda = max(1, stride(A, 2))
    W = CuVector{R}(undef, n)
    vl = Ref{R}(vl)
    vu = Ref{R}(vu)
    h_meig = Ref{Int64}(0)
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXsyevdx_bufferSize(dh, params, jobz, range, uplo, n,
                                     T, A, lda, vl, vu, il, iu, h_meig,
                                     R, W, T, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXsyevdx(dh, params, jobz, range, uplo, n, T, A,
                          lda, vl, vu, il, iu, h_meig, R, W, T, buffer_gpu,
                          sizeof(buffer_gpu), buffer_cpu, sizeof(buffer_cpu), dh.info)
    end

    if check
        flag = @allowscalar dh.info[1]
        chkargsok(flag |> BlasInt)
    end

    if jobz == 'N'
        return W, h_meig[]
    elseif jobz == 'V'
        return W, A, h_meig[]
    end
end

"""
    geev!(jobvl, jobvr, A; check=true) -> W, VL, VR

Compute the eigenvalues `W` of the square matrix `A`, which are complex also for real `A`,
and with `jobvl` and `jobvr` set to `'V'` its left and right eigenvectors (`'N'` returns
`CU_NULL` in their place). For real `A`, the eigenvectors are real and stored as LAPACK's
`geev` does: a complex conjugate pair occupies two columns, holding the real and imaginary
part of the first vector. `A` is destroyed.

Wraps `cusolverDnXgeev`. Requires cuSOLVER 11.7.1 (CUDA 12.6.2).
"""
function geev!(jobvl::Char, jobvr::Char, A::StridedCuMatrix{T}; check::Bool=check_info_scope[]) where {T <: BlasFloat}
    cuSOLVER.version() < v"11.7.1" && throw(ErrorException("This operation is not supported by the current CUDA version."))
    n = checksquare(A)
    VL = if jobvl == 'V'
        CuMatrix{T}(undef, n, n)
    elseif jobvl == 'N'
        CU_NULL
    else
        throw(ArgumentError("jobvl is incorrect. The values accepted are 'V' and 'N'."))
    end
    W = CuVector{complex(T)}(undef, n)
    VR = if jobvr == 'V'
        CuMatrix{T}(undef, n, n)
    elseif jobvr == 'N'
        CU_NULL
    else
        throw(ArgumentError("jobvr is incorrect. The values accepted are 'V' and 'N'."))
    end
    generic_geev!(jobvl, jobvr, A, W, VL, VR, check)
    return W, VL, VR
end

"""
    geev!(A, W, VL, VR; check=true) -> W, VL, VR

Like `geev!(jobvl, jobvr, A)`, but write the eigenvalues to the complex vector `W`, and the
right eigenvectors to the `n×n` matrix `VR`, unless it is empty. `VL` is for the left
eigenvectors, which cuSOLVER does not compute yet, so it must be empty. For real `A`, `VR`
can be real, to store the eigenvectors as `geev!(jobvl, jobvr, A)` does, or complex, to
store them as complex vectors. Without `W`, `VL` and `VR`, they are allocated, with complex
right eigenvectors.
"""
function geev!(A::StridedCuMatrix{T},
               W::StridedCuVector{<:Complex}=similar(A, complex(T), checksquare(A)),
               VL::StridedCuMatrix=similar(A, complex(T), 0, 0),
               VR::StridedCuMatrix=similar(A, complex(T), size(A));
               check::Bool=check_info_scope[]) where {T <: BlasFloat}
    cuSOLVER.version() < v"11.7.1" && throw(ErrorException("This operation is not supported by the current CUDA version."))
    chkstride1(A, W, VL, VR)
    n = checksquare(A)
    eltype(W) == complex(T) || throw(ArgumentError("W does not have the complex element type of A"))
    length(W) == n || throw(DimensionMismatch("length mismatch between A and W"))
    jobvl, ṼL = geev_vectors(A, VL, "VL")
    (VL === A || VR === A) && throw(ArgumentError("VL and VR cannot be A"))
    jobvr, ṼR = geev_vectors(A, VR, "VR")
    generic_geev!(jobvl, jobvr, A, W, ṼL, ṼR, check)
    for (V, Ṽ) in ((VL, ṼL), (VR, ṼR))
        if Ṽ !== V && Ṽ != CU_NULL
            geev_unpack!(V, Ṽ, W)
            unsafe_free!(Ṽ)
        end
    end
    W, VL, VR
end

# the job for the eigenvectors V of geev, and the array that cuSOLVER writes them to
function geev_vectors(A::StridedCuMatrix{T}, V::StridedCuMatrix, name) where {T}
    n = size(A, 1)
    isempty(V) && return 'N', CU_NULL
    size(V) == (n, n) || throw(DimensionMismatch("size mismatch between A and $name"))
    eltype(V) == T && return 'V', V
    eltype(V) == complex(T) ||
        throw(ArgumentError("$name does not have the element type of A, or its complex type"))
    return 'V', similar(A, T, n, n)
end

# VL and VR are CU_NULL when they are not referenced
function generic_geev!(jobvl::Char, jobvr::Char, A::StridedCuMatrix{T}, W::StridedCuVector, VL, VR,
                       check::Bool) where {T <: BlasFloat}
    n = checksquare(A)
    C = complex(T)
    lda = max(1, stride(A, 2))
    ldvl = VL == CU_NULL ? 1 : max(1, stride(VL, 2))
    ldvr = VR == CU_NULL ? 1 : max(1, stride(VR, 2))
    params = CuSolverParameters()
    dh = dense_handle()

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXgeev_bufferSize(dh, params, jobvl, jobvr, n, T, A,
                                   lda, C, W, T, VL, ldvl, T, VR, ldvr,
                                   T, out_gpu, out_cpu)
        out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXgeev(dh, params, jobvl, jobvr, n, T, A, lda, C,
                        W, T, VL, ldvl, T, VR, ldvr, T, buffer_gpu,
                        sizeof(buffer_gpu), buffer_cpu, sizeof(buffer_cpu), dh.info)
    end

    if check
        flag = @allowscalar dh.info[1]
        chkargsok(flag |> BlasInt)
    end
    W
end

# For real A, geev stores the eigenvectors of a complex conjugate pair of eigenvalues, the
# one with positive imaginary part first, in two columns: the real and the imaginary part of
# the first vector. Expand them to complex vectors.
function geev_unpack!(V::StridedCuMatrix{<:Complex}, VR::StridedCuMatrix{<:Real},
                      W::StridedCuVector{<:Complex})
    function kernel(V, VR, W)
        idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
        @inbounds if idx <= length(V)
            j, i = Tuple(CartesianIndices(V)[idx])
            λ = imag(W[i])
            # without convergence W is undefined, so don't trust it to pair up columns
            V[j, i] = if λ > 0 && i < size(V, 2)
                complex(VR[j, i], VR[j, i+1])
            elseif λ < 0 && i > 1
                complex(VR[j, i-1], -VR[j, i])
            else
                complex(VR[j, i])
            end
        end
        return
    end
    isempty(V) && return V
    k = @cuda launch=false kernel(V, VR, W)
    config = launch_configuration(k.fun)
    threads = min(length(V), config.threads)
    blocks = cld(length(V), threads)
    k(V, VR, W; threads, blocks)
    V
end

"""
    syevBatched!(jobz, uplo, A; check=true) -> W         # jobz = 'N'
    syevBatched!(jobz, uplo, A; check=true) -> W, A      # jobz = 'V'

Compute the eigenvalues, and with `jobz = 'V'` the eigenvectors, of each symmetric or
Hermitian matrix `A[:, :, i]` of a 3-D array, as [`syevd!`](@ref) does. Column `i` of `W`
holds the eigenvalues of matrix `i`.

Wraps `cusolverDnXsyevBatched`. Requires cuSOLVER 11.7.1.
"""
function syevBatched!(jobz::Char, uplo::Char, A::StridedCuArray{T, 3}; check::Bool=check_info_scope[]) where {T <: BlasFloat}
    minimum_version = v"11.7.1"
    cuSOLVER.version() < minimum_version && throw(ErrorException("This operation requires cuSOLVER
        $(minimum_version) or later. Current cuSOLVER version: $(cuSOLVER.version())."))
    chkuplo(uplo)
    n = checksquare(A)
    batch_size = size(A, 3)
    R = real(T)
    lda = max(1, stride(A, 2))
    W = CuMatrix{R}(undef, n, batch_size)
    params = CuSolverParameters()
    dh = dense_handle()
    resize!(dh.info, batch_size)

    function bufferSize()
        out_cpu = Ref{Csize_t}(0)
        out_gpu = Ref{Csize_t}(0)
        cusolverDnXsyevBatched_bufferSize(
            dh, params, jobz, uplo, n,
            T, A, lda, R, W, T, out_gpu, out_cpu, batch_size
        )
        return out_gpu[], out_cpu[]
    end
    with_workspaces(dh.workspace_gpu, dh.workspace_cpu, bufferSize()...) do buffer_gpu, buffer_cpu
        cusolverDnXsyevBatched(
            dh, params, jobz, uplo, n, T, A,
            lda, R, W, T, buffer_gpu, sizeof(buffer_gpu),
            buffer_cpu, sizeof(buffer_cpu), dh.info, batch_size
        )
    end

    if check
        info = @allowscalar collect(dh.info)
        for i in 1:batch_size
            chkargsok(info[i] |> BlasInt)
        end
    end

    if jobz == 'N'
        return W
    elseif jobz == 'V'
        return W, A
    end
end

# LAPACK
for elty in (:Float32, :Float64, :ComplexF32, :ComplexF64)
    @eval begin
        LinearAlgebra.LAPACK.sytrs!(uplo::Char, A::StridedCuMatrix{$elty}, p::CuVector{Int64}, B::StridedCuVecOrMat{$elty}) = cuSOLVER.sytrs!(uplo, A, p, B)
        LinearAlgebra.LAPACK.trtri!(uplo::Char, diag::Char, A::StridedCuMatrix{$elty}) = cuSOLVER.trtri!(uplo, diag, A)
    end
end
