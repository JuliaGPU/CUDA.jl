using cuSOLVER
using LinearAlgebra

m = 15
n = 10

@testset "gesvd! elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    A = rand(elty, m, n)
    d_A = CuMatrix(A)
    U, Σ, Vt = cuSOLVER.gesvd!('A', 'A', d_A)
    @test A ≈ collect(U[:,1:n] * Diagonal(Σ) * Vt)
    @test LAPACK.gesvd!('N', 'N', CuMatrix(A))[2] ≈ Σ

    A_nan = copy(A)
    A_nan[3, 4] = NaN
    @test_throws LAPACKException cuSOLVER.gesvd!('S', 'S', CuMatrix(A_nan))

    for jobu in ('A', 'S', 'N', 'O')
        for jobvt in ('A', 'S', 'N', 'O')
            (jobu == 'A') && (jobvt == 'A') && continue
            (jobu == 'O') && (jobvt == 'O') && continue
            d_A = CuMatrix(A)
            U2, Σ2, Vt2 = cuSOLVER.gesvd!(jobu, jobvt, d_A)
            @test Σ ≈ Σ2
        end
    end
end

# `svd` is `svd!` on a copy, and is exercised below via `svd(d_A; alg)`
@testset "gesvd! with outputs, elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    R = real(elty)
    A = rand(elty, m, n)
    S_ref = svdvals(A)
    for (szU, szVᴴ) in (((m, n), (n, n)), ((m, m), (n, n)), ((m, 0), (0, n)), ((m, n), (0, n)))
        S, U, Vᴴ = CuVector{R}(undef, n), CuMatrix{elty}(undef, szU), CuMatrix{elty}(undef, szVᴴ)
        d_U, d_S, d_Vᴴ = cuSOLVER.gesvd!(CuMatrix(A), S, U, Vᴴ)
        @test d_U === U && d_S === S && d_Vᴴ === Vᴴ
        @test collect(d_S) ≈ S_ref
        isempty(d_U) || @test collect(d_U)' * collect(d_U) ≈ I
        isempty(d_Vᴴ) || @test collect(d_Vᴴ) * collect(d_Vᴴ)' ≈ I
        if !isempty(d_U) && !isempty(d_Vᴴ)
            @test collect(d_U)[:, 1:n] * Diagonal(S_ref) * collect(d_Vᴴ) ≈ A
        end
    end
    B = CuMatrix{elty}(undef, n, n)
    @test_throws ArgumentError cuSOLVER.gesvd!(CuMatrix(A[1:n, :]), CuVector{R}(undef, n), B, B)
    # U overwrites A
    d_A = CuMatrix(A)
    d_U, d_S, d_Vᴴ = cuSOLVER.gesvd!(d_A, CuVector{R}(undef, n), d_A, CuMatrix{elty}(undef, n, n))
    @test d_U === d_A
    @test collect(d_U) * Diagonal(collect(d_S)) * collect(d_Vᴴ) ≈ A
    d_U, d_S, d_Vᴴ = cuSOLVER.gesvd!(CuMatrix(A))
    @test collect(d_U) * Diagonal(collect(d_S)) * collect(d_Vᴴ) ≈ A

    @test_throws ArgumentError cuSOLVER.gesvd!(CuMatrix(A'))
    @test_throws DimensionMismatch cuSOLVER.gesvd!(CuMatrix(A), CuVector{R}(undef, n),
                                                   CuMatrix{elty}(undef, m, n - 1), CuMatrix{elty}(undef, n, n))
    @test_throws DimensionMismatch cuSOLVER.gesvd!(CuMatrix(A), CuVector{R}(undef, n - 1))
end

@testset "gesvdj! with outputs, elty = $elty, $(sz[1])×$(sz[2])" for
        elty in [Float32, Float64, ComplexF32, ComplexF64], sz in ((m, n), (n, m))
    R = real(elty)
    A = rand(elty, sz...)
    k = minimum(sz)
    S_ref = svdvals(A)
    for (szU, szVᴴ) in (((sz[1], k), (k, sz[2])), ((sz[1], sz[1]), (sz[2], sz[2])), ((sz[1], 0), (0, sz[2])))
        S, U, Vᴴ = CuVector{R}(undef, k), CuMatrix{elty}(undef, szU), CuMatrix{elty}(undef, szVᴴ)
        d_U, d_S, d_Vᴴ = cuSOLVER.gesvdj!(CuMatrix(A), S, U, Vᴴ)
        @test d_U === U && d_S === S && d_Vᴴ === Vᴴ
        @test collect(d_S) ≈ S_ref
        if !isempty(d_U)
            @test collect(d_U)' * collect(d_U) ≈ I
            @test collect(d_Vᴴ) * collect(d_Vᴴ)' ≈ I
            @test collect(d_U)[:, 1:k] * Diagonal(S_ref) * collect(d_Vᴴ)[1:k, :] ≈ A
        end
    end
    d_U, d_S, d_Vᴴ = cuSOLVER.gesvdj!(CuMatrix(A))
    @test collect(d_U) * Diagonal(collect(d_S)) * collect(d_Vᴴ) ≈ A
    @test_throws DimensionMismatch cuSOLVER.gesvdj!(CuMatrix(A), CuVector{R}(undef, k),
                                                    CuMatrix{elty}(undef, sz[1], k), CuMatrix{elty}(undef, k - 1, sz[2]))
    d_A = CuMatrix(A)
    @test_throws ArgumentError cuSOLVER.gesvdj!(d_A, CuVector{R}(undef, k), d_A, CuMatrix{elty}(undef, k, sz[2]))
end

@testset "gesvdjBatched! with outputs, elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    R = real(elty)
    mb, nb, batch = 8, 5, 4
    A = rand(elty, mb, nb, batch)
    for (szU, szVᴴ) in (((mb, nb), (nb, nb)), ((mb, mb), (nb, nb)), ((mb, 0), (0, nb)))
        S, U, Vᴴ = CuMatrix{R}(undef, nb, batch), CuArray{elty}(undef, szU..., batch),
                   CuArray{elty}(undef, szVᴴ..., batch)
        d_U, d_S, d_Vᴴ = cuSOLVER.gesvdjBatched!(CuArray(A), S, U, Vᴴ)
        @test d_U === U && d_S === S && d_Vᴴ === Vᴴ
        h_S, h_U, h_Vᴴ = collect(d_S), collect(d_U), collect(d_Vᴴ)
        for i in 1:batch
            @test h_S[:, i] ≈ svdvals(A[:, :, i])
            if !isempty(h_U)
                @test h_U[:, 1:nb, i] * Diagonal(h_S[:, i]) * h_Vᴴ[:, :, i] ≈ A[:, :, i]
            end
        end
    end
    @test_throws ArgumentError cuSOLVER.gesvdjBatched!(CuArray(rand(elty, 33, 4, 2)))
    # cuSOLVER can't skip padding between the singular values of each matrix
    S = view(CuMatrix{R}(undef, nb + 1, batch), 1:nb, :)
    @test_throws ArgumentError cuSOLVER.gesvdjBatched!(CuArray(A), S)
    @test_throws ErrorException cuSOLVER.gesvdjBatched!('V', view(CuArray(rand(elty, 2mb, nb, batch)), 1:2:2mb, :, :))
end

@testset "svd! with $alg algorithm, elty = $elty" for
    elty in [Float32, Float64, ComplexF32, ComplexF64],
    alg in (cuSOLVER.QRAlgorithm(), cuSOLVER.JacobiAlgorithm()),
    (_m, _n) in ((m, n), (n, m))

    A              = rand(elty, _m, _n)
    U, S, V        = svd(A; full=true)
    d_A            = CuArray(A)

    d_U, d_S, d_V  = svd!(copy(d_A); full=true, alg=alg)
    h_S            = collect(d_S)
    h_U            = collect(d_U)
    h_V            = collect(d_V)
    @test abs.(h_U'h_U) ≈ I
    @test abs.(h_U[:,1:min(_m,_n)]'U[:,1:min(_m,_n)]) ≈ I
    @test collect(svdvals(d_A; alg=alg)) ≈ svdvals(A)
    @test svdvals!(copy(d_A); alg=alg) == svdvals(d_A; alg=alg)
    @test abs.(h_V'*h_V) ≈ I
    @test abs.(h_V[:,1:min(_m,_n)]'*V[:,1:min(_m,_n)]) ≈ I
    @test collect(d_U'*d_A*d_V) ≈ U'*A*V
    @test collect(svd(d_A; alg=alg).V') == h_V[:,1:min(_m,_n)]'
end

@testset "gesvdj convergence, elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    A = CuArray(randn(elty, 64, 64))
    @test_throws LAPACKException cuSOLVER.gesvdj!('V', true, copy(A); max_sweeps=2)
end

@testset "gesvdj with numerically zero singular values, elty = $elty" for
    elty in [Float32, Float64, ComplexF32, ComplexF64]

    # cuSOLVER 12.2.6 (CUDA 13.3) never reports convergence on such matrices: the final
    # residual stays several times above any tolerance, even though the result is as
    # accurate as with the versions before and after it
    cuSOLVER.version() == v"12.2.6" && continue

    # singular values decaying to 1e-20, so most of them are zero at working precision
    n = 128
    W = elty <: Complex ? ComplexF64 : Float64
    Q(n) = Matrix(qr(randn(W, n, n)).Q)
    s = [1e-20^((i - 1) / (n - 1)) for i in 1:n]
    A = elty.(Q(n) * Diagonal(s) * Q(n)')
    tol = 2000 * eps(real(elty))

    U, S, V = svd(CuArray(A); alg=cuSOLVER.JacobiAlgorithm())
    @test norm(collect(U) * Diagonal(collect(S)) * collect(V)' - A) / norm(A) < tol
    @test collect(S) ≈ svdvals(A)
    @test collect(svdvals(CuArray(A); alg=cuSOLVER.JacobiAlgorithm())) ≈ svdvals(A)

    # the default tolerance is reached in at most about 25 sweeps, a tolerance of eps
    # often not in 100
    U, S, V = cuSOLVER.gesvdj!('V', true, CuArray(A); max_sweeps=40)
    @test norm(collect(U) * Diagonal(collect(S)) * collect(V)' - A) / norm(A) < tol
    S = cuSOLVER.gesvdj!('N', true, CuArray(A); max_sweeps=40)[2]
    @test collect(S) ≈ svdvals(A)
end

@testset "gesvdj workspace limit, elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    # the query only looks at the dimensions, so a small buffer can stand in for A
    buf = CuVector{elty}(undef, 1)
    fake(m, n) = unsafe_wrap(CuArray, pointer(buf), (m, n))
    @test cuSOLVER.gesvdj_fits('V', true, fake(64, 64))
    @test cuSOLVER.gesvdj_fits('N', true, fake(64, 64))
    # the query fails outright
    @test !cuSOLVER.gesvdj_fits('V', true, fake(65536, 65536))
    # the query succeeds, but reports a workspace size of 0
    @test !cuSOLVER.gesvdj_fits('V', true, fake(40000, 40000))
    @test !cuSOLVER.gesvdj_fits('N', true, fake(40000, 40000))
    @test_throws ArgumentError cuSOLVER.gesvdj!('V', true, fake(40000, 40000))
end

@testset "svd with QR algorithm, elty = $elty" for
    elty in [Float32, Float64, ComplexF32, ComplexF64],
    full in (false, true),
    (_m, _n) in ((m, n), (n, m), (n, n))

    A = rand(elty, _m, _n)
    k = min(_m, _n)
    F = svd(CuArray(A); full, alg=cuSOLVER.QRAlgorithm())
    @test size(F.U) == (_m, full ? _m : k)
    @test size(F.Vt) == (full ? _n : k, _n)
    @test collect(F.S) ≈ svdvals(A)
    @test collect(F.U' * F.U) ≈ I
    @test collect(F.Vt * F.Vt') ≈ I
    @test collect(F.U[:, 1:k] * Diagonal(F.S) * F.Vt[1:k, :]) ≈ A
    @test collect(svdvals(CuArray(A); alg=cuSOLVER.QRAlgorithm())) ≈ svdvals(A)
end

@testset "default svd, elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    # tall, wide, square, and rank-deficient
    rankdef = rand(elty, n, n)
    rankdef[:, 2:2:end] .= rankdef[:, 1:2:end]
    for A in (rand(elty, m, n), rand(elty, n, m), rand(elty, n, n), rankdef)
        d_A = CuArray(A)
        k = minimum(size(A))
        F = svd(d_A)
        @test collect(F.S) ≈ svdvals(A)
        @test collect(F.U' * F.U) ≈ I
        @test collect(F.Vt * F.Vt') ≈ I
        @test collect(F.U * Diagonal(F.S) * F.Vt) ≈ A
        @test collect(svdvals(d_A)) ≈ svdvals(A)
        # the default is QR iteration
        @test svdvals(d_A) == svdvals(d_A; alg=cuSOLVER.QRAlgorithm())
        @test svdvals!(copy(d_A)) == svdvals(d_A)
        @test svd!(copy(d_A); full=true).U == svd(d_A; full=true, alg=cuSOLVER.QRAlgorithm()).U
    end

    Z = CuArray(zeros(elty, m, n))
    F = svd(Z)
    @test all(iszero, collect(F.S))
    @test collect(F.U' * F.U) ≈ I
    @test collect(F.Vt * F.Vt') ≈ I
    @test all(iszero, collect(svdvals(Z)))

    # batches still use the Jacobi method
    A3 = CuArray(rand(elty, m, n, 3))
    @test svdvals(A3) == svdvals(A3; alg=cuSOLVER.JacobiAlgorithm())
    @test svd(A3).S == svd(A3; alg=cuSOLVER.JacobiAlgorithm()).S
end

@testset "default svd with numerically zero singular values" begin
    n = 128
    Q(n) = Matrix(qr(randn(ComplexF64, n, n)).Q)
    s = [1e-20^((i - 1) / (n - 1)) for i in 1:n]
    A = Q(n) * Diagonal(s) * Q(n)'
    F = svd(CuArray(A))
    U, S, Vt = collect(F.U), collect(F.S), collect(F.Vt)
    @test norm(U * Diagonal(S) * Vt - A) / norm(A) < 1e-13
    @test norm(U' * U - I) < 1e-13
    @test norm(Vt * Vt' - I) < 1e-13
    @test S ≈ svdvals(A)
end

# Check that constant propagation works
let
    _svd(A) = svd(A; alg=cuSOLVER.QRAlgorithm())
    @inferred _svd(CuArray(rand(Float32, 4, 4)))
end

@testset "batched svd! with $alg algorithm, elty = $elty" for
    elty in [Float32, Float64, ComplexF32, ComplexF64],
    alg in (cuSOLVER.JacobiAlgorithm(), cuSOLVER.ApproximateAlgorithm()),
    (_m, _n, _b) in ((m, n, n), (n, m, n), (33, 33, 1))

    A              = rand(elty, _m, _n, _b)
    d_A            = CuArray(A)
    r = min(_m, _n)

    if (_m >= _n && alg == cuSOLVER.ApproximateAlgorithm()) || (_m <= 32 && _n <= 32 && alg == cuSOLVER.JacobiAlgorithm())
        d_U, d_S, d_V  = svd!(copy(d_A); full=true, alg=alg)
        h_S            = collect(d_S)
        h_U            = collect(d_U)
        h_V            = collect(d_V)
        for i=1:_b
            U, S, V = svd(A[:,:,i]; full=true)
            @test abs.(h_U[:,:,i]'*h_U[:,:,i]) ≈ I
            @test abs.(h_U[:,1:min(_m,_n),i]'U[:,1:min(_m,_n)]) ≈ I
            @test collect(svdvals(d_A; alg=alg))[:,i] ≈ svdvals(A[:,:,i])
            @test abs.(h_V[:,:,i]'*h_V[:,:,i]) ≈ I
            @test collect(d_U[:,:,i]'*d_A[:,:,i]*d_V[:,:,i])[1:r,1:r] ≈ (U'*A[:,:,i]*V)[1:r,1:r]
        end
    else
        @test_throws ArgumentError svd(d_A; alg=alg)
    end
end

@testset "gesvdaStridedBatched failure, elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    A = rand(elty, 8, 8, 3)
    A[:, end, 2] .= 0
    # older versions return NaNs without reporting the failure
    if cuSOLVER.version() >= v"11.7.3"
        @test_throws LAPACKException svd(CuArray(A); alg=cuSOLVER.ApproximateAlgorithm())
    end
    # without singular vectors, and when asking for fewer singular values than the rank,
    # the decomposition succeeds
    S = svdvals(CuArray(A); alg=cuSOLVER.ApproximateAlgorithm())
    @test collect(S[:, 2]) ≈ svdvals(A[:, :, 2])
    U, S, V = cuSOLVER.gesvdaStridedBatched!('V', CuArray(A); rank=4)
    @test collect(S[:, 2]) ≈ svdvals(A[:, :, 2])[1:4]
end

@testset "svd of $wrap($elty), uplo = $uplo" for
    elty in [Float32, Float64, ComplexF32, ComplexF64],
    wrap in (Hermitian, Symmetric), uplo in (:U, :L)

    elty <: Complex && wrap === Symmetric && continue
    # a singular matrix with eigenvalues of both signs
    A = rand(elty, m, m)
    A = A + A' - 2I
    A[:, end] .= 0
    A[end, :] .= 0
    h_A = wrap(A, uplo)
    d_A = wrap(CuArray(A), uplo)

    F = svd(d_A)
    h_U, h_S, h_Vt = collect(F.U), collect(F.S), collect(F.Vt)
    @test h_S ≈ svdvals(h_A)
    @test issorted(h_S; rev=true)
    @test h_U * Diagonal(h_S) * h_Vt ≈ h_A
    @test h_U' * h_U ≈ I
    @test h_Vt * h_Vt' ≈ I
    @test collect(svdvals(d_A)) ≈ svdvals(h_A)
end

@testset "2-opnorm($sz x $elty)" for
    elty in [Float32, Float64, ComplexF32, ComplexF64],
    sz in [(2, 0), (2, 3)]

    A = rand(elty, sz)
    d_A = CuArray(A)
    @test opnorm(A, 2) ≈ opnorm(d_A, 2)
end

@testset "Promotion from elty = $elty" for elty in [Float16, ComplexF16, Int32, Int64, Complex{Int32}, Complex{Int64}]
    @testset "svd with $alg algorithm" for
        alg in (cuSOLVER.QRAlgorithm(), cuSOLVER.JacobiAlgorithm()),
        (_m, _n) in ((m, n), (n, m))

        d_A = CuArray(rand(elty, _m, _n))
        d_Af = promote_type(Float32, elty).(d_A)

        @test svd(d_A; alg=alg) == svd(d_Af; alg=alg)
        @test svdvals(d_A; alg=alg) == svdvals(d_Af; alg=alg)
    end
end
