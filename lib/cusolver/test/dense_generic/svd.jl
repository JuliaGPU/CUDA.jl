using cuSOLVER
using LinearAlgebra

m = 15
n = 10

if cuSOLVER.version() >= v"11"
@testset "gesvdp! elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    # nrows > ncols
    A = rand(elty, m, n)
    d_A = CuMatrix(A)
    U, Σ, V, err_sigma = cuSOLVER.gesvdp!('V', false, d_A)
    @test A ≈ collect(U[:,1:n]) * Diagonal(collect(Σ)) * collect(V)'

    d_A = CuMatrix(A)
    U, Σ, V, err_sigma = cuSOLVER.gesvdp!('V', true, d_A)
    @test A ≈ collect(U) * Diagonal(collect(Σ)) * collect(V)'

    d_A = CuMatrix(A)
    Σ2, err_sigma = cuSOLVER.gesvdp!('N', false, d_A)
    @test collect(Σ) ≈ collect(Σ2)

    d_A = CuMatrix(A)
    Σ3, err_sigma = cuSOLVER.gesvdp!('N', true, d_A)
    @test collect(Σ) ≈ collect(Σ3)

    # nrows < ncols
    A = rand(elty, n, m)
    d_A = CuMatrix(A)
    U, Σ, V, err_sigma = cuSOLVER.gesvdp!('V', false, d_A)
    @test A ≈ collect(U) * Diagonal(collect(Σ)) * collect(V[:,1:n])'

    d_A = CuMatrix(A)
    U, Σ, V, err_sigma = cuSOLVER.gesvdp!('V', true, d_A)
    @test A ≈ collect(U) * Diagonal(collect(Σ)) * collect(V)'

    d_A = CuMatrix(A)
    Σ2, err_sigma = cuSOLVER.gesvdp!('N', false, d_A)
    @test collect(Σ) ≈ collect(Σ2)

    d_A = CuMatrix(A)
    Σ3, err_sigma = cuSOLVER.gesvdp!('N', true, d_A)
    @test collect(Σ) ≈ collect(Σ3)
end

@testset "gesvdp! with outputs, elty = $elty, $(sz[1])×$(sz[2])" for
        elty in [Float32, Float64, ComplexF32, ComplexF64], sz in ((m, n), (n, m))
    R = real(elty)
    A = rand(elty, sz...)
    k = minimum(sz)
    S_ref = svdvals(A)
    for (szU, szVᴴ) in (((sz[1], k), (k, sz[2])), ((sz[1], sz[1]), (sz[2], sz[2])), ((sz[1], 0), (0, sz[2])))
        S, U, Vᴴ = CuVector{R}(undef, k), CuMatrix{elty}(undef, szU), CuMatrix{elty}(undef, szVᴴ)
        d_U, d_S, d_Vᴴ, err = cuSOLVER.gesvdp!(CuMatrix(A), S, U, Vᴴ)
        @test d_U === U && d_S === S && d_Vᴴ === Vᴴ
        @test collect(d_S) ≈ S_ref
        @test err isa Float64
        if !isempty(d_U)
            @test collect(d_U)' * collect(d_U) ≈ I
            @test collect(d_Vᴴ) * collect(d_Vᴴ)' ≈ I
            @test collect(d_U)[:, 1:k] * Diagonal(S_ref) * collect(d_Vᴴ)[1:k, :] ≈ A
        end
    end
    @test_throws DimensionMismatch cuSOLVER.gesvdp!(CuMatrix(A), CuVector{R}(undef, k),
                                                    CuMatrix{elty}(undef, sz[1], 0), CuMatrix{elty}(undef, k, sz[2]))
end

@testset "gesvdr! elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    R = real(elty)
    tol = R == Float32 ? 1e-2 : 1e-5
    ℓ = min(m, n)

    B = rand(elty, m, m)
    FB = qr(B)
    C = rand(elty, n, n)
    FC = qr(C)
    Σ = zeros(R, m, n)
    for i = 1:ℓ
        Σ[i,i] = (10-i+1)*one(R)
    end
    A = FB.Q * Σ * FC.Q
    d_A = CuMatrix(A)

    d_U, d_Σ, d_V = cuSOLVER.gesvdr!('N', 'N', d_A, 3)
    @test norm(diag(Σ)[1:3] - collect(d_Σ[1:3])) ≤ tol

    d_U, d_Σ, d_V = cuSOLVER.gesvdr!('S', 'S', d_A, ℓ)
    @test norm(diag(Σ) - collect(d_Σ)) ≤ tol
end


@testset "gesvdr! with outputs, elty = $elty, $(sz[1])×$(sz[2])" for
        elty in [Float32, Float64, ComplexF32, ComplexF64], sz in ((m, n), (n, m))
    R = real(elty)
    k = 3
    ℓ = minimum(sz)
    A = rand(elty, sz[1], k) * rand(elty, k, sz[2])
    S_ref = svdvals(A)[1:k]
    for (nS, szU, szVᴴ) in ((ℓ, (sz[1], sz[1]), (sz[2], sz[2])), (k, (sz[1], k), (k, sz[2])),
                            (ℓ, (sz[1], 0), (0, sz[2])), (k, (sz[1], k), (0, sz[2])))
        S, U, Vᴴ = CuVector{R}(undef, nS), CuMatrix{elty}(undef, szU), CuMatrix{elty}(undef, szVᴴ)
        d_U, d_S, d_Vᴴ = cuSOLVER.gesvdr!(CuMatrix(A), S, U, Vᴴ, k)
        @test d_U === U && d_S === S && d_Vᴴ === Vᴴ
        @test collect(d_S)[1:k] ≈ S_ref rtol=sqrt(eps(R))
        isempty(d_U) || @test collect(d_U)[:, 1:k]' * collect(d_U)[:, 1:k] ≈ I
        if !isempty(d_U) && !isempty(d_Vᴴ)
            @test collect(d_U)[:, 1:k] * Diagonal(S_ref) * collect(d_Vᴴ)[1:k, :] ≈ A rtol=sqrt(eps(R))
        end
    end
    @test_throws DimensionMismatch cuSOLVER.gesvdr!(CuMatrix(A), CuVector{R}(undef, k - 1),
                                                    CuMatrix{elty}(undef, sz[1], k), CuMatrix{elty}(undef, k, sz[2]), k)
end

end
