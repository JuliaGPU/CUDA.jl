using cuSOLVER
using LinearAlgebra

m = 15
n = 10

# Adapted from LinearAlgebra.sorteig!().
# Warning: not very efficient, but works.
eigsortby(λ::Real) = λ
eigsortby(λ::Complex) = (real(λ), imag(λ))
function sorteig!(λ::AbstractVector, X::AbstractMatrix, sortby::Union{Function, Nothing} = eigsortby)
    if sortby !== nothing
        p = sortperm(λ; by = sortby)
        λ .= λ[p]
        X .= X[:, p]
    end
    return λ, X
end
sorteig!(λ::AbstractVector, sortby::Union{Function, Nothing} = eigsortby) = sortby === nothing ? λ : sort!(λ, by = sortby)

# Note: Xgeev was introduced in CUDA 12.6.2 / CUSOLVER 11.7.1
if cuSOLVER.version() >= v"11.7.1"
    @testset "geev! elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
        A              = rand(elty, m, m)
        d_A            = CuArray(A)
        Eig            = eigen(A)
        d_eig          = eigen(d_A)
        sorteig!(d_eig.values, d_eig.vectors)
        @test Eig.values ≈ collect(d_eig.values)
        h_V            = collect(d_eig.vectors)
        h_V⁻¹          = inv(h_V)
        @test abs.(h_V⁻¹*Eig.vectors) ≈ I

        A              = rand(elty, m, m)
        d_A            = CuArray(A)
        W              = eigvals(A)
        d_W            = eigvals(d_A)
        sorteig!(d_W)
        @test W        ≈ collect(d_W)

        A              = rand(elty, m, m)
        d_A            = CuArray(A)
        V              = eigvecs(A)
        d_W            = eigvals(d_A)
        d_V            = eigvecs(d_A)
        sorteig!(d_W, d_V)
        V⁻¹            = inv(V)
        @test abs.(V⁻¹*collect(d_V)) ≈ I
    end

    @testset "geev! with outputs, elty = $elty, n = $k" for
            elty in [Float32, Float64, ComplexF32, ComplexF64], k in (m, 300)
        C = complex(elty)
        A = rand(elty, k, k)
        # complex eigenvectors, also for real A
        W, VL, VR = CuVector{C}(undef, k), CuMatrix{C}(undef, 0, 0), CuMatrix{C}(undef, k, k)
        d_W, d_VL, d_V = cuSOLVER.geev!(CuMatrix(A), W, VL, VR)
        @test d_W === W && d_VL === VL && d_V === VR
        h_W, h_V = collect(d_W), collect(d_V)
        @test A * h_V ≈ h_V * Diagonal(h_W)
        @test norm.(eachcol(h_V)) ≈ ones(k)
        # eigenvectors as geev! stores them
        d_W2, _, d_V2 = cuSOLVER.geev!(CuMatrix(A), CuVector{C}(undef, k), CuMatrix{elty}(undef, 0, 0),
                                       CuMatrix{elty}(undef, k, k))
        @test collect(d_W2) ≈ h_W
        # for real A, a conjugate pair is stored as the real and imaginary part of the first
        h_V2 = complex(collect(d_V2))
        for j in 1:k-1
            if elty <: Real && imag(h_W[j]) > 0
                h_V2[:, j] .+= im .* h_V2[:, j+1]
                h_V2[:, j+1] .= conj.(h_V2[:, j])
            end
        end
        @test h_V2 ≈ h_V
        d_W3, _, _ = cuSOLVER.geev!(CuMatrix(A), CuVector{C}(undef, k), CuMatrix{C}(undef, 0, 0),
                                    CuMatrix{C}(undef, 0, 0))
        @test collect(d_W3) ≈ h_W
        d_W, _, d_V = cuSOLVER.geev!(CuMatrix(A))
        @test A * collect(d_V) ≈ collect(d_V) * Diagonal(collect(d_W))
        @test_throws DimensionMismatch cuSOLVER.geev!(CuMatrix(A), CuVector{C}(undef, k - 1))
        d_A = CuMatrix(A)
        @test_throws ArgumentError cuSOLVER.geev!(d_A, CuVector{C}(undef, k), CuMatrix{elty}(undef, 0, 0), d_A)
    end
end

@testset "syevd! elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    A              = rand(elty, m, m)
    A             += A'
    d_A            = CuArray(A)
    d_W, d_V   = cuSOLVER.syevd!('V', 'U', d_A)
    @test LAPACK.syev!('N', 'U', CuArray(A)) ≈ d_W
    @test LAPACK.syevd!('N', 'U', CuArray(A)) ≈ d_W
    h_W            = collect(d_W)
    h_V            = collect(d_V)
    Eig            = eigen(A)
    @test Eig.values ≈ h_W
    @test abs.(Eig.vectors'*h_V) ≈ I
    d_A            = CuArray(A)
    d_W   = cuSOLVER.syevd!('N', 'U', d_A)
    h_W            = collect(d_W)
    @test Eig.values ≈ h_W

    # only the selected triangle is read
    for uplo in ('L', 'U')
        B = A + A'
        h_A = uplo == 'L' ? tril(B) : triu(B)
        W, V = cuSOLVER.syevd!('V', uplo, CuMatrix(h_A))
        @test B ≈ collect(V * Diagonal(W) * V')
    end

    A              = rand(elty, m, m)
    A             += A'
    d_A            = CuArray(A)
    Eig            = eigen(LinearAlgebra.Hermitian(A))
    d_eig          = eigen(d_A)
    sorteig!(d_eig.values, d_eig.vectors)
    @test Eig.values ≈ collect(d_eig.values)
    d_eig          = eigen(LinearAlgebra.Hermitian(d_A))
    @test Eig.values ≈ collect(d_eig.values)
    h_V            = collect(d_eig.vectors)
    @test abs.(Eig.vectors'*h_V) ≈ I
    h_V            = collect(eigvecs(LinearAlgebra.Hermitian(d_A)))
    @test abs.(Eig.vectors'*h_V) ≈ I
    if elty <: Real
        Eig            = eigen(LinearAlgebra.Symmetric(A))
        d_eig          = eigen(LinearAlgebra.Symmetric(d_A))
        @test Eig.values ≈ collect(d_eig.values)
        h_V            = collect(d_eig.vectors)
        @test abs.(Eig.vectors'*h_V) ≈ I
        h_V            = collect(eigvecs(LinearAlgebra.Symmetric(d_A)))
        @test abs.(Eig.vectors'*h_V) ≈ I
    end

    A              = rand(elty, m, m)
    A             += A'
    d_A            = CuArray(A)
    W              = eigvals(LinearAlgebra.Hermitian(A))
    d_W            = eigvals(d_A)
    sorteig!(d_W)
    @test W        ≈ collect(d_W)
    d_W            = eigvals(LinearAlgebra.Hermitian(d_A))
    @test W        ≈ collect(d_W)
    if elty <: Real
        W              = eigvals(LinearAlgebra.Symmetric(A))
        d_W            = eigvals(LinearAlgebra.Symmetric(d_A))
        @test W        ≈ collect(d_W)
    end
end

# the wrapped parent is not symmetric, so reading the wrong triangle gives a different matrix
@testset "Hermitian/Symmetric wrappers, elty = $elty, uplo = $uplo" for
    elty in [Float32, Float64, ComplexF32, ComplexF64], uplo in (:U, :L)

    A = rand(elty, m, m)
    d_A = CuArray(A)
    wrappers = elty <: Real ? (Hermitian, Symmetric) : (Hermitian,)
    @testset "$wrap" for wrap in wrappers
        h_A = wrap(A, uplo)
        d_wA = wrap(d_A, uplo)
        @test collect(eigvals(d_wA)) ≈ eigvals(h_A)
        d_eig = eigen(d_wA)
        @test collect(d_eig.values) ≈ eigvals(h_A)
        h_V = collect(d_eig.vectors)
        @test h_V * Diagonal(collect(d_eig.values)) * h_V' ≈ h_A
        @test abs.(eigvecs(h_A)' * collect(eigvecs(d_wA))) ≈ I
        @test collect(parent(exp(d_wA))) ≈ exp(h_A)
    end
end

@testset "sygvd! elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    A              = rand(elty, m, m)
    B              = rand(elty, m, m)
    A              = A*A'+I # posdef
    B              = B*B'+I # posdef
    d_A            = CuArray(A)
    d_B            = CuArray(B)
    d_W, d_VA, d_VB = cuSOLVER.sygvd!(1, 'V', 'U', d_A, d_B)
    @test LAPACK.sygvd!(1, 'N', 'U', CuArray(A), CuArray(B)) ≈ d_W
    h_W            = collect(d_W)
    h_VA           = collect(d_VA)
    h_VB           = collect(d_VB)
    Eig            = eigen(Hermitian(A), Hermitian(B))
    @test Eig.values ≈ h_W
    @test A*h_VA ≈ B*h_VA*Diagonal(h_W) rtol=1e-4
    # test normalization condition for eigtype 1
    @test abs.(h_VA'B*h_VA) ≈ Matrix(one(elty)*I, m, m)
    d_A            = CuArray(A)
    d_B            = CuArray(B)
    d_W   = cuSOLVER.sygvd!(1, 'N', 'U', d_A, d_B)
    h_W            = collect(d_W)
    @test Eig.values ≈ h_W
    d_B            = CuArray(rand(elty, m+1, m+1))
    @test_throws DimensionMismatch cuSOLVER.sygvd!(1, 'N', 'U', d_A, d_B)
end

@testset "sygvj! elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    A              = rand(elty, m, m)
    B              = rand(elty, m, m)
    A              = A*A'+I # posdef
    B              = B*B'+I # posdef
    d_A            = CuArray(A)
    d_B            = CuArray(B)
    d_W, d_VA, d_VB = cuSOLVER.sygvj!(1, 'V', 'U', d_A, d_B)
    h_W            = collect(d_W)
    h_VA           = collect(d_VA)
    h_VB           = collect(d_VB)
    Eig            = eigen(Hermitian(A), Hermitian(B))
    @test Eig.values ≈ h_W
    @test A*h_VA ≈ B*h_VA*Diagonal(h_W) rtol=1e-4
    # test normalization condition for eigtype 1
    @test abs.(h_VA'B*h_VA) ≈ Matrix(one(elty)*I, m, m)
    d_A            = CuArray(A)
    d_B            = CuArray(B)
    d_W   = cuSOLVER.sygvj!(1, 'N', 'U', d_A, d_B)
    h_W            = collect(d_W)
    @test Eig.values ≈ h_W
end

@testset "$f elty = $elty" for f in (cuSOLVER.syevd!, cuSOLVER.syevj!),
        elty in [Float32, Float64, ComplexF32, ComplexF64]
    R = real(elty)
    A = rand(elty, m, m)
    A = A + A'
    W_ref = eigvals(Hermitian(A))
    for uplo in ('U', 'L')
        B = uplo == 'U' ? triu(A) : tril(A)
        W, V = CuVector{R}(undef, m), CuMatrix{elty}(undef, m, m)
        d_W, d_V = f(CuMatrix(B), W, V; uplo)
        @test d_W === W && d_V === V
        @test collect(d_W) ≈ W_ref
        @test collect(d_V)' * collect(d_V) ≈ I
        @test A * collect(d_V) ≈ collect(d_V) * Diagonal(W_ref)
        # the eigenvectors overwrite A
        d_A = CuMatrix(B)
        d_W, d_V = f(d_A, CuVector{R}(undef, m), d_A; uplo)
        @test d_V === d_A
        @test A * collect(d_V) ≈ collect(d_V) * Diagonal(W_ref)
        d_W, _ = f(CuMatrix(B), CuVector{R}(undef, m), CuMatrix{elty}(undef, 0, 0); uplo)
        @test collect(d_W) ≈ W_ref
    end
    d_W, d_V = f(CuMatrix(A))
    @test A * collect(d_V) ≈ collect(d_V) * Diagonal(W_ref)
    @test_throws DimensionMismatch f(CuMatrix(A), CuVector{R}(undef, m - 1))
    @test_throws DimensionMismatch f(CuMatrix(A), CuVector{R}(undef, m), CuMatrix{elty}(undef, m, m - 1))
    if f === cuSOLVER.syevj!
        d_W = cuSOLVER.syevj!('N', 'U', CuMatrix(A))
        @test collect(d_W) ≈ W_ref
        d_W, d_V = cuSOLVER.syevj!('V', 'L', CuMatrix(A))
        @test A * collect(d_V) ≈ collect(d_V) * Diagonal(W_ref)
    end
end

@testset "syevjBatched! elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    # Generate a random symmetric/hermitian matrix
    A = rand(elty, m, m, n)
    A += permutedims(A, (2, 1, 3))
    d_A = CuArray(A)

    d_W, d_V   = cuSOLVER.syevjBatched!('V', 'U', d_A)

    h_W   = collect(d_W)
    h_V   = collect(d_V)

    for i = 1:n
        Eig = eigen(LinearAlgebra.Hermitian(A[:,:,i]))
        @test Eig.values ≈ h_W[:,i]
        @test abs.(Eig.vectors'*h_V[:,:,i]) ≈ I
    end

    # without eigenvectors
    d_A = CuArray(A)
    d_W2   = cuSOLVER.syevjBatched!('N', 'U', d_A)

    h_W2   = collect(d_W2)

    for i = 1:n
        Eig = eigen(LinearAlgebra.Hermitian(A[:,:,i]))
        @test Eig.values ≈ h_W2[:,i]
    end
end
