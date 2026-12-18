using cuSOLVER
using LinearAlgebra

m = 15
n = 10

@testset "inv elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    @testset "unsymmetric" begin
        A = rand(elty, n, n)
        dA = CuArray(A)
        dA⁻¹ = inv(dA)
        dI = dA * dA⁻¹
        @test Array(dI) ≈ I

        @test_throws SingularException inv(CuArray(elty[1 2; 2 4]))
    end

    # inv(::Symmetric) goes through cuSOLVER's 64-bit generic sytrs, which requires
    # cuSOLVER 11 or later
    if cuSOLVER.version() >= v"11"
        @testset "symmetric" begin
            A = rand(elty, n, n)
            A = A + transpose(A)
            dA = Symmetric(CuArray(A))
            dA⁻¹ = inv(dA)
            dI = dA.data * dA⁻¹
            @test Array(dI) ≈ I

            for uplo in (:U, :L)
                @test_throws SingularException inv(Symmetric(CuArray(elty[1 2; 2 4]), uplo))
            end
        end
    end
end

@testset "lu elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    A = CuArray(rand(elty, m, m))
    F = lu(A)
    @test F.L*F.U ≈ A[F.p, :]

    @test_throws LinearAlgebra.SingularException lu(CUDACore.zeros(elty, n, n))
end

@testset "lu ldiv! elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    A = rand(elty, m, m)
    B = rand(elty, m, m)
    A_d = CuArray(A)
    B_d = CuArray(B)
    lu_cpu = lu(A)
    lu_gpu = lu(A_d)
    @test ldiv!(lu_cpu, B) ≈ collect(ldiv!(lu_gpu, B_d))
end

@testset "lu large" begin
    A = CuMatrix(rand(1024, 1024))
    lua = lu(A)
    @test Matrix(lua.L) * Matrix(lua.U) ≈ Matrix(lua.P) * Matrix(A)

    A = CuMatrix(rand(1024, 512))
    lua = lu(A)
    @test Matrix(lua.L) * Matrix(lua.U) ≈ Matrix(lua.P) * Matrix(A)

    A = CuMatrix(rand(512, 1024))
    lua = lu(A)
    @test Matrix(lua.L) * Matrix(lua.U) ≈ Matrix(lua.P) * Matrix(A)
end

@testset "lu promotion from elty = $elty" for elty in [Float16, ComplexF16, Int32, Int64, Complex{Int32}, Complex{Int64}]
    A = elty <: Complex ? elty.(complex.(rand(-4:4, n, n), rand(-4:4, n, n))) :
                          elty.(rand(-4:4, n, n))
    A += 4n*I   # diagonally dominant, so nonsingular
    d_A = CuArray(A)
    d_Af = promote_type(Float32, elty).(d_A)
    d_F = lu(d_A)
    @test eltype(d_F) == eltype(d_Af)
    @test d_F.factors == lu(d_Af).factors
    @test collect(d_F.L * d_F.U) ≈ A[d_F.p, :]
end
