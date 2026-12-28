using cuSPARSE
using LinearAlgebra, SparseArrays

@testset for elty in [Float32, Float64, ComplexF32, ComplexF64]
    m = 20
    k = 15
    n = 10
    nB = 2
    alpha = rand(elty)
    beta  = rand(elty)

    # mixed-eltype sparse/dense products (CUDA.jl#3128)
    if elty <: Real && cuSPARSE.version() >= v"11"
        eltya = complex(elty)
        eltyb = elty
        @testset "mixed-eltype sparse↔dense $SparseMatrixType" for
            SparseMatrixType in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)

            A = sprand(eltya, n, m, 0.5)
            B = rand(eltyb, m, k)
            b = rand(eltyb, m)
            dA = SparseMatrixType(A)
            dB = CuArray(B)
            db = CuArray(b)
            @test collect(dA * dB) ≈ A * B
            @test collect(dA * db) ≈ A * b

            # dense × sparse (reverse direction)
            Br = rand(eltyb, k, n)
            dBr = CuArray(Br)
            @test collect(dBr * dA) ≈ Br * A
        end
    end

    # integer and Bool inputs are converted to the output eltype (CUDA.jl#2072)
    if elty <: Real && cuSPARSE.version() >= v"11"
        @testset "$eltya inputs, $SparseMatrixType" for eltya in (Int, Bool),
            SparseMatrixType in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)

            vals = eltya == Bool ? [true] : [-3:-1; 1:3]
            function sprand_vals(dims...)
                S = similar(sprand(dims..., 0.5), eltya)
                nonzeros(S) .= rand(vals, nnz(S))
                return S
            end
            A = sprand_vals(n, m)
            B = rand(elty, m, k)
            b = rand(elty, m)
            dA = SparseMatrixType(A)
            @test collect(dA * CuArray(B)) ≈ A * B
            @test collect(dA * CuArray(b)) ≈ A * b

            C = rand(elty, n, k)
            dC = CuArray(C)
            mul!(dC, dA, CuArray(B), alpha, beta)
            @test collect(dC) ≈ alpha * A * B + beta * C

            Br = rand(elty, k, n)
            @test collect(CuArray(Br) * dA) ≈ Br * A

            # a non-float dense operand
            Af = sprand(elty, n, m, 0.5)
            Bi = Matrix{eltya}(rand(vals, m, k))
            dC = CuArray(zeros(elty, n, k))
            mul!(dC, SparseMatrixType(Af), CuArray(Bi))
            @test collect(dC) ≈ Af * Bi

            c = zeros(elty, n)
            b_spvec = sprand_vals(m)
            mul!(c, A, b_spvec)
            dc = CuArray(zeros(elty, n))
            mul!(dc, dA, CuSparseVector(b_spvec))
            @test collect(dc) ≈ c
            dc = CuArray(zeros(elty, k))
            mul!(dc, CuArray(transpose(B)), CuSparseVector(b_spvec))
            @test collect(dc) ≈ transpose(B) * b_spvec

            A2 = sprand_vals(m, k)
            dD = SparseMatrixType(spzeros(elty, n, k))
            mul!(dD, dA, SparseMatrixType(A2))
            @test collect(dD) ≈ A * A2
        end

        if cuSPARSE.version() >= v"12.5.1"
            @testset "Int inputs, CuSparseMatrixBSR" begin
                A = sparse([1, 2, 3, 3], [1, 2, 1, 3], [1, -2, 3, 1])
                B = rand(elty, 3, 2)
                dA = CuSparseMatrixBSR(A, 1)
                @test collect(dA * CuArray(B)) ≈ A * B
            end
        end
    end

    @testset "CuMatrix ops opa = $opa" for opa in (identity, transpose, adjoint)
        A_mv  = opa == identity ? rand(elty, n, m) : rand(elty, m, n)
        dA_mv = CuArray(A_mv)
        A     = opa == identity ? rand(elty, m, k) : rand(elty, k, m)
        dA    = CuArray(A)
        @testset "CuMatrix * CuSparseVector" begin
            elty <: Complex && opa == adjoint && continue
            b_vec  = sprand(elty, m, 0.5)
            db_vec = CuSparseVector(b_vec)
            c_vec  = rand(elty, n)
            dc_vec = CuArray(c_vec)
            @testset "A * b" begin
                c  = opa(A_mv) * b_vec
                dc = opa(dA_mv) * db_vec
                @test c ≈ collect(dc)
            end
            @testset "mul!(c, A, b)" begin
                mul!(c_vec, opa(A_mv), b_vec, alpha, beta)
                mul!(dc_vec, opa(dA_mv), db_vec, alpha, beta)
                @test c_vec ≈ collect(dc_vec)
            end
        end
        @testset "opb = $opb" for opb in (identity, transpose, adjoint)
            cuSPARSE.version() < v"11" && continue # row-major SpMM
            B  = opb == identity ? sprand(elty, k, n, 0.2) : sprand(elty, n, k, 0.2)
            for SparseMatrixType in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
                # dense times sparse is evaluated as the transposed sparse-times-dense
                # product, which models a CSR matrix as a transposed CSC one; its adjoint
                # needs native CSC support (cuSPARSE 12+)
                SparseMatrixType == CuSparseMatrixCSR && elty <: Complex && opb == adjoint &&
                    cuSPARSE.version() < v"12.0" && continue
                dB = SparseMatrixType(B)
                @testset "CuMatrix * $SparseMatrixType" begin
                    @testset "A * B" begin
                        C  = opa(A) * opb(B)
                        dC = opa(dA) * opb(dB)
                        @test C ≈ collect(dC)
                    end
                    @testset "mul!(C, A, B)" begin
                        C  = rand(elty, m, n)
                        dC = CuArray(C)
                        mul!(C, opa(A), opb(B), alpha, beta)
                        mul!(dC, opa(dA), opb(dB), alpha, beta)
                        @test C ≈ collect(dC)
                    end
                end
            end
        end
    end

    @testset "Sparse matrix ops opa = $opa" for opa in (identity, transpose, adjoint)
        geam_A = opa == identity ? sprand(elty, n, m, 0.2) : sprand(elty, m, n, 0.2)
        A      = opa == identity ? sprand(elty, m, k, 0.2) : sprand(elty, k, m, 0.2)
        b_vec  = rand(elty, m)
        db_vec = CuArray(b_vec)
        b_spvec = sprand(elty, m, 0.5)
        db_spvec = CuSparseVector(b_spvec)
        @testset "opb = $opb" for opb in (identity, transpose, adjoint)
            geam_B   = opb == identity ? sprand(elty, n, m, 0.5) : sprand(elty, m, n, 0.5)
            B        = opb == identity ? sprand(elty, k, n, 0.5) : sprand(elty, n, k, 0.5)
            B_dense  = opb == identity ? rand(elty, k, n) : rand(elty, n, k)
            dB_dense = CuArray(B_dense)
            @testset "type = $SparseMatrixType" for SparseMatrixType in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO, CuSparseMatrixBSR)
                # the adjoint of a complex CSC matrix needs native CSC support (cuSPARSE 12+)
                adjoint_csc = SparseMatrixType == CuSparseMatrixCSC && elty <: Complex &&
                              opa == adjoint && cuSPARSE.version() < v"12.0"
                dA = (SparseMatrixType == CuSparseMatrixBSR) ? SparseMatrixType(A,1) : SparseMatrixType(A)
                dB = (SparseMatrixType == CuSparseMatrixBSR) ? SparseMatrixType(B,1) : SparseMatrixType(B)
                if SparseMatrixType != CuSparseMatrixBSR
                    d_geam_A = SparseMatrixType(geam_A)
                    d_geam_B = SparseMatrixType(geam_B)
                    # comparing against the CPU result requires densifying the GPU one
                    if dense_conversion(elty, SparseMatrixType)
                        @testset "A ± B" begin
                            C  = opa(geam_A) + opb(geam_B)
                            dC = opa(d_geam_A) + opb(d_geam_B)
                            @test C ≈ collect(dC)

                            C  = opa(geam_A) - opb(geam_B)
                            dC = opa(d_geam_A) - opb(d_geam_B)
                            @test C ≈ collect(dC)
                            if opa == opb == identity && SparseMatrixType != CuSparseMatrixCOO
                                C  = alpha * geam_A + beta * geam_B
                                dC = geam(alpha, d_geam_A, beta, d_geam_B)
                                @test C ≈ collect(dC)
                            end
                        end
                    end

                    # sparse times sparse goes through SpGEMM, part of the generic API
                    # introduced in cuSPARSE 11.0
                    if cuSPARSE.version() >= v"11"
                        @testset "A * B" begin
                            C  = opa(A) * opb(B)
                            dC = opa(dA) * opb(dB)
                            @test C ≈ collect(dC)
                            if opa == opb == identity
                                mul!(dC, opa(dA), opb(dB), 3, 3.2)
                                C = 3.2 * C + 3 * opa(A) * opb(B)
                                @test collect(dC) ≈ C

                                # the output's number of non-zeros changes
                                dD = SparseMatrixType(spzeros(elty, m, n))
                                mul!(dD, dA, dB)
                                @test collect(dD) ≈ A * B
                            end
                        end
                    end
                    if !adjoint_csc
                        @testset "A * CuVector" begin
                            @testset "A * b" begin
                                c = opa(geam_A) * b_vec
                                dc = opa(d_geam_A) * db_vec
                                @test c ≈ collect(dc)
                            end
                            @testset "mul!(c, A, b)" begin
                                c = rand(elty, n)
                                dc = CuArray(c)

                                mul!(c, opa(geam_A), b_vec, alpha, beta)
                                mul!(dc, opa(d_geam_A), db_vec, alpha, beta)
                                @test c ≈ collect(dc)
                            end
                        end
                    end
                    # the sparse vector operand is densified with `cusparseScatter`,
                    # also cuSPARSE 11.0
                    if !adjoint_csc && cuSPARSE.version() >= v"11"
                        @testset "A * CuSparseVector" begin
                            @testset "A * b" begin
                                c  = opa(geam_A) * b_spvec
                                dc = opa(d_geam_A) * db_spvec
                                @test c ≈ collect(dc)
                            end
                            @testset "mul!(c, A, b)" begin
                                c = rand(elty, n)
                                dc = CuArray(c)
                                mul!(c, opa(geam_A), b_spvec, alpha, beta)
                                mul!(dc, opa(d_geam_A), db_spvec, alpha, beta)
                                @test c ≈ collect(dc)
                            end
                        end
                    end
                end
                # end of BSR exclusion
                @testset "CuSparseMatrix * CuMatrix $elty" begin
                    (cuSPARSE.version() < v"12.5.1") && (SparseMatrixType == CuSparseMatrixBSR) && continue
                    (opa != identity) && (SparseMatrixType == CuSparseMatrixBSR) && continue
                    adjoint_csc && continue
                    cuSPARSE.version() < v"11" && opb != identity && SparseMatrixType != CuSparseMatrixCOO && continue
                    @testset "A * B" begin
                        C  = opa(A) * opb(B_dense)
                        dC = opa(dA) * opb(dB_dense)
                        @test C ≈ collect(dC)
                    end
                    @testset "mul!(C, A, B)" begin
                        C  = rand(elty, m, n)
                        dC = CuArray(C)
                        mul!(C, opa(A), opb(B_dense), alpha, beta)
                        mul!(dC, opa(dA), opb(dB_dense), alpha, beta)
                        @test C ≈ collect(dC)
                    end
                end
            end
        end
    end

    @testset "A ± HermOrSym(B) (CUDA.jl#3043)" begin
        A = sprand(elty, n, n, 0.3)
        B = sprand(elty, n, n, 0.3)
        @testset "$SparseMatrixType" for SparseMatrixType in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
            # comparing against the CPU result requires densifying the GPU one
            dense_conversion(elty, SparseMatrixType) || continue
            dA = SparseMatrixType(A)
            dB = SparseMatrixType(B)
            for wrap in (Symmetric, Hermitian), uplo in (:U, :L),
                opa in (identity, transpose, adjoint), op in (+, -)

                @test collect(op(opa(dA), wrap(dB, uplo))) ≈ op(opa(A), wrap(B, uplo))
                @test collect(op(wrap(dB, uplo), opa(dA))) ≈ op(wrap(B, uplo), opa(A))
            end
        end
    end

    @testset "products with HermOrSym operands (CUDA.jl#2572)" begin
        # non-symmetric, so that ignoring the wrapper changes the result
        A = sprand(elty, n, n, 0.3)
        D = rand(elty, n, n)
        x = rand(elty, n)
        X = rand(elty, n, nB)
        Xr = rand(elty, nB, n)
        s = sprand(elty, n, 0.5)
        dD, dx, dX, dXr, ds = CuArray(D), CuArray(x), CuArray(X), CuArray(Xr), CuSparseVector(s)
        @testset "$SparseMatrixType" for SparseMatrixType in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
            dA = SparseMatrixType(A)
            for wrap in (Symmetric, Hermitian), uplo in (:U, :L)
                # SparseArrays on 1.10 can't multiply some wrapped sparse matrices
                Aw = Matrix(wrap(A, uplo))
                @test collect(wrap(dA, uplo) * dx) ≈ Aw * x
                @test collect(wrap(dA, uplo) * ds) ≈ Aw * s
                @test collect(wrap(dA, uplo) * dX) ≈ Aw * X
                y = rand(elty, n)
                dy = CuArray(y)
                mul!(y, Aw, x, alpha, beta)
                mul!(dy, wrap(dA, uplo), dx, alpha, beta)
                @test collect(dy) ≈ y
                Y = rand(elty, n, nB)
                dY = CuArray(Y)
                mul!(Y, Aw, X, alpha, beta)
                mul!(dY, wrap(dA, uplo), dX, alpha, beta)
                @test collect(dY) ≈ Y
                if elty <: Real && cuSPARSE.version() >= v"11"
                    # the materialized operand still needs eltype promotion
                    Xc = rand(complex(elty), n, nB)
                    @test collect(wrap(dA, uplo) * CuArray(Xc)) ≈ Aw * Xc
                end

                # symmetric dense operands
                @test collect(dA * wrap(dD, uplo)) ≈ A * wrap(D, uplo)
                @test collect(wrap(dD, uplo) * ds) ≈ wrap(D, uplo) * s

                if cuSPARSE.version() >= v"11" # row-major SpMM
                    @test collect(dXr * wrap(dA, uplo)) ≈ Xr * Aw
                    @test collect(wrap(dD, uplo) * dA) ≈ wrap(D, uplo) * A
                end

                # comparing sparse results against the CPU requires densifying them
                if dense_conversion(elty, SparseMatrixType)
                    @test collect(wrap(dA, uplo) * dA) ≈ Aw * A
                    @test collect(dA * wrap(dA, uplo)) ≈ A * Aw
                end
            end
        end
        @testset "CuSparseMatrixBSR" begin
            dA = CuSparseMatrixBSR(CuSparseMatrixCSR(A), 2)
            for wrap in (Symmetric, Hermitian), uplo in (:U, :L)
                Aw = Matrix(wrap(A, uplo))
                @test collect(wrap(dA, uplo) * dx) ≈ Aw * x
                @test collect(wrap(dA, uplo) * dX) ≈ Aw * X
            end
        end
    end
end

# These accumulate in single precision with every version of cuSPARSE. The sums of integers are
# exact in single precision, but not in half precision, so the order of the terms doesn't matter.
@testset "$T matrix-vector products" for (T, W) in (Float16 => Float32, ComplexF16 => ComplexF32)
    values(n) = T <: Complex ? T.(rand(1:40, n), rand(1:40, n)) : T.(rand(1:63, n))
    A = sprand(50, 200, 0.5, values)
    x = T.(rand(1:3, 200))
    y = T.(rand(1:3, 50))
    for S in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
        dA = S(A)
        @test Array(dA * CuVector(x)) == T.(W.(A) * W.(x))
        for op in (transpose, adjoint)
            @test Array(op(dA) * CuVector(y)) == T.(op(W.(A)) * W.(y))
        end
    end
end
