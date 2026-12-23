@testset "bsrsv2" begin
    @testset for elty in [Float32,Float64,ComplexF32,ComplexF64]
        @testset "bsrsv2!" begin
            for unit_diag ∈ (false, true)
                diag = unit_diag ? 'U' : 'N'
                A = rand(elty,m,m)
                A = (unit_diag ? triu(A, 1) + I : triu(A))
                X = rand(elty,m)
                alpha = rand(elty)
                d_X = CuArray(X)
                d_A = CuSparseMatrixCSR(sparse(A))
                d_A = CuSparseMatrixBSR(d_A, blockdim)
                d_X = cuSPARSE.sv2!('N','U',diag,alpha,d_A,d_X)
                h_Y = collect(d_X)
                Y = A\(alpha * X)
                @test Y ≈ h_Y
                d_X = CuArray(rand(elty,n))
                @test_throws DimensionMismatch cuSPARSE.sv2!('N','U',diag,alpha,d_A,d_X)
                A = sparse(rand(elty,m,n))
                d_A = CuSparseMatrixCSR(A)
                d_A = CuSparseMatrixBSR(d_A, blockdim)
                @test_throws DimensionMismatch cuSPARSE.sv2!('N','U',diag,alpha,d_A,d_X)
            end
        end

        @testset "bsrsv2" begin
            for unit_diag ∈ (false, true)
                diag = unit_diag ? 'U' : 'N'
                A = rand(elty,m,m)
                A = (unit_diag ? triu(A, 1) + I : triu(A))
                Al = (unit_diag ? tril(A, -1) + I : tril(A))
                X = rand(elty,m)
                alpha = rand(elty)
                d_X = CuArray(X)
                d_Al = CuSparseMatrixCSR(sparse(Al))
                d_Al = CuSparseMatrixBSR(d_Al, blockdim)
                d_Y = cuSPARSE.sv2('N','L',diag,alpha,d_Al,d_X)
                h_Y = collect(d_Y)
                Y = Al\(alpha * X)
                @test Y ≈ h_Y
                d_A = CuSparseMatrixCSR(sparse(A))
                d_A = CuSparseMatrixBSR(d_A, blockdim)
                d_Y = cuSPARSE.sv2('N','U',diag,alpha,d_A,d_X)
                h_Y = collect(d_Y)
                Y = A\(alpha * X)
                @test Y ≈ h_Y
                UA = (unit_diag ? UnitUpperTriangular(d_A) : UpperTriangular(d_A))
                d_Y = UA\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ A\X
                #=d_Y = UpperTriangular(d_A)'\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ A'\X=#
                d_Y = transpose(UA)\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ transpose(A)\X
                LA = (unit_diag ? UnitLowerTriangular(d_A) : LowerTriangular(d_A))
                d_Y = LA\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ Al\X
                #=d_Y = LowerTriangular(d_A)'\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ A'\X=#
                d_Y = transpose(LA)\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ transpose(Al)\X
                A = sparse(rand(elty,m,n))
                d_A = CuSparseMatrixCSR(A)
                d_A = CuSparseMatrixBSR(d_A, blockdim)
                @test_throws DimensionMismatch cuSPARSE.sv2('N','U',diag,alpha,d_A,d_X)
            end
        end
    end
end

@testset "bsrsm2" begin
    @testset for elty in [Float32,Float64,ComplexF32,ComplexF64]
        @testset "bsrsm2!" begin
            for unit_diag ∈ (false, true)
                diag = unit_diag ? 'U' : 'N'
                A = rand(elty,m,m)
                A = (unit_diag ? triu(A, 1) + I : triu(A))
                X = rand(elty,m,m)
                alpha = rand(elty)
                d_X = CuArray(X)
                d_A = CuSparseMatrixCSR(sparse(A))
                d_A = CuSparseMatrixBSR(d_A, blockdim)
                d_X = cuSPARSE.sm2!('N','N','U',diag,alpha,d_A,d_X)
                h_Y = collect(d_X)
                Y = A\(alpha * X)
                @test Y ≈ h_Y
                d_X = CuArray(rand(elty,n,n))
                @test_throws DimensionMismatch cuSPARSE.sm2!('N','N','U',diag,alpha,d_A,d_X)
                A = sparse(rand(elty,m,n))
                d_A = CuSparseMatrixCSR(A)
                d_A = CuSparseMatrixBSR(d_A, blockdim)
                @test_throws DimensionMismatch cuSPARSE.sm2!('N','N','U',diag,alpha,d_A,d_X)
            end
        end

        @testset "bsrsm2" begin
            for unit_diag ∈ (false, true)
                diag = unit_diag ? 'U' : 'N'
                A = rand(elty,m,m)
                A = (unit_diag ? triu(A, 1) + I : triu(A))
                Al = (unit_diag ? tril(A, -1) + I : tril(A))
                X = rand(elty,m, m)
                alpha = rand(elty)
                d_X = CuArray(X)
                d_Al = CuSparseMatrixCSR(sparse(Al))
                d_Al = CuSparseMatrixBSR(d_Al, blockdim)
                d_Y = cuSPARSE.sm2('N','N','L',diag,alpha,d_Al,d_X)
                h_Y = collect(d_Y)
                Y = Al\(alpha * X)
                @test Y ≈ h_Y
                d_A = CuSparseMatrixCSR(sparse(A))
                d_A = CuSparseMatrixBSR(d_A, blockdim)
                d_Y = cuSPARSE.sm2('N','N','U',diag,alpha,d_A,d_X)
                h_Y = collect(d_Y)
                Y = A\(alpha * X)
                @test Y ≈ h_Y
                UA = (unit_diag ? UnitUpperTriangular(d_A) : UpperTriangular(d_A))
                d_Y = UA\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ A\X
                #=d_Y = UpperTriangular(d_A)'\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ A'\X=#
                d_Y = transpose(UA)\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ transpose(A)\X
                LA = (unit_diag ? UnitLowerTriangular(d_A) : LowerTriangular(d_A))
                d_Y = LA\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ Al\X
                #=d_Y = LowerTriangular(d_A)'\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ A'\X=#
                d_Y = transpose(LA)\d_X
                h_Y = collect(d_Y)
                @test h_Y ≈ transpose(Al)\X
                A = sparse(rand(elty,m,n))
                d_A = CuSparseMatrixCSR(A)
                d_A = CuSparseMatrixBSR(d_A, blockdim)
                @test_throws DimensionMismatch cuSPARSE.sm2('N','N','U',diag,alpha,d_A,d_X)
            end
        end
    end
end

@testset "BSR triangular solves with a zero on the diagonal" begin
    S = sparse(ones(4, 4))
    nonzeros(S) .= vec(triu(ones(4, 4)) + 3I)
    S.nzval[11] = 0     # keeps the entry at (3, 3)
    A = CuSparseMatrixBSR(CuSparseMatrixCSR(S), 2)
    x = CuArray(ones(4))
    X = CuArray(ones(4, 2))
    @test_throws "zero pivot" cuSPARSE.sv2('N', 'U', 'N', A, x)
    @test_throws "zero pivot" cuSPARSE.sm2('N', 'N', 'U', 'N', A, X)
    # a unit diagonal is not read
    T = UnitUpperTriangular(Array(S))
    @test Array(cuSPARSE.sv2('N', 'U', 'U', A, x)) ≈ T \ ones(4)
    @test Array(cuSPARSE.sm2('N', 'N', 'U', 'U', A, X)) ≈ T \ ones(4, 2)

    # a missing block is found before the right-hand side is overwritten
    A = CuSparseMatrixBSR(CuSparseMatrixCSR(sparse([1.0 1 1 1; 0 1 1 1; 0 0 0 0; 0 0 0 0])), 2)
    @test_throws "zero pivot" cuSPARSE.sv2!('N', 'U', 'N', 1, A, x)
    @test_throws "zero pivot" cuSPARSE.sm2!('N', 'N', 'U', 'N', 1, A, X)
    @test Array(x) == ones(4)
    @test Array(X) == ones(4, 2)
end

@testset "Triangular solves with partial blocks" begin
    # cuSPARSE solves for whole blocks, so would access X out of bounds
    A = CuSparseMatrixBSR(CuSparseMatrixCSR(sparse(triu(rand(5, 5)) + I)), 2)
    x = CuArray(rand(5))
    X = CuArray(rand(5, 5))
    for diag in ('N', 'U')
        @test_throws ArgumentError cuSPARSE.sv2('N', 'U', diag, A, x)
        for transX in ('N', 'T')
            @test_throws ArgumentError cuSPARSE.sm2('N', transX, 'U', diag, A, X)
        end
    end
    @test_throws ArgumentError UpperTriangular(A) \ x
    @test_throws ArgumentError UpperTriangular(A) \ X
end

@testset "Triangular solves -- CuSparseMatrixBSR" begin
    @testset "y = T \\ x -- $elty" for elty in (Float32, Float64, ComplexF32, ComplexF64)
        for (trans, op) in (('N', identity), ('T', transpose), ('C', adjoint))
            for uplo in ('L', 'U')
                for diag in ('N', 'U')
                    @testset "trans = $trans | uplo = $uplo | diag = $diag" begin
                        T = rand(elty,n,n)
                        T = uplo == 'L' ? tril(T) : triu(T)
                        T = diag == 'N' ? T : T - Diagonal(T) + I
                        T = sparse(T)
                        d_T = CuSparseMatrixBSR(CuSparseMatrixCSR(T), blockdim)
                        x = rand(elty,n)
                        d_x = CuVector{elty}(x)
                        d_y = cuSPARSE.sv2(trans, uplo, diag, d_T, d_x)
                        y = op(T) \ x
                        @test collect(d_y) ≈ y
                    end
                end
            end
        end

        @testset "Y = T \\ X -- $elty" for elty in (Float32, Float64, ComplexF32, ComplexF64)
            for (transT, opT) in (('N', identity), ('T', transpose), ('C', adjoint))
                for (transX, opX) in (('N', identity), ('T', transpose))
                    for uplo in ('L', 'U')
                        for diag in ('N', 'U')
                            @testset "transT = $transT | transX = $transX | uplo = $uplo | diag = $diag" begin
                                T = rand(elty,n,n)
                                T = uplo == 'L' ? tril(T) : triu(T)
                                T = diag == 'N' ? T : T - Diagonal(T) + I
                                T = sparse(T)
                                d_T = CuSparseMatrixBSR(CuSparseMatrixCSR(T), blockdim)
                                X = transX == 'N' ? rand(elty,n,p) : rand(elty,p,n)
                                d_X = CuMatrix{elty}(X)
                                d_Y = cuSPARSE.sm2(transT, transX, uplo, diag, d_T, d_X)
                                Y = opT(T) \ opX(X)
                                @test collect(d_Y) ≈ (transX == 'N' ? Y : transpose(Y))
                            end
                        end
                    end
                end
            end
        end
    end
end
