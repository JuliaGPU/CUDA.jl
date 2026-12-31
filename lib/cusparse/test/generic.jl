using Adapt
using cuSPARSE
using SparseArrays
using LinearAlgebra

# multiplying a real matrix with complex vectors needs the mixed-precision SpMV of cuSPARSE 11
if cuSPARSE.version() >= v"11"
@testset "generic mv!" for T in [Float32, Float64]
    m = 10
    A = sprand(T, m, m, 0.1)
    x = rand(Complex{T}, m)
    y = similar(x)
    dx = adapt(CuArray, x)
    dy = adapt(CuArray, y)

    dA = adapt(CuArray, A)
    mv!('N', one(T), dA, dx, zero(T), dy)
    @test Array(dy) ≈ A * x

    dA = CuSparseMatrixCSR(dA)
    mv!('N', one(T), dA, dx, zero(T), dy)
    @test Array(dy) ≈ A * x

    A_bad = sprand(T, m+1, m, 0.1)
    dA_bad = adapt(CuArray, A_bad)
    @test_throws DimensionMismatch("Y must have length $(m+1), but has length $m") mv!('N', one(T), dA_bad, dx, zero(T), dy)

    A_bad = sprand(T, m, m+1, 0.1)
    dA_bad = adapt(CuArray, A_bad)
    @test_throws DimensionMismatch("X must have length $(m+1), but has length $m") mv!('N', one(T), dA_bad, dx, zero(T), dy)
end
end

SPMV_ALGOS = Dict(CuSparseMatrixCSC => [cuSPARSE.CUSPARSE_SPMV_ALG_DEFAULT],
                  CuSparseMatrixCSR => [cuSPARSE.CUSPARSE_SPMV_ALG_DEFAULT,
                                        cuSPARSE.CUSPARSE_SPMV_CSR_ALG1,
                                        cuSPARSE.CUSPARSE_SPMV_CSR_ALG2],
                  CuSparseMatrixCOO => [cuSPARSE.CUSPARSE_SPMV_ALG_DEFAULT,
                                        cuSPARSE.CUSPARSE_SPMV_COO_ALG1,
                                       ],
                 )

SPMM_ALGOS = Dict(CuSparseMatrixCSC => [cuSPARSE.CUSPARSE_SPMM_ALG_DEFAULT],
                  CuSparseMatrixCSR => [cuSPARSE.CUSPARSE_SPMM_ALG_DEFAULT,
                                        cuSPARSE.CUSPARSE_SPMM_CSR_ALG1],
                  CuSparseMatrixCOO => [cuSPARSE.CUSPARSE_SPMM_ALG_DEFAULT,
                                        cuSPARSE.CUSPARSE_SPMM_COO_ALG1]
                 )

# cuSPARSE 10.x only knows about the algorithms above; its COO_ALG2 and COO_ALG3
# equivalents reject part of the type and operation combinations tested here.
if cuSPARSE.version() >= v"11"
    append!(SPMM_ALGOS[CuSparseMatrixCSR], (cuSPARSE.CUSPARSE_SPMM_CSR_ALG2,
                                            cuSPARSE.CUSPARSE_SPMM_CSR_ALG3))
    append!(SPMM_ALGOS[CuSparseMatrixCOO], (cuSPARSE.CUSPARSE_SPMM_COO_ALG3,
                                            cuSPARSE.CUSPARSE_SPMM_COO_ALG4))
end

if cuSPARSE.version() >= v"12.1.3"
    push!(SPMV_ALGOS[CuSparseMatrixCOO], cuSPARSE.CUSPARSE_SPMV_COO_ALG2)
end

if cuSPARSE.version() >= v"12.5.1"
    SPMM_ALGOS[CuSparseMatrixBSR] = [cuSPARSE.CUSPARSE_SPMM_ALG_DEFAULT,
                                     cuSPARSE.CUSPARSE_SPMM_BSR_ALG1]
end

if cuSPARSE.version() >= v"12.6.3"
    SPMV_ALGOS[CuSparseMatrixBSR] = [cuSPARSE.CUSPARSE_SPMV_ALG_DEFAULT,
                                     cuSPARSE.CUSPARSE_SPMV_BSR_ALG1]
end

for SparseMatrixType in keys(SPMV_ALGOS)
    @testset "$SparseMatrixType -- mv! algo=$algo" for algo in SPMV_ALGOS[SparseMatrixType]
        @testset "mv! $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
            @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                SparseMatrixType == CuSparseMatrixCSC && T <: Complex && transa == 'C' && continue
                (SparseMatrixType == CuSparseMatrixBSR) && (transa != 'N') && continue
                A = sprand(T, 20, 10, 0.1)
                B = transa == 'N' ? rand(T, 10) : rand(T, 20)
                C = transa == 'N' ? rand(T, 20) : rand(T, 10)
                # BSR generic SpMV does not support block dim 1
                dA = SparseMatrixType == CuSparseMatrixBSR ? SparseMatrixType(A, 2) : SparseMatrixType(A)
                dB = CuArray(B)
                dC = CuArray(C)

                alpha = rand(T)
                beta = rand(T)
                mv!(transa, alpha, dA, dB, beta, dC, algo)
                @test alpha * opa(A) * B + beta * C ≈ collect(dC)
            end
        end
    end
end

for SparseMatrixType in keys(SPMM_ALGOS)
    @testset "$SparseMatrixType * CuMatrix -- mm! algo=$algo" for algo in SPMM_ALGOS[SparseMatrixType]
        @testset "mm! $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
            @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                @testset "transb = $transb" for (transb, opb) in [('N', identity), ('T', transpose), ('C', adjoint)]
                    cuSPARSE.version() < v"12.5.8" && algo == cuSPARSE.CUSPARSE_SPMM_CSR_ALG3 && (transa != 'N' || transb != 'N') && continue
                    algo == cuSPARSE.CUSPARSE_SPMM_CSR_ALG3 && transa != 'N' && continue # https://docs.nvidia.com/cuda/cusparse/index.html#cusparsespmm: CSR_ALG3 supports only 'NON_TRANSPOSE'
                    algo == cuSPARSE.CUSPARSE_SPMM_CSR_ALG3 && transb == 'C' && continue # https://docs.nvidia.com/cuda/cusparse/index.html#cusparsespmm: CSR_ALG3 does not support 'CONJUGATE_TRANSPOSE'
                    (SparseMatrixType == CuSparseMatrixBSR) && (transa != 'N') && continue
                    # the adjoint of a complex CSC matrix needs native CSC support (cuSPARSE 12+)
                    SparseMatrixType == CuSparseMatrixCSC && T <: Complex && transa == 'C' && cuSPARSE.version() < v"12.0" && continue
                    cuSPARSE.version() < v"11" && transb != 'N' && SparseMatrixType != CuSparseMatrixCOO && continue
                    A = sprand(T, 10, 10, 0.1)
                    B = transb == 'N' ? rand(T, 10, 2) : rand(T, 2, 10)
                    Bt = collect(transpose(B))
                    C = rand(T, 10, 2)
                    Ct = collect(transpose(C))
                    dA = SparseMatrixType == CuSparseMatrixBSR ? SparseMatrixType(A,1) : SparseMatrixType(A)
                    dB = CuArray(B)
                    dBt = CuArray(Bt)

                    alpha = rand(T)
                    beta = rand(T)

                    dC = CuArray(C)
                    mm!(transa, transb, alpha, dA, dB, beta, dC, algo)
                    @test alpha * opa(A) * opb(B) + beta * C ≈ collect(dC)

                    cuSPARSE.version() < v"11" && continue
                    dCt = CuArray(Ct)
                    mm!(transa, transb, alpha, dA, transpose(dBt), beta, transpose(dCt), algo)
                    @test alpha * opa(A) * opb(B) + beta * C ≈ transpose(collect(dCt))

                    cuSPARSE.version() < v"12.5.8" && continue
                    dC = CuArray(C)
                    mm!(transa, transb, alpha, dA, transpose(dBt), beta, dC, algo)
                    @test alpha * opa(A) * opb(B) + beta * C ≈ collect(dC)

                    dCt = CuArray(Ct)
                    mm!(transa, transb, alpha, dA, dB, beta, transpose(dCt), algo)
                    @test alpha * opa(A) * opb(B) + beta * C ≈ transpose(collect(dCt))
                end
            end
        end
    end
end

# Float16 must use Float32 as accumulation type, which is the only configuration
# supported by cuSPARSE (same for ComplexF16).
@testset "Float16 mm! (Float32 accumulation type)" begin
    @testset "$T -- $SparseMatrixType" for (T, SparseMatrixTypes) in
        (Float16 => (CuSparseMatrixCSR, CuSparseMatrixCOO), ComplexF16 => (CuSparseMatrixCOO,)),
        SparseMatrixType in SparseMatrixTypes

        # mixed-precision SpMM for 16-bit complex numbers needs cuSPARSE 11.7.2
        T == ComplexF16 && cuSPARSE.version() < v"11.7.2" && continue

        refT = T <: Complex ? ComplexF32 : Float32
        A = sprand(T, 10, 10, 0.3)
        B = rand(T, 10, 4)
        C = rand(T, 10, 4)
        dA = SparseMatrixType(A)
        dB = CuArray(B)
        dC = CuArray(C)

        alpha = T(2)
        beta = T(3)
        mm!('N', 'N', alpha, dA, dB, beta, dC)

        Cref = refT(alpha) .* (refT.(A) * refT.(B)) .+ refT(beta) .* refT.(C)
        @test collect(dC) ≈ Cref rtol=2e-3
    end
end

# Algorithms for CSC and CSR matrices are swapped
SPMM_ALGOS = Dict(CuSparseMatrixBSR => [cuSPARSE.CUSPARSE_SPMM_ALG_DEFAULT],
                  CuSparseMatrixCSR => [cuSPARSE.CUSPARSE_SPMM_ALG_DEFAULT],
                  CuSparseMatrixCSC => [cuSPARSE.CUSPARSE_SPMM_ALG_DEFAULT,
                                        cuSPARSE.CUSPARSE_SPMM_CSR_ALG1],
                  CuSparseMatrixCOO => [cuSPARSE.CUSPARSE_SPMM_ALG_DEFAULT,
                                        cuSPARSE.CUSPARSE_SPMM_COO_ALG1])

# cuSPARSE 10.x only knows about the algorithms above; its COO_ALG2 and COO_ALG3
# equivalents reject part of the type and operation combinations tested here.
if cuSPARSE.version() >= v"11"
    append!(SPMM_ALGOS[CuSparseMatrixCSC], (cuSPARSE.CUSPARSE_SPMM_CSR_ALG2,
                                            cuSPARSE.CUSPARSE_SPMM_CSR_ALG3))
    append!(SPMM_ALGOS[CuSparseMatrixCOO], (cuSPARSE.CUSPARSE_SPMM_COO_ALG2,
                                            cuSPARSE.CUSPARSE_SPMM_COO_ALG3,
                                            cuSPARSE.CUSPARSE_SPMM_COO_ALG4))
end

for SparseMatrixType in keys(SPMM_ALGOS)
    cuSPARSE.version() < v"11" && continue # dense * sparse uses row-major SpMM
    (SparseMatrixType == CuSparseMatrixBSR) && continue
    @testset "CuMatrix * $SparseMatrixType -- mm! algo=$algo" for algo in SPMM_ALGOS[SparseMatrixType]
        @testset "$T" for T in [Float32, Float64, ComplexF32, ComplexF64]
            @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                @testset "transb = $transb" for (transb, opb) in [('N', identity), ('T', transpose), ('C', adjoint)]
                    cuSPARSE.version() < v"12.5.8" && algo == cuSPARSE.CUSPARSE_SPMM_CSR_ALG3 && continue
                    algo == cuSPARSE.CUSPARSE_SPMM_CSR_ALG3 && transb != 'N' && continue # https://docs.nvidia.com/cuda/cusparse/index.html#cusparsespmm: CSR_ALG3 supports only 'NON_TRANSPOSE'
                    algo == cuSPARSE.CUSPARSE_SPMM_CSR_ALG3 && transa == 'C' && continue # https://docs.nvidia.com/cuda/cusparse/index.html#cusparsespmm: CSR_ALG3 does not support 'CONJUGATE_TRANSPOSE'
                    # a CSR matrix is modelled as a transposed CSC one here, whose adjoint
                    # needs native CSC support (cuSPARSE 12+)
                    SparseMatrixType == CuSparseMatrixCSR && T <: Complex && transb == 'C' && cuSPARSE.version() < v"12.0" && continue
                    A = rand(T, 10, 10)
                    B = transb == 'N' ? sprand(T, 10, 5, 0.5) : sprand(T, 5, 10, 0.5)
                    C = rand(T, 10, 5)
                    dA = CuArray(A)
                    dB = SparseMatrixType(B)
                    dC = CuArray(C)

                    alpha = rand(T)
                    beta = rand(T)
                    mm!(transa, transb, alpha, dA, dB, beta, dC, algo)
                    @test alpha * opa(A) * opb(B) + beta * C ≈ collect(dC)

                    # add tests for very small matrices (see #2296)
                    # skip conjugate transpose - causes errors with 1x1 matrices
                    cuSPARSE.version() < v"12.6.3" && algo == cuSPARSE.CUSPARSE_SPMM_CSR_ALG3 && continue
                    transa == 'C' && continue
                    A = rand(T, 1, 1)
                    B = sprand(T, 1, 1, 1.)
                    C = rand(T, 1, 1)
                    dA = CuArray(A)
                    dB = SparseMatrixType(B)
                    dC = CuArray(C)

                    alpha = rand(T)
                    beta = rand(T)
                    mm!(transa, transb, alpha, dA, dB, beta, dC, algo)
                    @test alpha * opa(A) * opb(B) + beta * C ≈ collect(dC)
                end
            end
        end
    end
end

SPSV_ALGOS = Dict(CuSparseMatrixCSC => [cuSPARSE.CUSPARSE_SPSV_ALG_DEFAULT],
                  CuSparseMatrixCSR => [cuSPARSE.CUSPARSE_SPSV_ALG_DEFAULT],
                  CuSparseMatrixCOO => [cuSPARSE.CUSPARSE_SPSV_ALG_DEFAULT])

SPSM_ALGOS = Dict(CuSparseMatrixCSC => [cuSPARSE.CUSPARSE_SPSM_ALG_DEFAULT],
                  CuSparseMatrixCSR => [cuSPARSE.CUSPARSE_SPSM_ALG_DEFAULT],
                  CuSparseMatrixCOO => [cuSPARSE.CUSPARSE_SPSM_ALG_DEFAULT])

for SparseMatrixType in [CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO]
    # the generic SpSV API was introduced in cuSPARSE 11.5
    if cuSPARSE.version() >= v"11.5"
        @testset "$SparseMatrixType -- sv! algo=$algo" for algo in SPSV_ALGOS[SparseMatrixType]
            @testset "sv! $T" for T in [Float64, ComplexF64]
                @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                    # adjoint of a complex CSC matrix needs native CSC support (cuSPARSE 12.8.1+)
                    SparseMatrixType == CuSparseMatrixCSC && T <: Complex && transa == 'C' && cuSPARSE.version() < v"12.8.1" && continue
                    @testset "uplo = $uplo" for uplo in ('L', 'U')
                        @testset "diag = $diag" for diag in ('U', 'N')
                            A = rand(T, 10, 10)
                            A = uplo == 'L' ? tril(A) : triu(A)
                            A = diag == 'U' ? A - Diagonal(A) + I : A
                            A = sparse(A)
                            dA = SparseMatrixType(A)
                            B = rand(T, 10)
                            C = rand(T, 10)
                            dB = CuArray(B)
                            dC = CuArray(C)
                            alpha = rand(T)
                            sv!(transa, uplo, diag, alpha, dA, dB, dC, algo)
                            @test opa(A) \ (alpha * B) ≈ collect(dC)
                        end
                    end
                end
            end
        end
    end

    # the generic SpSM API was introduced in cuSPARSE 11.6
    if cuSPARSE.version() >= v"11.6"
        @testset "$SparseMatrixType -- sm! algo=$algo" for algo in SPSM_ALGOS[SparseMatrixType]
            @testset "sm! $T" for T in [Float64, ComplexF64]
                @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                    # adjoint of a complex CSC matrix needs native CSC support (cuSPARSE 12.8.1+)
                    SparseMatrixType == CuSparseMatrixCSC && T <: Complex && transa == 'C' && cuSPARSE.version() < v"12.8.1" && continue
                    @testset "transb = $transb" for (transb, opb) in [('N', identity), ('T', transpose)]
                        @testset "uplo = $uplo" for uplo in ('L', 'U')
                            @testset "diag = $diag" for diag in ('U', 'N')
                                A = rand(T, 10, 10)
                                A = uplo == 'L' ? tril(A) : triu(A)
                                A = diag == 'U' ? A - Diagonal(A) + I : A
                                A = sparse(A)
                                dA = SparseMatrixType(A)
                                B = transb == 'N' ? rand(T, 10, 2) : rand(T, 2, 10)
                                C = rand(T, 10, 2)
                                dB = CuArray(B)
                                dC = CuArray(C)
                                alpha = rand(T)
                                sm!(transa, transb, uplo, diag, alpha, dA, dB, dC, algo)
                                @test opa(A) \ (alpha * opb(B)) ≈ collect(dC)
                            end
                        end
                    end
                end
            end
        end
    end
end

fmt = Dict(CuSparseMatrixCSC => :csc,
           CuSparseMatrixCSR => :csr,
           CuSparseMatrixCOO => :coo)

for SparseMatrixType in [CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO]
    # conversions from and to COO need the generic API, introduced in cuSPARSE 11.3
    SparseMatrixType == CuSparseMatrixCOO && cuSPARSE.version() < v"11.3" && continue

    @testset "$SparseMatrixType -- densetosparse algo=$algo" for algo in [cuSPARSE.CUSPARSE_DENSETOSPARSE_ALG_DEFAULT]
        @testset "densetosparse $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
            A_sparse = sprand(T, 10, 20, 0.5)
            A_dense = Matrix{T}(A_sparse)
            dA_dense = CuMatrix{T}(A_dense)
            dA_sparse = cuSPARSE.densetosparse(dA_dense, fmt[SparseMatrixType], 'O', algo)
            @test A_sparse ≈ collect(dA_sparse)
            @test_throws ArgumentError("Format :bad not available, use :csc, :csr or :coo.")  cuSPARSE.densetosparse(dA_dense, :bad, 'O', algo)
        end
    end
    @testset "$SparseMatrixType -- sparsetodense algo=$algo" for algo in [cuSPARSE.CUSPARSE_SPARSETODENSE_ALG_DEFAULT]
        @testset "sparsetodense $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
            A_dense = rand(T, 10, 20)
            A_sparse = sparse(A_dense)
            dA_sparse = SparseMatrixType(A_sparse)
            dA_dense = cuSPARSE.sparsetodense(dA_sparse, 'O', algo)
            @test A_dense ≈ collect(dA_dense)
        end
    end
end

@testset "vv! $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
    @testset "transx = $transx" for (transx, opx) in [('N', identity), ('C', conj)]
        T <: Real && transx == 'C' && continue
        X = sprand(T, 20, 0.5)
        dX = CuSparseVector{T}(X)
        Y = rand(T, 20)
        dY = CuVector{T}(Y)
        result = vv!(transx, dX, dY)
        @test sum(opx(X[i]) * Y[i] for i=1:20) ≈ result
    end
end

# the generic sparse-vector routines were introduced in cuSPARSE 11
if cuSPARSE.version() >= v"11"
    @testset "gather! $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
        X = sprand(T, 20, 0.5)
        dX = CuSparseVector{T}(X)
        Y = rand(T, 20)
        dY = CuVector{T}(Y)
        cuSPARSE.gather!(dX, dY)
        Z = copy(X)
        for i = 1:nnz(X)
            Z[X.nzind[i]] = Y[X.nzind[i]]
        end
        @test Z ≈ sparse(collect(dX))
    end

    @testset "scatter! $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
        X = sprand(T, 20, 0.5)
        dX = CuSparseVector{T}(X)
        Y = rand(T, 20)
        dY = CuVector{T}(Y)
        cuSPARSE.scatter!(dY, dX)
        Z = copy(Y)
        for i = 1:nnz(X)
            Z[X.nzind[i]] = X.nzval[i]
        end
        @test Z ≈ collect(dY)
    end

    @testset "axpby! $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
        X = sprand(T, 20, 0.5)
        dX = CuSparseVector{T}(X)
        Y = rand(T, 20)
        dY = CuVector{T}(Y)
        alpha = rand(T)
        beta = rand(T)
        cuSPARSE.axpby!(alpha, dX, beta, dY)
        @test alpha * X + beta * Y ≈ collect(dY)
    end

    @testset "rot! $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
        X = sprand(T, 20, 0.5)
        dX = CuSparseVector{T}(X)
        Y = rand(T, 20)
        dY = CuVector{T}(Y)
        c = rand(T)
        s = rand(T)
        cuSPARSE.rot!(dX, dY, c, s)
        W = copy(X)
        Z = copy(Y)
        for i = 1:nnz(X)
            W[X.nzind[i]] =  c * X.nzval[i] + s * Y[X.nzind[i]]
            Z[X.nzind[i]] = -s * X.nzval[i] + c * Y[X.nzind[i]]
        end
        @test W ≈ collect(dX)
        @test Z ≈ collect(dY)
    end
end

SPGEMM_ALGOS = Dict(CuSparseMatrixCSR => [cuSPARSE.CUSPARSE_SPGEMM_DEFAULT],
                    CuSparseMatrixCSC => [cuSPARSE.CUSPARSE_SPGEMM_DEFAULT])
if cuSPARSE.version() >= v"12.0"
    append!(SPGEMM_ALGOS[CuSparseMatrixCSR], (cuSPARSE.CUSPARSE_SPGEMM_ALG1,
                                              cuSPARSE.CUSPARSE_SPGEMM_ALG2,
                                              cuSPARSE.CUSPARSE_SPGEMM_ALG3))
    append!(SPGEMM_ALGOS[CuSparseMatrixCSC], (cuSPARSE.CUSPARSE_SPGEMM_ALG1,
                                              cuSPARSE.CUSPARSE_SPGEMM_ALG2,
                                              cuSPARSE.CUSPARSE_SPGEMM_ALG3))
end
# Algorithms cuSPARSE.CUSPARSE_SPGEMM_CSR_ALG_DETERMINITIC and
# cuSPARSE.CUSPARSE_SPGEMM_CSR_ALG_NONDETERMINITIC are dedicated to the cusparseSpGEMMreuse routine.

# the generic SpGEMM API was introduced in cuSPARSE 11
if cuSPARSE.version() >= v"11"
    for SparseMatrixType in keys(SPGEMM_ALGOS)
        @testset "$SparseMatrixType -- gemm -- gemm! algo=$algo" for algo in SPGEMM_ALGOS[SparseMatrixType]
            @testset "gemm -- gemm! $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
                @testset "transa = $transa" for (transa, opa) in [('N', identity)]
                    @testset "transb = $transb" for (transb, opb) in [('N', identity)]
                        A = sprand(T,25,10,0.2)
                        B = sprand(T,10,35,0.3)
                        dA = SparseMatrixType(A)
                        dB = SparseMatrixType(B)
                        alpha = rand(T)
                        C = alpha * opa(A) * opb(B)
                        dC = gemm(transa, transb, alpha, dA, dB, algo)
                        @test C ≈ SparseMatrixCSC(dC)

                        beta = rand(T)
                        gamma = rand(T)
                        D = gamma * opa(A) * opa(B) + beta * C

                        dD = gemm(transa, transb, gamma, dA, dB, beta, dC, algo, same_pattern=true)
                        @test D ≈ SparseMatrixCSC(dD)

                        gemm!(transa, transb, gamma, dA, dB, beta, dC, algo)
                        @test D ≈ SparseMatrixCSC(dC)

                        E = sprand(T,25,35,0.1)
                        dE = SparseMatrixType(E)
                        F = alpha * opa(A) * opb(B) + beta * E
                        dF = gemm(transa, transb, alpha, dA, dB, beta, dE, algo, same_pattern=false)
                        @test F ≈ SparseMatrixCSC(dF)

                        # the destination has a different sparsity pattern from the product
                        G = sprand(T, 25, 35, 0.4)
                        dG = SparseMatrixType(G)
                        gemm!(transa, transb, gamma, dA, dB, beta, dG, algo)
                        @test gamma * opa(A) * opb(B) + beta * G ≈ SparseMatrixCSC(dG)
                        dG = SparseMatrixType(G)
                        gemm!(transa, transb, gamma, dA, dB, zero(T), dG, algo)
                        H = gamma * opa(A) * opa(B) + zero(T) * G
                        @test H ≈ SparseMatrixCSC(dG)

                        # zero-based indices
                        zero_based(x) = cuSPARSE.shift_indices(x, -1)
                        dG = zero_based(SparseMatrixType(G))
                        gemm!(transa, transb, gamma, zero_based(dA), zero_based(dB), beta, dG, algo; index='Z')
                        @test gamma * opa(A) * opb(B) + beta * G ≈ SparseMatrixCSC(cuSPARSE.shift_indices(dG, 1))
                    end
                end
                @testset "empty product" begin
                    offsets(C) = Array(C isa CuSparseMatrixCSR ? C.rowPtr : C.colPtr)
                    # with stored entries that don't meet, and without any
                    for A in (sparse([1, 2], [3, 4], T[1, 2], 5, 5), spzeros(T, 5, 5))
                        dA = SparseMatrixType(A)
                        dC = gemm('N', 'N', one(T), dA, dA, algo)
                        @test nnz(dC) == 0
                        @test offsets(dC) == ones(6)
                    end
                    dA = SparseMatrixType(CuVector(zeros(Cint, 6)), CuVector{Cint}(undef, 0),
                                          CuVector{T}(undef, 0), (5, 5))
                    dC = gemm('N', 'N', one(T), dA, dA, algo; index='Z')
                    @test offsets(dC) == zeros(6)
                end
                if SparseMatrixType == CuSparseMatrixCSR
                    A = sprand(T,25,10,0.2)
                    B = sprand(T,10,35,0.3)
                    dA = SparseMatrixType(A)
                    dB = SparseMatrixType(B)
                    C  = A * B
                    dC = SparseMatrixType(C)
                    @test_throws ArgumentError("Sparse matrix-matrix multiplication only supports transa (T) = 'N' and transb (C) = 'N'") gemm!('T', 'C', one(T), dA, dB, zero(T), dC, algo)
                end
            end
        end

        @testset "gemm! $SparseMatrixType" begin
            unified(A) = adapt(CuArray{Float32,1,CUDACore.UnifiedMemory}, A)
            A, B, C = sprand(Float32, 8, 6, 0.4), sprand(Float32, 6, 7, 0.4), sprand(Float32, 8, 7, 0.4)
            dA, dB, dC = SparseMatrixType(A), SparseMatrixType(B), unified(SparseMatrixType(C))
            gemm!('N', 'N', 1, dA, dB, 1, dC)
            @test nonzeros(dC) isa CuVector{Float32, CUDACore.UnifiedMemory}
            @test SparseMatrixCSC(dC) ≈ A * B + C

            # 64-bit indices
            wide(x) = SparseMatrixType{Float32,Int64}(x)
            @test SparseMatrixCSC(gemm('N', 'N', 1, wide(A), wide(B))) ≈ A * B
            @test SparseMatrixCSC(gemm!('N', 'N', 1, wide(A), wide(B), 2, wide(C))) ≈ A * B + 2C
            @test SparseMatrixCSC(gemm('N', 'N', 1, wide(A), wide(B), 2, wide(C))) ≈ A * B + 2C

            # beta is converted to the element type, here to 1
            one_by_one(x) = SparseMatrixType(sparse([1], [1], [x]))
            dC = one_by_one(1f0)
            gemm!('N', 'N', 1f0, one_by_one(-1f0), one_by_one(1f0), 1 + 2.0^-24, dC)
            @test iszero(Array(dC))

            # implicit zeros stay zero, also when beta isn't finite
            dC = SparseMatrixType(sparse(Float32[1 0; 0 1]))
            gemm!('N', 'N', 1f0, copy(dC), copy(dC), Inf32, dC)
            @test Array(dC) == Float32[Inf 0; 0 Inf]
        end

        @testset "gemv $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
            @testset "transa = $transa" for (transa, opa) in [('N', identity)]
                A = sprand(T,25,10,0.2)
                b = sprand(T,10,0.3)
                dA = SparseMatrixType(A)
                db = CuSparseVector(b)
                alpha = rand(T)
                y = alpha * opa(A) * b
                dy = gemv(transa, alpha, dA, db)
                @test collect(dy) ≈ y
            end
        end
    end
end

if cuSPARSE.version() >= v"11.4.1"

    SDDMM_ALGOS = Dict(CuSparseMatrixCSR => [cuSPARSE.CUSPARSE_SDDMM_ALG_DEFAULT])

    for SparseMatrixType in keys(SDDMM_ALGOS)
        @testset "$SparseMatrixType -- sddmm! algo=$algo" for algo in SDDMM_ALGOS[SparseMatrixType]
            @testset "sddmm! $T" for T in [Float32, Float64, ComplexF32, ComplexF64]
                @testset "transa = $transa" for (transa, opa) in [('N', identity), ('T', transpose), ('C', adjoint)]
                    @testset "transb = $transb" for (transb, opb) in [('N', identity), ('T', transpose), ('C', adjoint)]
                        T <: Complex && (transa == 'C' || transb == 'C') && continue
                        mA = transa == 'N' ? 25 : 10
                        nA = transa == 'N' ? 10 : 25
                        mB = transb == 'N' ? 10 : 35
                        nB = transb == 'N' ? 35 : 10

                        A = rand(T,mA,nA)
                        B = rand(T,mB,nB)
                        C = sprand(T,25,35,0.3)

                        spyC = copy(C)
                        spyC.nzval .= one(T)

                        dA = CuArray(A)
                        dB = CuArray(B)
                        dC = SparseMatrixType(C)

                        alpha = rand(T)
                        beta = rand(T)

                        D = alpha * (opa(A) * opb(B)) .* spyC + beta * C
                        sddmm!(transa, transb, alpha, dA, dB, beta, dC, algo)
                        @test collect(dC) ≈ D
                    end
                end
            end
        end
    end
end

if cuSPARSE.version() < v"11"
    @testset "unsupported SpMM layouts" begin
        A = CuSparseMatrixCSR(sparse(Float32[1 2; 0 3]))
        B = CuArray(Float32[1 2; 3 4])
        C = similar(B)
        for (b, c, transb) in ((B, C, 'T'), (B, C, 'C'),
                                (transpose(B), C, 'N'), (B, transpose(C), 'N'))
            @test_throws "SpMM operand layouts require cuSPARSE 11" mm!('N', transb, 1f0, A, b, 0f0, c)
        end
    end
end

@testset "axpby with $Tx and $Ty indices" for (Tx, Ty) in ((Int32, Int32), (Int32, Int64), (Int64, Int32), (Int64, Int64), (Int8, Int8))
    x, y = sprand(Float32, 20, 0.4), sprand(Float32, 20, 0.4)
    dx, dy = CuSparseVector{Float32,Tx}(x), CuSparseVector{Float32,Ty}(y)
    dz = cuSPARSE.axpby(2, dx, 3, dy)
    @test dz isa CuSparseVector{Float32, promote_type(Int32, Tx, Ty)}
    @test SparseVector(dz) ≈ 2x + 3y
    dz = cuSPARSE.axpby(2, cuSPARSE.shift_indices(dx, -1), 3, cuSPARSE.shift_indices(dy, -1); index='Z')
    @test SparseVector(cuSPARSE.shift_indices(dz, 1)) ≈ 2x + 3y
end
