using Adapt
using StaticArrays

@testset "conversion" begin
    @testset for elty in [Float32, Float64, ComplexF32, ComplexF64]
        @testset "CSC(::CSR)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSR(x)
            d_x = CuSparseMatrixCSC(d_x)
            @test collect(d_x) == collect(x)
        end

        @testset "CSR(::CSC)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSC(x)
            d_x = CuSparseMatrixCSR(d_x)
            @test collect(d_x) == collect(x)
        end

        @testset "BSR(::CSR)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSR(x)
            d_x = CuSparseMatrixBSR(d_x, blockdim)
            @test collect(d_x) == collect(x)
        end
        # CSR(::BSR) already covered by the non-direct collect

        @testset "BSR(::Dense)" begin
            x = rand(elty,m,n)
            d_x = CuArray(x)
            d_x = CuSparseMatrixBSR(d_x, blockdim)
            @test collect(d_x) ≈ x
        end

        @testset "COO(::CSR)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSR(x)
            d_x = CuSparseMatrixCOO(d_x)
            if dense_conversion(elty, :coo)
                @test collect(d_x) == collect(x)
            end
        end
        # CSR(::COO) already covered by the non-direct collect

        @testset "Dense(::CSR)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSR(x)
            h_x = collect(d_x)
            @test h_x ≈ Array(x)
        end

        @testset "Dense(::CSC)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSC(x)
            h_x = collect(d_x)
            @test h_x ≈ Array(x)
        end

        @testset "CSC(::Dense)" begin
            x = rand(elty,m,n)
            d_x = CuArray(x)
            d_x = CuSparseMatrixCSC(d_x)
            h_x = collect(d_x)
            @test h_x ≈ sparse(x)

            d_x_dense = CuMatrix(d_x)
            @test h_x == collect(d_x_dense)
            h_x_dense = Array(d_x)
            @test h_x == h_x_dense
        end

        @testset "CSR(::Dense)" begin
            x = rand(elty,m,n)
            d_x = CuArray(x)
            d_x = CuSparseMatrixCSR(d_x)
            h_x = collect(d_x)
            @test h_x ≈ sparse(x)

            d_x_dense = CuMatrix(d_x)
            @test h_x == collect(d_x_dense)
            h_x_dense = Array(d_x)
            @test h_x == h_x_dense
        end
    end
end

if capability(device()) >= v"5.3"
@testset "conversion f16" begin
    @testset for elty in [Float16, ComplexF16]
        @testset "CSC(::CSR)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSR(x)
            d_x = CuSparseMatrixCSC(d_x)
            @test collect(d_x) == collect(x)
        end

        @testset "CSR(::CSC)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSC(x)
            d_x = CuSparseMatrixCSR(d_x)
            @test collect(d_x) == collect(x)
        end

        @testset "Dense(::CSR)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSR(x)
            h_x = collect(d_x)
            @test h_x ≈ Array(x)
        end

        @testset "Dense(::CSC)" begin
            x = sprand(elty,m,n, 0.2)
            d_x = CuSparseMatrixCSC(x)
            h_x = collect(d_x)
            @test h_x ≈ Array(x)
        end

        if dense_conversion(elty, :csc)
            @testset "CSC(::Dense)" begin
                x = rand(elty,m,n)
                d_x = CuArray(x)
                d_x = CuSparseMatrixCSC(d_x)
                h_x = collect(d_x)
                @test h_x ≈ sparse(x)
            end

            @testset "CSR(::Dense)" begin
                x = rand(elty,m,n)
                d_x = CuArray(x)
                d_x = CuSparseMatrixCSR(d_x)
                h_x = collect(d_x)
                @test h_x ≈ sparse(x)
            end
        end
    end
end
end

@testset "conversion Bool" begin
    @testset "CSC(::CSR) and CSR(::CSC)" begin
        x = sprand(Bool, m, n, 0.2)
        @test collect(CuSparseMatrixCSC(CuSparseMatrixCSR(x))) == collect(x)
        @test collect(CuSparseMatrixCSR(CuSparseMatrixCSC(x))) == collect(x)
    end

    @testset "stored false values survive the round trip" begin
        # a stored `false` is dropped if the conversion goes through the sparsity
        # pattern rather than carrying the values across
        x = SparseMatrixCSC(4, 4, Cint[1, 2, 3, 4, 4], Cint[1, 3, 4], [true, false, true])
        d_x = CuSparseMatrixCSR(CuSparseMatrixCSC(x))
        @test nnz(d_x) == nnz(x)
        h_x = SparseMatrixCSC(CuSparseMatrixCSC(d_x))
        @test (h_x.colptr, h_x.rowval, h_x.nzval) == (x.colptr, x.rowval, x.nzval)
    end

    @testset "empty" begin
        x = spzeros(Bool, m, n)
        @test collect(CuSparseMatrixCSR(CuSparseMatrixCSC(x))) == collect(x)
    end

    for (fmt, T) in [(:coo, CuSparseMatrixCOO),
                     (:csc, CuSparseMatrixCSC),
                     (:csr, CuSparseMatrixCSR)]
        # the values are widened to Float32 for these
        dense_conversion(Float32, fmt) || continue
        @testset "Dense(::$T) and $T(::Dense)" begin
            x = sprand(Bool, m, n, 0.2)
            @test Array(CuMatrix(T(x))) == Array(x)
            d_x = T(CuArray(Array(x)))
            @test d_x isa T{Bool}
            @test nnz(d_x) == nnz(x)
            @test collect(d_x) == collect(x)
            @test sparse(CuArray(Array(x)); fmt=fmt) isa T{Bool}

            # a stored `false` stays `false`
            x = SparseMatrixCSC(4, 4, Cint[1, 2, 3, 4, 4], Cint[1, 3, 4], [true, false, true])
            @test Array(CuMatrix(T(x))) == Array(x)

            x = spzeros(Bool, m, n)
            @test Array(CuMatrix(T(x))) == Array(x)
            @test nnz(T(CuArray(Array(x)))) == 0
        end
    end
end

@testset "sparse" begin
    n_loc, m_loc = 4, 4
    I = [1,2,3] |> cu
    J = [2,3,4] |> cu
    V = Float32[1,2,3] |> cu

    dense = rand(Float32, 3,3) |> cu

    # check defaults
    @test sparse(I, J, V) isa CuSparseMatrixCSC
    @test sparse(dense) isa CuSparseMatrixCSC

    for (fmt, T) in  [(:coo, CuSparseMatrixCOO),
                      (:csc, CuSparseMatrixCSC),
                      (:csr, CuSparseMatrixCSR),
                      (:bsr, CuSparseMatrixBSR)
                     ]
        @testset "sparse $T" begin
            if fmt != :bsr # bsr not supported
                x = sparse(I, J, V; fmt=fmt)
                @test x isa T{Float32}
                @test size(x) == (3, 4)

                x = sparse(I, J, V, m_loc, n_loc; fmt=fmt)
                @test x isa T{Float32}
                @test  size(x) == (4, 4)
            end

            if dense_conversion(Float32, fmt)
                x = sparse(dense; fmt=fmt)
                @test x isa T{Float32}
                @test collect(x) == collect(dense)
            end
        end
    end
    for T in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
        x = T(sparse([1, 2, 3], [2, 3, 4], Float32[1, 2, 3], 4, 4))
        y = sparse(x)
        @test y isa T{Float32}
        @test y !== x
        @test collect(y) == collect(x)
        # the copy doesn't share storage with the input
        nonzeros(y) .= 0
        @test collect(x) != collect(y)
    end

    @test_throws ArgumentError("Format :bad not available, use :csc, :csr, :bsr or :coo.") sparse(dense; fmt=:bad)
    @test_throws ArgumentError sparse(I, J, V; fmt=:bad)
end

@testset "sparse -- empty matrix" begin
    m, n = 0, 0
    I = CuVector{Cint}(undef, 0)
    J = CuVector{Cint}(undef, 0)
    V = CuVector{Float32}(undef, 0)
    dense = CuMatrix{Float32}(undef, m, n)

    for (fmt, T) in [(:coo, CuSparseMatrixCOO),
                     (:csc, CuSparseMatrixCSC),
                     (:csr, CuSparseMatrixCSR),
                     (:bsr, CuSparseMatrixBSR)]
        @testset "sparse $T" begin
            if fmt != :bsr # bsr not supported from (I, J, V)
                x = sparse(I, J, V, m, n; fmt=fmt)
                @test x isa T{Float32}
                @test size(x) == (m, n)
                fmt == :csc && @test collect(x.colPtr) == [1]
                fmt == :csr && @test collect(x.rowPtr) == [1]
            end

            if dense_conversion(Float32, fmt)
                x = sparse(dense; fmt=fmt)
                @test x isa T{Float32}
                @test size(x) == (m, n)
                fmt == :csc && @test collect(x.colPtr) == [1]
                fmt == :csr && @test collect(x.rowPtr) == [1]
            end
        end
    end
end

@testset "CuSparseMatrix constructors with wrapped inputs" for S in (CuSparseMatrixCSR, CuSparseMatrixCSC, CuSparseMatrixCOO)
    H = sprand(Float64, 6, 6, 0.4) + I
    H[1, 2], H[2, 1] = 2, 3
    for f in (transpose, adjoint, Symmetric, Hermitian, UpperTriangular, X -> view(X, 2:4, :))
        for A in (f(H), f(Matrix(H)))
            dA = S{Float32}(A)
            @test dA isa S{Float32}
            @test Array(dA) == Float32.(Matrix(A))
        end
    end
    # the dense equivalent wouldn't fit in memory
    B = SymTridiagonal(ones(Float32, 200_000), ones(Float32, 199_999))
    @test SparseMatrixCSC(S(B)) == sparse(B)
    @test S(B) isa S{Float32,Cint}
    @test S(Diagonal(ones(Float32, 200_000))) isa S{Float32,Cint}

    # to dense arrays, on the device
    C = sprand(ComplexF32, 6, 6, 0.4) + im * I
    C[1, 2], C[2, 1] = 1 + 2im, 3 + 4im
    for f in (transpose, adjoint, Symmetric, Hermitian, X -> Symmetric(X, :L),
              X -> Hermitian(X, :L), UpperTriangular, UnitLowerTriangular,
              X -> UpperTriangular(X'))
        dC = CuArray(f(S(C)))
        @test dC isa CuArray{ComplexF32,2}
        @test Array(dC) == Array(f(C))
    end
end

@testset "CuSparseVector of host ranges and views" begin
    x = sprand(Float64, 20, 0.3)
    @test Array(CuSparseVector{Float32}(0.0:2.0)) == 0:2
    @test Array(CuSparseVector{Float32}(view(x, 1:10))) == Float32.(Vector(x)[1:10])
end

@testset "unsorted sparse (CUDA.jl#1407)" begin
    I = [1, 1, 2, 3, 3, 4, 5, 4, 6, 4, 5, 6, 6, 6]
    J = [4, 6, 4, 5, 6, 6, 6, 1, 1, 2, 3, 3, 4, 5]

    for typ in (Float16, Float32)
        V = rand(typ, length(I))
        A = sparse(I, J, V, 6, 6)
        for format ∈ (:coo, :csr, :csc)
            Agpu = sparse(I |> cu, J |> cu, V |> cu, 6, 6, fmt=format)
            dense_conversion(typ, format) || continue
            @test Array(Agpu) == A
        end
    end
end

@testset "Dense(::Int sparse) (CUDA.jl#1664)" begin
    for typ in (Int16, Int32, Int64)
        A = sparse([1, 2, 3], [1, 2, 1], typ[10, 20, 30], 3, 3)
        for T in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
            dense_conversion(typ, T) || continue
            @test Array(CuMatrix(T(A))) == Array(A)
        end
    end
end

@testset "copyto!(::Array, ::$T)" for T in (CuSparseMatrixCSC, CuSparseMatrixCSR,
                                            CuSparseMatrixCOO, CuSparseMatrixBSR)
    @testset for elty in (Int64, Float32, ComplexF64)
        dense_conversion(elty, T) || continue
        A = SparseMatrixCSC{elty}(sprand(Bool, m, n, 0.2))
        dA = T === CuSparseMatrixBSR ? T(CuSparseMatrixCSR(A), blockdim) : T(A)

        B = ones(elty, m, n)
        @test copyto!(B, dA) === B
        @test B == A

        # like between dense arrays, the destination can have other element types and sizes
        @test copyto!(ones(ComplexF64, m, n), dA) == A
        B = ones(elty, m * n + 1)
        copyto!(B, dA)
        @test B == [vec(Array(A)); 1]
        @test_throws BoundsError copyto!(ones(elty, m, n - 1), dA)

        A = spzeros(elty, m, n)
        dA = T === CuSparseMatrixBSR ? T(CuSparseMatrixCSR(A), blockdim) : T(A)
        @test copyto!(ones(elty, m, n), dA) == A
    end
end

@testset "copyto!(::Vector, ::CuSparseVector)" begin
    @testset for elty in (Int64, Float32, ComplexF64)
        x = SparseVector{elty}(sprand(Bool, m, 0.2))
        dx = CuSparseVector(x)

        y = ones(elty, m)
        @test copyto!(y, dx) === y
        @test y == x
        @test copyto!(ones(ComplexF64, m), dx) == x
        @test copyto!(ones(elty, m + 1), dx) == [x; 1]
        @test_throws BoundsError copyto!(ones(elty, m - 1), dx)
        @test copyto!(ones(elty, m), CuSparseVector(spzeros(elty, m))) == zeros(m)
    end
end

@testset "CuSparseMatrix(::SparseVector)" begin
    x = sparsevec([2, 4], [1.0, 2.0], 5)
    for T in (CuSparseMatrixCSC, CuSparseMatrixCSR)
        dA = T(x)
        @test size(dA) == (5, 1)
        @test SparseMatrixCSC(dA) == SparseMatrixCSC(x)
    end
end

@testset "conversions between element and index types" begin
    x = sprand(Float64, 10, 0.5)
    A = sprand(Float64, 10, 8, 0.3)

    # from the CPU, the index type defaults to Cint
    @test CuSparseVector{Float32}(x) isa CuSparseVector{Float32, Cint}
    for T in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
        @test T{Float32}(A) isa T{Float32, Cint}
        for f in (identity, transpose, adjoint)
            dA = T{Float32, Int64}(f(A))
            @test dA isa T{Float32, Int64}
            @test SparseMatrixCSC(dA) ≈ f(A)
        end
    end
    @test CuSparseVector{Float32, Int64}(x) isa CuSparseVector{Float32, Int64}
    @test SparseVector(CuSparseVector{Float32, Int64}(x)) ≈ x
    @test CuSparseMatrixCSC{Float32, Int64}(x) isa CuSparseMatrixCSC{Float32, Int64}
    @test SparseMatrixCSC(CuSparseMatrixCSC{Float32, Int64}(x)) ≈ SparseMatrixCSC(x)
    dA = CuSparseMatrixBSR{Float32, Int64}(A, 2)
    @test dA isa CuSparseMatrixBSR{Float32, Int64}
    @test SparseMatrixCSC(dA) ≈ A

    dx = CuSparseVector(x)
    @test CuSparseVector{Float64, Cint}(dx) === dx
    @test CuSparseVector{Float32}(dx) isa CuSparseVector{Float32, Cint}
    dx64 = CuSparseVector{Float32, Int64}(dx)
    @test dx64 isa CuSparseVector{Float32, Int64}
    @test CuSparseVector{Float64}(dx64) isa CuSparseVector{Float64, Int64}
    @test SparseVector(dx64) ≈ x

    formats = (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO, CuSparseMatrixBSR)
    convert_to(T, A) = T == CuSparseMatrixBSR ? T(A, 2) : T(A)
    for T1 in formats, T2 in formats
        dA = convert_to(T1, A)
        if T1 == T2
            # matching types return the input, others copy every buffer
            @test T2{Float64, Cint}(dA) === dA
            @test convert(T2{Float64, Cint}, dA) === dA
            @test T2{Float64}(dA) === dA
            dB = T2{Float32}(dA)
            @test dB isa T2{Float32, Cint}
            dC = convert(T2{Float64, Int64}, dA)
            @test dC isa T2{Float64, Int64}
            @test T2{Float32}(dC) isa T2{Float32, Int64}

            # buffers that keep their type are copied too
            dD = T2{Float32, Cint}(dA)
            @test all(f -> getfield(dD, f) !== getfield(dA, f),
                      filter(f -> getfield(dA, f) isa CuArray, fieldnames(T2)))
        elseif T2 == CuSparseMatrixBSR
            dB = T2{Float32, Int64}(dA, 2)
        else
            dB = T2{Float32, Int64}(dA)
            @test dB isa T2{Float32, Int64}
        end
        T2 == CuSparseMatrixBSR && (dB = CuSparseMatrixCSR(dB))
        @test SparseMatrixCSC(dB) ≈ A
    end
end

@testset "CuSparseMatrix(::Adjoint/::Transpose) from CPU" begin
    for typ in (Float32, ComplexF32, Float64, ComplexF64)
        A = sprand(typ, 5, 5, 0.2)
        for T in (CuSparseMatrixCSC{typ}, CuSparseMatrixCSR{typ}, CuSparseMatrixCOO{typ}), f in (transpose, adjoint)
            dA = T(f(A))
            dense_conversion(typ, T) || continue
            @test Array(dA) == f(A)
        end
    end
end

@testset "CuSparseMatrix(::Adjoint/::Transpose) from GPU" begin
    for typ in (Float32, ComplexF32, Float64, ComplexF64), (outer_T, T) in ((CuSparseMatrixCSC, CuSparseMatrixCSR{typ}), (CuSparseMatrixCSR, CuSparseMatrixCSC{typ}))
        A = sprand(typ, 5, 5, 0.2)
        d_A = outer_T(A)
        for f in (transpose, adjoint)
            dA = T(f(d_A))
            @test Array(dA) == f(A)
        end
    end

    # fully parameterized constructors, hit by `to_power_type` in `A'^2` (CUDA.jl#2255)
    for typ in (Float32, ComplexF32, Float64, ComplexF64), T in (CuSparseMatrixCSC, CuSparseMatrixCSR)
        A = sprand(typ, 5, 5, 0.2)
        d_A = T(A)
        for f in (transpose, adjoint)
            @test Array(T{typ, Cint}(f(d_A))) == f(A)
            @test Array(f(d_A)^2) ≈ f(A)^2
        end
    end
end

@testset "sparse(::Symmetric/::Hermitian) (CUDA.jl#3042)" begin
    for typ in (Float32, ComplexF32, Float64, ComplexF64)
        A = sprand(typ, 10, 10, 0.3)
        for T in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO),
            wrap in (Symmetric, Hermitian),
            uplo in (:U, :L)

            dA = T(A)
            dS = sparse(wrap(dA, uplo))
            @test dS isa T
            dense_conversion(typ, T) || continue
            @test Array(dS) ≈ Array(sparse(wrap(A, uplo)))
        end
    end
end

@testset "CuSparseMatrix(::Diagonal)" begin
    X = Diagonal(rand(10))
    dX = cu(X)
    dY = CuSparseMatrixCSC{Float64, Int32}(dX)
    dZ = CuSparseMatrixCSR{Float64, Int32}(dX)
    @test SparseMatrixCSC(dY) ≈ SparseMatrixCSC(dZ)
    @test SparseMatrixCSC(CuSparseMatrixCSC(X)) ≈ SparseMatrixCSC(CuSparseMatrixCSR(X))
end

@testset "prune" begin
    for SparseMatrixType in (CuSparseMatrixCSC, CuSparseMatrixCSR)
        for T in (Float32, Float64)
            A = sprand(T, 20, 10, 0.7)
            threshold = T(0.5)
            dA = SparseMatrixType(A)
            dC = cuSPARSE.prune(dA, threshold)
            @test droptol!(A, threshold) ≈ collect(dC)
        end
    end
end

if !(v"12.0" <= cuSPARSE.version() < v"12.1")
    @testset "CuSparseVector <--> CuSparseMatrix" begin
        x = [0.0; 1.0; 2.0; 0.0; 3.0] |> SparseVector |> CuSparseVector
        A = Matrix{Float64}(undef, 5, 1)
        A[:, 1] .= [0.0; 1.0; 2.0; 0.0; 3.0]
        A = SparseMatrixCSC(A)
        for CuSparseMatrixType in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
            dense_conversion(Float64, CuSparseMatrixType) || continue
            @testset "CuSparseVector --> $CuSparseMatrixType" begin
                B = CuSparseMatrixType(x)
                @test collect(B)[:] ≈ collect(x)
            end
            @testset "$CuSparseMatrixType --> CuSparseVector" begin
                B = CuSparseMatrixType(A)
                y = CuSparseVector(B)
                @test collect(B)[:] ≈ collect(y)
            end
        end
    end
end

function valid_ptr(A::CuSparseMatrixCSC)
    colPtr = collect(A.colPtr)
    @test length(A.colPtr) >= 1
    @test colPtr[1] == 1 # assuming one-based indexing (index='O')
    @test issorted(colPtr)
end

function valid_ptr(A::CuSparseMatrixCSR)
    rowPtr = collect(A.rowPtr)
    @test length(A.rowPtr) >= 1
    @test rowPtr[1] == 1 # assuming one-based indexing (index='O')
    @test issorted(rowPtr)
end

valid_ptr(::CuSparseMatrixCOO) = nothing
valid_ptr(::CuSparseMatrixBSR) = nothing

for (n_loc, bd, p_loc) in [(100, 5, 0.02), (5, 1, 0.8), (4, 2, 0.5), (0, 1, 0.0)]
    v"12.0" <= cuSPARSE.version() < v"12.1" && n_loc == 4 && continue
    @testset "conversions between CuSparseMatrices (n, bd, p) = ($n_loc, $bd, $p_loc)" begin
        A = sprand(n_loc, n_loc, p_loc)
        bd_loc = bd
        for CuSparseMatrixType1 in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO, CuSparseMatrixBSR)
            dA1 = CuSparseMatrixType1 == CuSparseMatrixBSR ? CuSparseMatrixType1(A, bd_loc) : CuSparseMatrixType1(A)
            @testset "conversion $CuSparseMatrixType1 --> SparseMatrixCSC" begin
                valid_ptr(dA1)
                @test SparseMatrixCSC(dA1) ≈ A
            end
            for CuSparseMatrixType2 in (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO, CuSparseMatrixBSR)
                CuSparseMatrixType1 == CuSparseMatrixType2 && continue
                dA2 = CuSparseMatrixType2 == CuSparseMatrixBSR ? CuSparseMatrixType2(dA1, bd_loc) : CuSparseMatrixType2(dA1)
                @testset "conversion $CuSparseMatrixType1 --> $CuSparseMatrixType2" begin
                    valid_ptr(dA2)
                    if dense_conversion(Float64, CuSparseMatrixType1) &&
                       dense_conversion(Float64, CuSparseMatrixType2)
                        @test collect(dA1) ≈ collect(dA2)
                    end
                end
            end
        end
    end
end

@testset "BSR matrices with partial blocks" begin
    for elty in (Float32, Float64, ComplexF32, ComplexF64, Int32, Int64),
        dims in ((4, 5), (5, 4), (5, 5), (0, 5), (5, 0)), Ti in (Int32, Int64)

        A = sprand(elty, dims..., 0.6)
        dA = CuSparseMatrixBSR(CuSparseMatrixCSR{elty, Ti}(A), 2)
        for T in (CuSparseMatrixCSR, CuSparseMatrixCSC, CuSparseMatrixCOO)
            dB = T(dA)
            @test dB isa T{elty, Ti}
            @test size(dB) == dims
            @test SparseMatrixCSC(dB) == A
        end
        @test SparseMatrixCSC(dA) == A
        dense_conversion(elty, :csr) && @test Array(dA) == A
    end

    # only entries outside of the matrix are dropped: zeros inside of it are kept, and
    # the padding doesn't have to be zero
    A = sparse([1, 5], [2, 5], [1.0, 2.0], 5, 5)
    for dir in ('R', 'C')
        dA = CuSparseMatrixBSR{Float64}(CuSparseMatrixCSR(A), 2; dir)
        dB = CuSparseMatrixCSR(dA)
        @test Array(dB.rowPtr) == [1, 3, 5, 5, 5, 6]
        @test Array(dB.colVal) == [1, 2, 1, 2, 5]
        @test Array(nonzeros(dB)) == [0, 1, 0, 0, 2]

        fill!(nonzeros(dA), 3)
        @test Array(nonzeros(CuSparseMatrixCSR(dA))) == fill(3, 5)
    end
end

# cuSPARSE's conversion routines only support 32-bit indices; others are narrowed around them
@testset "conversions with $Ti indices" for Ti in (Int32, Int64)
    with_indices(A::CuSparseMatrixCSC{Tv}) where {Tv} =
        CuSparseMatrixCSC{Tv, Ti}(A.colPtr, rowvals(A), nonzeros(A), size(A))
    with_indices(A::CuSparseMatrixCSR{Tv}) where {Tv} =
        CuSparseMatrixCSR{Tv, Ti}(A.rowPtr, A.colVal, nonzeros(A), size(A))
    with_indices(A::CuSparseMatrixCOO{Tv}) where {Tv} =
        CuSparseMatrixCOO{Tv, Ti}(A.rowInd, A.colInd, nonzeros(A), size(A), nnz(A))
    with_indices(A::CuSparseMatrixBSR{Tv}) where {Tv} =
        CuSparseMatrixBSR{Tv, Ti}(A.rowPtr, A.colVal, nonzeros(A), size(A), A.blockDim, A.dir, A.nnzb)
    convert_to(T, A) = T == CuSparseMatrixBSR ? T(A, 2) : T(A)

    for elty in (Float32, ComplexF64, ComplexF16, Bool, Int64)
        A = sprand(elty, 10, 8, 0.3)
        formats = (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
        if elty in (Float32, ComplexF64, Int64)
            formats = (formats..., CuSparseMatrixBSR)
        end
        for T1 in formats, T2 in formats
            T1 == T2 && continue
            dA = with_indices(convert_to(T1, A))
            dB = convert_to(T2, dA)
            @test dB isa T2{elty, Ti}
            T2 == CuSparseMatrixBSR && (dB = CuSparseMatrixCSR(dB))
            @test SparseMatrixCSC(dB) == A
        end
    end

    A = sprand(Float32, 10, 8, 0.7)
    for T in (CuSparseMatrixCSC, CuSparseMatrixCSR)
        dC = cuSPARSE.prune(with_indices(T(A)), 0.5f0)
        @test dC isa T{Float32, Ti}
        @test collect(dC) ≈ droptol!(copy(A), 0.5f0)
    end

end

@testset "sort CuSparseMatrix with $Ti indices" for Ti in (Int32, Int64)
    #     [5 7 0]
    # A = [8 0 6]
    #     [0 4 9]
    @testset "sort_coo" begin
        rows = [3, 1, 2, 3, 2, 1] |> cu
        cols = [3, 2, 1, 2, 3, 1] |> cu
        vals = [9, 7, 8, 4, 6, 5] |> cu
        coo = CuSparseMatrixCOO{Int, Ti}(rows, cols, vals, (3,3))

        sorted_coo_R = sort_coo(coo; by=:row)
        @test sorted_coo_R isa CuSparseMatrixCOO{Int, Ti}
        @test collect(sorted_coo_R.rowInd) ≈ [1, 1, 2, 2, 3, 3]
        @test collect(sorted_coo_R.colInd) ≈ [1, 2, 1, 3, 2, 3]
        @test collect(sorted_coo_R.nzVal)  ≈ [5, 7, 8, 6, 4, 9]

        sorted_coo_C = @test_deprecated sort_coo(coo; by=:col)
        @test collect(sorted_coo_C.rowInd) ≈ [1, 2, 1, 3, 2, 3]
        @test collect(sorted_coo_C.colInd) ≈ [1, 1, 2, 2, 3, 3]
        @test collect(sorted_coo_C.nzVal)  ≈ [5, 8, 7, 4, 6, 9]
    end
    @testset "sort_csc" begin
        rows = [2, 1, 3, 1, 2, 3] |> cu
        ccols = [1, 3, 5, 7] |> cu
        vals = [8, 5, 4, 7, 6, 9] |> cu
        csc = CuSparseMatrixCSC{Int, Ti}(ccols, rows, vals, (3,3))

        sorted_csc = sort_csc(csc)
        @test sorted_csc isa CuSparseMatrixCSC{Int, Ti}
        @test collect(sorted_csc.colPtr) ≈ [1, 3, 5, 7]
        @test collect(sorted_csc.rowVal) ≈ [1, 2, 1, 3, 2, 3]
        @test collect(sorted_csc.nzVal)  ≈ [5, 8, 7, 4, 6, 9]
    end
    @testset "sort_csr" begin
        crows = [1, 3, 5, 7] |> cu
        cols = [2, 1, 1, 3, 3, 2] |> cu
        vals = [7, 5, 8, 6, 9, 4] |> cu
        csr = CuSparseMatrixCSR{Int, Ti}(crows, cols, vals, (3,3))

        sorted_csr = sort_csr(csr)
        @test sorted_csr isa CuSparseMatrixCSR{Int, Ti}
        @test collect(sorted_csr.rowPtr) ≈ [1, 3, 5, 7]
        @test collect(sorted_csr.colVal) ≈ [1, 2, 1, 3, 2, 3]
        @test collect(sorted_csr.nzVal)  ≈ [5, 7, 8, 6, 4, 9]
    end
    # cuSPARSE doesn't write the size of the workspace in this case, so the result depended on
    # the contents of uninitialized memory
    @testset "no stored entries" begin
        for (S, sort) in ((CuSparseMatrixCOO, sort_coo), (CuSparseMatrixCSC, sort_csc),
                          (CuSparseMatrixCSR, sort_csr)), _ in 1:10
            A = sort(S{Float32, Ti}(spzeros(3, 3)))
            @test A isa S{Float32, Ti}
            @test size(A) == (3, 3) && nnz(A) == 0
        end
    end
end

if !(v"12.0" <= cuSPARSE.version() < v"12.1")
    @testset "conversion CuSparseMatrix" begin
        # A = [ 0 0 5 ]
        #     [ 0 6 7 ]
        @testset "1-based indexing" begin
            # COO format
            rows_O = [1, 2, 2] |> cu
            cols_O = [3, 2, 3] |> cu
            vals_O = [5, 6, 7] |> cu
            coo_O  = CuSparseMatrixCOO{Float64}(rows_O, cols_O, vals_O, (2,3))

            # CSC format
            rows_O  = [2, 1, 2]    |> cu
            ccols_O = [1, 1, 2, 4] |> cu
            vals_O  = [6, 5, 7]    |> cu
            csc_O   = CuSparseMatrixCSC{Float64}(ccols_O, rows_O, vals_O, (2,3))

            # CSR format
            crows_O = [1, 2, 4] |> cu
            cols_O  = [3, 2, 3] |> cu
            vals_O  = [5, 6, 7] |> cu
            csr_O   = CuSparseMatrixCSR{Float64}(crows_O, cols_O, vals_O, (2,3))

            csr_to_csc_O = CuSparseMatrixCSC{Float64}(csr_O, index='O')
            @test csr_to_csc_O.colPtr ≈ csc_O.colPtr
            @test csr_to_csc_O.rowVal ≈ csc_O.rowVal
            @test csr_to_csc_O.nzVal  ≈ csc_O.nzVal

            csc_to_csr_O = CuSparseMatrixCSR{Float64}(csc_O, index='O')
            @test csc_to_csr_O.rowPtr ≈ csr_O.rowPtr
            @test csc_to_csr_O.colVal ≈ csr_O.colVal
            @test csc_to_csr_O.nzVal  ≈ csr_O.nzVal

            csr_to_coo_O = CuSparseMatrixCOO{Float64}(csr_O, index='O')
            @test csr_to_coo_O.rowInd ≈ coo_O.rowInd
            @test csr_to_coo_O.colInd ≈ coo_O.colInd
            @test csr_to_coo_O.nzVal  ≈ coo_O.nzVal

            coo_to_csr_O = CuSparseMatrixCSR{Float64}(coo_O, index='O')
            @test coo_to_csr_O.rowPtr ≈ csr_O.rowPtr
            @test coo_to_csr_O.colVal ≈ csr_O.colVal
            @test coo_to_csr_O.nzVal  ≈ csr_O.nzVal

            csc_to_coo_O = CuSparseMatrixCOO{Float64}(csc_O, index='O')
            @test csc_to_coo_O.rowInd ≈ coo_O.rowInd
            @test csc_to_coo_O.colInd ≈ coo_O.colInd
            @test csc_to_coo_O.nzVal  ≈ coo_O.nzVal

            coo_to_csc_O = CuSparseMatrixCSC{Float64}(coo_O, index='O')
            @test coo_to_csc_O.colPtr ≈ csc_O.colPtr
            @test coo_to_csc_O.rowVal ≈ csc_O.rowVal
            @test coo_to_csc_O.nzVal  ≈ csc_O.nzVal
        end

        @testset "0-based indexing" begin
            # COO format
            rows_Z = [0, 1, 1] |> cu
            cols_Z = [2, 1, 2] |> cu
            vals_Z = [5, 6, 7] |> cu
            coo_Z  = CuSparseMatrixCOO{Float64}(rows_Z, cols_Z, vals_Z, (2,3))

            # CSC format
            rows_Z  = [1, 0, 1]    |> cu
            ccols_Z = [0, 0, 1, 3] |> cu
            vals_Z  = [6, 5, 7]    |> cu
            csc_Z   = CuSparseMatrixCSC{Float64}(ccols_Z, rows_Z, vals_Z, (2,3))

            # CSR format
            crows_Z = [0, 1, 3] |> cu
            cols_Z  = [2, 1, 2] |> cu
            vals_Z  = [5, 6, 7] |> cu
            csr_Z   = CuSparseMatrixCSR{Float64}(crows_Z, cols_Z, vals_Z, (2,3))

            csr_to_csc_Z = CuSparseMatrixCSC{Float64}(csr_Z, index='Z')
            @test csr_to_csc_Z.colPtr ≈ csc_Z.colPtr
            @test csr_to_csc_Z.rowVal ≈ csc_Z.rowVal
            @test csr_to_csc_Z.nzVal  ≈ csc_Z.nzVal

            csc_to_csr_Z = CuSparseMatrixCSR{Float64}(csc_Z, index='Z')
            @test csc_to_csr_Z.rowPtr ≈ csr_Z.rowPtr
            @test csc_to_csr_Z.colVal ≈ csr_Z.colVal
            @test csc_to_csr_Z.nzVal  ≈ csr_Z.nzVal

            csr_to_coo_Z = CuSparseMatrixCOO{Float64}(csr_Z, index='Z')
            @test csr_to_coo_Z.rowInd ≈ coo_Z.rowInd
            @test csr_to_coo_Z.colInd ≈ coo_Z.colInd
            @test csr_to_coo_Z.nzVal  ≈ coo_Z.nzVal

            coo_to_csr_Z = CuSparseMatrixCSR{Float64}(coo_Z, index='Z')
            @test coo_to_csr_Z.rowPtr ≈ csr_Z.rowPtr
            @test coo_to_csr_Z.colVal ≈ csr_Z.colVal
            @test coo_to_csr_Z.nzVal  ≈ csr_Z.nzVal

            csc_to_coo_Z = CuSparseMatrixCOO{Float64}(csc_Z, index='Z')
            @test csc_to_coo_Z.rowInd ≈ coo_Z.rowInd
            @test csc_to_coo_Z.colInd ≈ coo_Z.colInd
            @test csc_to_coo_Z.nzVal  ≈ coo_Z.nzVal

            coo_to_csc_Z = CuSparseMatrixCSC{Float64}(coo_Z, index='Z')
            @test coo_to_csc_Z.colPtr ≈ csc_Z.colPtr
            @test coo_to_csc_Z.rowVal ≈ csc_Z.rowVal
            @test coo_to_csc_Z.nzVal  ≈ csc_Z.nzVal
        end
    end
end

@testset "zero-based indices of dense matrices" begin
    A = Float32[0 5 0 0; 6 0 0 7; 0 0 8 0; 0 0 0 9]
    dA = CuArray(A)
    for S in (CuSparseMatrixCSR, CuSparseMatrixCSC, CuSparseMatrixCOO)
        dS = S(dA; index='Z')
        @test SparseMatrixCSC(cuSPARSE.shift_indices(dS, 1)) == A
        @test Array(CuMatrix{Float32}(dS; index='Z')) == A
        @test Array(CuMatrix{Float32}(S(dA); index='O')) == A
        @test_throws ArgumentError S(dA; index='X')
        @test_throws ArgumentError S(sparse(A); index='Z')
    end
    # the result has one-based indices
    for T in (Float32, Int32), index in ('O', 'Z')
        @test Array(CuSparseMatrixBSR(CuArray{T}(dA), 2; index)) == A
    end
end

@testset "deprecated conversion keywords" begin
    A = sprand(Float32, 5, 6, 0.4)
    csc = @test_deprecated CuSparseMatrixCSC(CuSparseMatrixCSR(A); algo=cuSPARSE.CUSPARSE_CSR2CSC_ALG1)
    @test SparseMatrixCSC(csc) == A
    csr = @test_deprecated CuSparseMatrixCSR(CuSparseMatrixCSC(A); action=cuSPARSE.CUSPARSE_ACTION_NUMERIC)
    @test SparseMatrixCSC(csr) == A
end

@testset "densify wrapped matrices" begin
    A = sprand(ComplexF32, 6, 6, 0.3)
    for S in (CuSparseMatrixCSR, CuSparseMatrixCSC, CuSparseMatrixCOO)
        for f in (transpose, adjoint, Symmetric, Hermitian)
            B = f === transpose || f === adjoint ? A : A + A'
            dB = CuArray(f(S(B)))
            @test dB isa CuMatrix{ComplexF32}
            @test Array(dB) == Array(f(B))
            @test Array(CuMatrix{ComplexF64}(f(S(B)))) == Array(f(B))
        end
    end
end

# changing the layout of a matrix must not transpose its elements
@testset "elements of type $E" for E in (SMatrix{2,2,Float32,4}, SMatrix{2,3,Float32,6})
    P = sprand(6, 5, 0.4)
    A = SparseMatrixCSC(size(P)..., getcolptr(P), rowvals(P), [rand(E) for _ in 1:nnz(P)])
    @test SparseMatrixCSC(cu(A)) == A
    @test SparseMatrixCSC(adapt(CuArray, A)) == A
    for S in (CuSparseMatrixCSR, CuSparseMatrixCSC, CuSparseMatrixCOO)
        dA = S(A)
        @test dA isa S{E, Cint}
        @test SparseMatrixCSC(dA) == A
        @test SparseMatrixCSC(S{E, Int64}(A)) == A
        @test SparseMatrixCSC(adapt(S, A)) == A
        @test adapt(Array, dA) == A
        @test SparseMatrixCSC(S(CuArray(Array(A)))) == A
        for S′ in (CuSparseMatrixCSR, CuSparseMatrixCSC, CuSparseMatrixCOO)
            @test SparseMatrixCSC(S′(dA)) == A
        end
        @test Array(CuArray(dA)) == Array(A)
        for f in (transpose, adjoint)
            @test SparseMatrixCSC(S(f(A))) == copy(f(A))
            @test SparseMatrixCSC(S(f(dA))) == copy(f(A))
            @test Array(CuArray(f(dA))) == Array(f(A))
        end
    end
    @test_throws ArgumentError CuSparseMatrixBSR(A, 1)
end

@testset "BSR matrix with more values than its index type can count" begin
    dA = CuSparseMatrixBSR{Float64,Int8}(CuSparseMatrixBSR(CuSparseMatrixCSR(sparse(ones(16, 16))), 4))
    @test nnz(dA) == 256
    # the last CSR pointer would be 257, which doesn't fit in Int8
    @test_throws ArgumentError CuSparseMatrixCSR(dA)
end
