using LinearAlgebra
using StaticArrays: SVector

@testset "normalize" begin
    @testset for T in [Float16, Float32, Float64, ComplexF16, ComplexF32, ComplexF64]
        @test isreal(norm(CuArray(rand(T, 10)), 2))
        for p in (2, 2.0, 1, Inf)
            @test testf(normalize!, rand(T, 10), Ref(p))
            @test testf(normalize, rand(T, 10), Ref(p))
        end
        @test testf(normalize!, rand(T, 5, 7))
        @test testf(normalize, rand(T, 0))
        # JuliaGPU/CUDA.jl#3410; the generic fallback for ComplexF16 scalar-indexes views
        if T != ComplexF16
            @test testf(x -> (normalize!(view(x, lastindex(x):-2:1)); x), rand(T, 10))
            @test testf(x -> normalize(view(x, lastindex(x):-2:1)), rand(T, 10))
        end
    end

    # the 2-norm stays on the GPU, so normalizing doesn't synchronize
    dx = CuArray(rand(Float32, 10))
    exec = instantiate(capture(() -> normalize!(dx)))
    x = rand(Float32, 10)
    copyto!(dx, x)
    exec()
    @test Array(dx) ≈ normalize(x)
end

@testset "dot" begin
    @testset for T in [Int16, Int32, Int64,
                       Float16, Float32, Float64,
                       ComplexF16, ComplexF32, ComplexF64]
        @test testf(dot, rand(T, 256), rand(Bool, 256))
        @test testf(dot, rand(Bool, 256), rand(T, 256))

        @test testf(dot, rand(T, 256), rand(T, 256, 256), rand(Bool, 256))
        @test testf(dot, rand(Bool, 256), rand(T, 256, 256), rand(T, 256))
    end

    @test testf(dot, rand(Bool, 1024, 1024), rand(Float64, 1024, 1024))
    for T in (Int16, Int32, Float32), (m, n) in ((0, 0), (0, 3), (3, 0))
        @test dot(CUDACore.zeros(T, m), CUDACore.zeros(T, m, n), CUDACore.zeros(T, n)) === zero(T)
    end

    # https://discourse.julialang.org/t/result-of-inner-product-of-two-cuarray-with-views-is-incorrect/121539
    @test testf(dot, view(rand(Float32, 100, 100), 2:99, 2:99),
                     view(rand(Float32, 100, 100), 2:99, 2:99))

    # The fallback must preserve dot's result type and integer overflow behavior.
    @testset "deterministic fallback" begin
        old_mode = CUDACore.math_mode()
        CUDACore.math_mode!(CUDACore.PEDANTIC_MATH)
        try
            @testset for T in [Int16, Int32, Int64, Float32, Float64]
                @test testf(dot, rand(T, 256), rand(T, 256))
                @test testf(dot, rand(T, 256), rand(T, 256, 256), rand(T, 256))
            end
            # The scalar result type need not match the input element types.
            x = [SVector(1f0, 2f0), SVector(3f0, 4f0)]
            y = [SVector(5f0, 6f0), SVector(7f0, 8f0)]
            @test testf(dot, x, Float32[1 2; 3 4], y)
            for T in (Int16, Int32, Float32), (m, n) in ((0, 0), (0, 3), (3, 0))
                @test dot(CUDACore.zeros(T, m), CUDACore.zeros(T, m, n), CUDACore.zeros(T, n)) === zero(T)
            end
        finally
            CUDACore.math_mode!(old_mode)
        end
    end
end

@testset "kron" begin
    dim1A = 50
    dim2A = 80
    dim1B = 90
    dim2B = 40

    @testset for T in [Int16, Int32, Int64,
                       Float16, Float32, Float64,
                       ComplexF16, ComplexF32, ComplexF64]

        A = CuArray(rand(T, dim1A, dim2A))
        B = CuArray(rand(T, dim1B, dim2B))
        @test Array(kron(A, B)) ≈ kron(Array(A), Array(B))
        @test Array(kron(B, A)) ≈ kron(Array(B), Array(A))
    end
end

@testset "storage-level mul! falls back where cuBLAS can't go" begin
    A = rand(Float32, 8, 6); B = rand(Float32, 6, 5); x = rand(Float32, 6)
    dA, dB, dx = CuArray(A), CuArray(B), CuArray(x)

    # columns that aren't contiguous (row step 2)
    C = CuArray(zeros(Float32, 4, 5))
    mul!(C, 'N', 'N', view(dA, 1:2:8, :), dB, true, false)
    @test Array(C) ≈ A[1:2:8, :] * B
    y = CuArray(zeros(Float32, 4))
    mul!(y, 'N', view(dA, 1:2:8, :), dx, true, false)
    @test Array(y) ≈ A[1:2:8, :] * x

    # reversed views, which cuBLAS would get as a negative leading dimension or increment
    C = CuArray(zeros(Float32, 8, 5))
    mul!(C, 'N', 'N', view(dA, :, 6:-1:1), dB, true, false)
    @test Array(C) ≈ A[:, 6:-1:1] * B
    y = CuArray(zeros(Float32, 8))
    mul!(y, 'N', view(dA, :, 6:-1:1), dx, true, false)
    @test Array(y) ≈ A[:, 6:-1:1] * x
    mul!(y, 'N', dA, view(dx, 6:-1:1), true, false)
    @test Array(y) ≈ A * reverse(x)
    mul!(view(y, 8:-1:1), 'N', dA, dx, true, false)
    @test Array(y) ≈ reverse(A * x)
    S = rand(ComplexF32, 6, 6); dS = CuArray(S)
    for (tA, wrapper) in (('S', Symmetric), ('H', Hermitian))
        Cc = CuArray(zeros(ComplexF32, 6, 5))
        mul!(Cc, tA, 'N', view(dS, :, 6:-1:1), CuArray{ComplexF32}(dB), true, false)
        @test Array(Cc) ≈ wrapper(S[:, 6:-1:1]) * B
        yc = CuArray(zeros(ComplexF32, 6))
        mul!(yc, tA, dS, view(CuArray{ComplexF32}(dx), 6:-1:1), true, false)
        @test Array(yc) ≈ wrapper(S) * reverse(x)
    end

    # element types cuBLAS has no symm/hemm for
    S = rand(Float16, 4, 4); B16 = rand(Float16, 2, 3)
    C16 = CuArray(zeros(Float16, 2, 3))
    mul!(C16, 'S', 'N', view(CuArray(S), 1:2, 1:2), CuArray(B16), true, false)
    @test Array(C16) ≈ Symmetric(S[1:2, 1:2]) * B16
    S32 = rand(Float32, 4, 4); B64 = rand(Float64, 4, 3)
    C64 = CuArray(zeros(Float64, 4, 3))
    mul!(C64, 'S', 'N', CuArray(S32), CuArray(B64), true, false)
    @test Array(C64) ≈ Symmetric(S32) * B64

    # an empty inner dimension only scales C, which needn't be addressable by cuBLAS
    C = CuArray(fill(NaN32, 3, 2))
    mul!(view(C, :, 2:-1:1), 'N', 'N', CuArray(zeros(Float32, 3, 0)), CuArray(zeros(Float32, 0, 2)), true, false)
    @test all(iszero, Array(C))
end

@testset "triangular products and solves with reversed views" begin
    S = rand(Float32, 4, 4) + 4I; B = rand(Float32, 4, 5); x = rand(Float32, 4)
    dS = CuArray(S)
    U, dU = UpperTriangular(S[:, 4:-1:1]), UpperTriangular(view(dS, :, 4:-1:1))

    # reversed vectors
    z = CuArray(x)
    lmul!(UpperTriangular(dS), view(z, 4:-1:1))
    @test Array(z) ≈ reverse(UpperTriangular(S) * reverse(x))
    z = CuArray(x)
    ldiv!(UpperTriangular(dS), view(z, 4:-1:1))
    @test Array(z) ≈ reverse(UpperTriangular(S) \ reverse(x))

    # reversed triangular matrix
    z = CuArray(x)
    @test Array(lmul!(dU, z)) ≈ U * x
    z = CuArray(x)
    @test Array(ldiv!(dU, z)) ≈ U \ x
    Z = CuArray(B)
    @test Array(lmul!(dU, Z)) ≈ U * B
    Z = CuArray(B)
    @test Array(ldiv!(dU, Z)) ≈ U \ B
    Z = CuArray(copy(B'))
    @test Array(rmul!(Z, dU)) ≈ B' * U
    Z = CuArray(copy(B'))
    @test Array(rdiv!(Z, dU)) ≈ B' / U

    # reversed right-hand side
    Z = CuArray(B)
    lmul!(UpperTriangular(dS), view(Z, :, 5:-1:1))
    @test Array(Z) ≈ (UpperTriangular(S) * B[:, 5:-1:1])[:, 5:-1:1]
    Z = CuArray(B)
    ldiv!(UpperTriangular(dS), view(Z, :, 5:-1:1))
    @test Array(Z) ≈ (UpperTriangular(S) \ B[:, 5:-1:1])[:, 5:-1:1]
    Z = CuArray(copy(B'))
    rmul!(view(Z, 5:-1:1, :), UpperTriangular(dS))
    @test Array(Z) ≈ (B'[5:-1:1, :] * UpperTriangular(S))[5:-1:1, :]
    Z = CuArray(copy(B'))
    rdiv!(view(Z, 5:-1:1, :), UpperTriangular(dS))
    @test Array(Z) ≈ (B'[5:-1:1, :] / UpperTriangular(S))[5:-1:1, :]
end

@testset "triangular operations on views that skip rows" begin
    n = 4
    # the first n rows can be addressed by BLAS, every other row can't
    @testset "$T, rows $rows" for T in (Float32, Float64, ComplexF32), rows in (1:n, 1:2:2n)
        v(X) = view(X, rows, 1:n)

        A = rand(T, 2n, 2n)
        for i in 1:n
            A[rows[i], i] += 4
        end
        B = rand(T, 2n, n)

        @test testf((A, B) -> UpperTriangular(v(A)) \ v(B), A, B)
        @test testf((A, B) -> LowerTriangular(v(A))' \ v(B), A, B)
        @test testf((A, B) -> UnitUpperTriangular(v(A)) \ v(B)', A, B)
        @test testf((A, B) -> v(B) / UpperTriangular(v(A)), A, B)
        @test testf((A, B) -> v(B)' / transpose(LowerTriangular(v(A))), A, B)

        @test testf((A, B) -> UpperTriangular(v(A)) * v(B), A, B)
        @test testf((A, B) -> transpose(LowerTriangular(v(A))) * v(B), A, B)
        @test testf((A, B) -> v(B) * UnitUpperTriangular(v(A)), A, B)
        @test testf((A, B) -> v(B) * LowerTriangular(v(A))', A, B)

        @test testf((A, B) -> copy(ldiv!(LowerTriangular(v(A)), v(B))), A, B)
        @test testf((A, B) -> copy(lmul!(UpperTriangular(v(A)), v(B))), A, B)
        @test testf((A, B) -> copy(rdiv!(v(B), UnitLowerTriangular(v(A)))), A, B)

        @test testf(A -> triu(parent(inv(UpperTriangular(v(A))))), A)
        @test testf(A -> tril(parent(inv(LowerTriangular(v(A))))), A)

        # LinearAlgebra's BLAS calls only take views with contiguous columns
        if step(rows) == 1
            @test testf((A, B) -> Symmetric(v(A)) * v(B), A, B)
            @test testf((A, B) -> v(B)' * Hermitian(v(A), :L), A, B)
        end

        @testset "vector $vrows" for vrows in (1:n, 1:2:2n, n:-1:1)
            w(x) = view(x, vrows)
            b = rand(T, 2n)
            @test testf((A, b) -> UpperTriangular(v(A)) \ w(b), A, b)
            @test testf((A, b) -> LowerTriangular(v(A))' \ w(b), A, b)
            @test testf((A, b) -> copy(ldiv!(UpperTriangular(v(A)), w(b))), A, b)
            @test testf((A, b) -> v(A) * w(b), A, b)
            if step(rows) == 1
                @test testf((A, b) -> UnitLowerTriangular(v(A)) * w(b), A, b)
                @test testf((A, b) -> Symmetric(v(A)) * w(b), A, b)
                @test testf((A, b) -> Hermitian(v(A))' * w(b), A, b)
            end
        end
    end
end

@testset "unit triangular products, $T" for T in (Float32, ComplexF32)
    S, R = rand(T, 4, 4), rand(T, 4, 4)
    @test testf((S, R) -> UnitLowerTriangular(S) * UnitUpperTriangular(R), S, R)
end

@testset "false is a strong zero in products, $T" for T in (Float32, ComplexF32)
    n = 4
    nan(d...) = fill(T(NaN), d...)
    A, B, x = rand(T, n, n), rand(T, n, n), rand(T, n)

    @test testf((C, A, B) -> mul!(C, A, B, false, true), rand(T, n, n), nan(n, n), B)
    @test testf((C, A, B) -> mul!(C, A, B, true, false), nan(n, n), A, B)
    @test testf((y, A, x) -> mul!(y, A, x, false, true), rand(T, n), nan(n, n), x)
    @test testf((y, A, x) -> mul!(y, A, x, true, false), nan(n), A, x)
    @test testf((C, A, B) -> mul!(C, Symmetric(A), B, true, false), nan(n, n), A, B)
    @test testf((y, A, x) -> mul!(y, Symmetric(A), x, true, false), nan(n), A, x)
    @test testf((C, A, B) -> mul!(C, UpperTriangular(A), B), nan(n, n), A, B)
end

@testset "false is a strong zero in BLAS 1 and extensions, $T" for T in (Float32, ComplexF32)
    n = 4
    nan(d...) = fill(T(NaN), d...)
    A, x = rand(T, n, n), rand(T, n)

    @test testf((C, A) -> mul!(C, A', A, true, false), nan(n, n), A)
    @test testf((C, A) -> transpose!(C, A), nan(n, n), A)
    @test testf((C, x, A) -> mul!(C, Diagonal(x), A), nan(n, n), x, A)

    @testset "$(isnothing(rows) ? "dense" : "rows $rows")" for rows in (nothing, 1:2:12)
        v(x) = isnothing(rows) ? x : view(x, rows)
        m = isnothing(rows) ? 6 : 12
        x, y = rand(T, m), rand(T, m)
        @test testf(x -> rmul!(v(x), false), nan(m))
        @test testf((x, y) -> axpby!(T(2), v(x), false, v(y)), x, nan(m))
        @test testf((x, y) -> axpby!(false, v(x), T(3), v(y)), nan(m), y)
        @test testf((x, y) -> map(copy, rotate!(v(x), v(y), false, true)), nan(m), y; nans=true)
    end
end

@testset "Diagonal" begin
    @testset "norm(::Diagonal, $p)" for p in (2, 1, Inf, -Inf, 0, -1)
        @test testf(d -> norm(Diagonal(d), p), rand(Float32, 4))
    end
    @test_throws SingularException inv(Diagonal(CuArray(Float32[1, 0, 2])))
end

@testset "dot of strided views, $T" for T in (Float16, Float32, ComplexF16, ComplexF32)
    x, y = rand(T, 12), rand(T, 12)
    @test testf((x, y) -> dot(view(x, 1:2:12), view(y, 1:2:12)), x, y)
    @test testf((x, y) -> dot(view(x, 12:-2:1), view(y, 1:2:12)), x, y)
    T <: Complex && @test testf((x, y) -> transpose(view(x, 1:2:12)) * view(y, 1:2:12), x, y)
end

# cuBLAS accumulates half-precision dot products in single precision, also when the operands
# are the same array
@testset "dot(x, x) of Float16" begin
    x = CuArray(fill(Float16(1e-4), 100))
    @test dot(x, x) ≈ Float16(1e-6)
end
