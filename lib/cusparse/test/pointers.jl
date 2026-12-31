using Adapt
using CUDACore: GPUArrays
using CUDACore.GPUArrays: GPUSparseMatrixCSC, GPUSparseMatrixCSR

# Matrices with wider pointers must bypass cuSPARSE, and keep their pointer type in GPUArrays'
# operations.
@testset "$S{$T} with 64-bit pointers and 32-bit indices" for
        T in (Float32, ComplexF64),
        (S, Alias) in ((GPUSparseMatrixCSR, CuSparseMatrixCSR), (GPUSparseMatrixCSC, CuSparseMatrixCSC))
    H = sprand(T, 30, 30, 0.2) + I
    narrow = Alias(H)
    ptr, ind, val = GPUArrays.sparse_buffers(narrow)
    A = S(CuVector{Int64}(ptr), ind, val, size(H))
    @test narrow isa Alias{T, Cint}
    @test !(A isa AbstractCuSparseMatrix)

    function matches(B, ref, Tp, Ti=Cint)
        GPUArrays.check_structure(B)
        ptr, ind, _ = GPUArrays.sparse_buffers(B)
        return ptr isa CuVector{Tp} && ind isa CuVector{Ti} && SparseMatrixCSC(B) ≈ ref
    end

    x, X = rand(T, 30), rand(T, 30, 3)
    dx, dX = CuVector(x), CuMatrix(X)

    vendor(f, args...) = which(f, map(Core.Typeof, args)).module === cuSPARSE
    for (B, expected) in ((narrow, true), (A, false))
        @test vendor(GPUArrays.sparse_mv!, 'N', true, B, dx, false, similar(dx)) == expected
        @test vendor(GPUArrays.sparse_mm!, 'N', 'N', true, B, dX, false, similar(dX)) == expected
        @test vendor(GPUArrays.sparse_mm!, 'N', 'T', true, dX, B, false, similar(dX)) == expected
        @test vendor(GPUArrays.sparse_gemm, B, B) == expected
        @test vendor(GPUArrays.sparse_sv!, 'U', 'N', 'N', B, dx, similar(dx)) == expected
        @test vendor(GPUArrays.sparse_sm!, 'U', 'N', 'N', B, dX, similar(dX)) == expected
        @test vendor(S === GPUSparseMatrixCSR ? GPUSparseMatrixCSC : GPUSparseMatrixCSR, B) == expected
    end

    # products and sums
    for op in (identity, transpose, adjoint)
        @test Array(op(A) * dx) ≈ op(H) * x
        @test Array(op(A) * dX) ≈ op(H) * X
        @test Array(transpose(dX) * op(A)) ≈ transpose(X) * op(H)
    end
    @test matches(A * A, H * H, Int64)
    @test matches(A * narrow, H * H, Int64)
    @test matches(narrow * A, H * H, Int64)
    @test matches(A + A, 2H, Int64)
    @test matches(A + narrow, 2H, Int64)
    @test matches(copy(transpose(A)), transpose(H), Int64)
    @test matches(copy(A'), H', Int64)

    # preserve the pointer type unless the caller specifies an index type
    for D in (CuSparseMatrixCSC, CuSparseMatrixCSR)
        @test matches(D(A), H, Int64)
        @test matches(D{ComplexF32}(A), H, Int64)
        @test matches(D(transpose(A)), transpose(H), Int64)
        @test matches(D(adapt(Array, A)), H, Int64)
        dA = D{T, Cint}(A)
        @test dA isa D{T, Cint}
        @test matches(dA, H, Cint)
        # constructors from buffers give both the same type
        @test D(CuVector{Int64}(ptr), ind, val, size(H)) isa D{T, Cint}
        @test D{T, Int64}(ptr, ind, val, size(H)) isa D{T, Int64}
        # zero-based buffers
        Z = D(cuSPARSE.shift_indices(A, -1); index='Z')
        @test matches(cuSPARSE.shift_indices(Z, 1), H, Int64)
    end
    @test matches(CuSparseMatrixCOO(A), H, Cint)
    @test SparseMatrixCSC(CuSparseMatrixBSR(A, 2)) ≈ H

    @test which(CuArray{T, 2, CUDACore.DeviceMemory}, Tuple{typeof(A)}).module === cuSPARSE
    @test CuArray(A) isa CuMatrix{T}
    @test Array(CuArray(A)) == H
    @test Array(CuMatrix{ComplexF64}(A)) == H

    # triangular solves require cuSPARSE, whose wrappers reject mixed index types
    @test_throws ArgumentError UpperTriangular(A) \ dx
    @test_throws MethodError cuSPARSE.mv!('N', one(T), A, dx, zero(T), similar(dx))
end
