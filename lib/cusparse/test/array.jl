using Adapt

@testset "array" begin
    x = sprand(m,0.2)
    d_x = CuSparseVector(x)
    @test length(d_x) == m
    @test size(d_x)   == (m,)
    @test size(d_x,1) == m
    @test size(d_x,2) == 1
    @test ndims(d_x)  == 1
    dense_d_x = CuVector(x)
    ctx = :module => @__MODULE__
    CUDACore.@allowscalar begin
        inds, vals = findnz(x)
        @test sprint(show, d_x; context=ctx) == "sparsevec($(Int32.(inds)), $vals, $m)"
        @test sprint(show, MIME"text/plain"(), d_x; context=ctx) == replace(sprint(show, MIME"text/plain"(), x; context=ctx), "SparseVector{Float64, Int64} with $(nnz(x)) stored entries"=>"GPUSparseVector{Float64, Int32} with $(nnz(x)) stored entries in CuArray")
        @test Array(d_x[:])        == x[:]
        @test d_x[firstindex(d_x)] == x[firstindex(x)]
        @test d_x[div(end, 2)]     == x[div(end, 2)]
        @test d_x[end]             == x[end]
        @test Array(d_x[firstindex(d_x):end]) == x[firstindex(x):end]
        @test Array(dense_d_x[firstindex(d_x):end]) == x[firstindex(x):end]
        # densifying a sparse vector goes through `cusparseScatter`, which is part of
        # the generic API introduced in cuSPARSE 11.0
        if cuSPARSE.version() >= v"11"
            dense_d_x2 = CuVector(d_x)
            @test Array(dense_d_x2[firstindex(d_x):end]) == x[firstindex(x):end]
        end
    end
    @test_throws BoundsError d_x[firstindex(d_x) - 1]
    @test_throws BoundsError d_x[end + 1]
    @test nnz(d_x)    == nnz(x)
    @test Array(nonzeros(d_x)) == nonzeros(x)
    @test Array(nonzeroinds(d_x)) == nonzeroinds(x)
    @test Array(rowvals(d_x)) == nonzeroinds(x)
    @test nnz(d_x)    == length(nonzeros(d_x))
    d_y = copy(d_x)
    CUDACore.unsafe_free!(d_y)
    x = sprand(m,0.2)
    d_x = CuSparseMatrixCSC{Float64}(x)
    @test size(d_x) == (m, 1)
    x = sprand(m,n,0.2)
    d_x = CuSparseMatrixCSC(x)
    d_tx = CuSparseMatrixCSC(transpose(x))
    d_ax = CuSparseMatrixCSC(adjoint(x))
    @test size(d_tx) == (n,m)
    @test size(d_ax) == (n,m)
    @test CuSparseMatrixCSC(d_x) === d_x
    @test length(d_x) == m*n
    @test size(d_x)   == (m,n)
    @test size(d_x,1) == m
    @test size(d_x,2) == n
    @test size(d_x,3) == 1
    @test ndims(d_x)  == 2
    CUDACore.@allowscalar begin
        @test sprint(show, d_x; context=ctx) == sprint(show, SparseMatrixCSC(d_x); context=ctx)
        @test sprint(show, MIME"text/plain"(), d_x; context=ctx) == replace(sprint(show, MIME"text/plain"(), x; context=ctx), "SparseMatrixCSC{Float64, Int64} with $(nnz(x)) stored entries"=>"GPUSparseMatrixCSC{Float64, Int32} with $(nnz(x)) stored entries in CuArray")
        @test Array(d_x[:])        == x[:]
        @test d_x[:, :]            == x[:, :]
        @test d_tx[:, :]           == transpose(x)[:, :]
        @test d_ax[:, :]           == adjoint(x)[:, :]
        @test d_x[(1, 1)]          == x[1, 1]
        @test d_x[firstindex(d_x)] == x[firstindex(x)]
        @test d_x[div(end, 2)]     == x[div(end, 2)]
        @test d_x[end]             == x[end]
        @test d_x[firstindex(d_x), firstindex(d_x)] == x[firstindex(x), firstindex(x)]
        @test d_x[div(end, 2), div(end, 2)]         == x[div(end, 2), div(end, 2)]
        @test d_x[end, end]        == x[end, end]
        @test Array(d_x[firstindex(d_x):end]) == x[:]
        for i in 1:size(x, 2)
            @test Array(d_x[:, i]) == x[:, i]
        end
    end
    @test_throws BoundsError d_x[firstindex(d_x) - 1]
    @test_throws BoundsError d_x[end + 1]
    @test_throws BoundsError d_x[firstindex(d_x) - 1, firstindex(d_x) - 1]
    @test_throws BoundsError d_x[end + 1, end + 1]
    @test_throws BoundsError d_x[firstindex(d_x) - 1:end + 1, :]
    @test_throws BoundsError d_x[firstindex(d_x) - 1, :]
    @test_throws BoundsError d_x[end + 1, :]
    @test_throws BoundsError d_x[:, firstindex(d_x) - 1:end + 1]
    @test_throws BoundsError d_x[:, firstindex(d_x) - 1]
    @test_throws BoundsError d_x[:, end + 1]
    @test nnz(d_x)    == nnz(x)
    @test Array(nonzeros(d_x)) == nonzeros(x)
    @test nnz(d_x)    == length(nonzeros(d_x))
    @test !issymmetric(d_x)
    @test !ishermitian(d_x)
    @test_throws BoundsError size(d_x,0)
    @test_throws DimensionMismatch cuSPARSE.CuSparseVector(x)
    d_y = copy(d_x)
    CUDACore.unsafe_free!(d_y)
    y = sprand(k,n,0.2)
    d_y = CuSparseMatrixCSC(y)
    @test_throws DimensionMismatch copyto!(d_y,d_x)
    x = sprand(m,n,0.2)
    d_x = CuSparseMatrixCOO(x)
    d_tx = CuSparseMatrixCOO(transpose(x))
    d_ax = CuSparseMatrixCOO(adjoint(x))
    d_tcx = CuSparseMatrixCOO(transpose(CuSparseMatrixCSC(x)))
    d_acx = CuSparseMatrixCOO(adjoint(CuSparseMatrixCSC(x)))
    # reordered I, J to test other indexing path
    d_rx = CuSparseMatrixCOO{eltype(d_x), Int32}(copy(d_x.colInd), copy(d_x.rowInd), copy(d_x.nzVal))
    @test CuSparseMatrixCOO(d_x) === d_x
    @test length(d_x) == m*n
    @test size(d_x)   == (m,n)
    @test size(d_rx)  == (n,m)
    @test size(d_x,1) == m
    @test size(d_x,2) == n
    @test size(d_x,3) == 1
    @test ndims(d_x)  == 2
    d_x2 = copy(d_x)
    @test d_x2 isa CuSparseMatrixCOO
    @test size(d_x2) == size(d_x)
    @test length(d_x) == length(x)
    CUDACore.@allowscalar begin
        @test Array(d_x[:])        == x[:]
        @test d_x[firstindex(d_x)] == x[firstindex(x)]
        @test d_x[div(end, 2)]     == x[div(end, 2)]
        @test d_x[end]             == x[end]
        @test d_tx[:, 1]           == transpose(x)[:, 1]
        @test d_ax[1, :]           == adjoint(x)[1, :]
        @test d_tcx[:, 1]          == transpose(x)[:, 1]
        @test d_acx[1, :]          == adjoint(x)[1, :]
        @test d_rx[:, 1]           == transpose(x)[:, 1]
        @test d_rx[1, :]           == transpose(x)[1, :]
        @test d_x[firstindex(d_x), firstindex(d_x)] == x[firstindex(x), firstindex(x)]
        @test d_x[div(end, 2), div(end, 2)]         == x[div(end, 2), div(end, 2)]
        @test d_x[end, end]        == x[end, end]
        @test Array(d_x[firstindex(d_x):end]) == x[:]
        for i in 1:size(x, 2)
            @test Array(d_x[:, i]) == x[:, i]
        end
        for i in 1:size(x, 1)
            @test Array(d_x[i, :]) == x[i, :]
        end
    end
    # regression test for #3100: scalar getindex at every (i, j)
    let dense = sparse(reshape(1:16, 4, 4)),
        d_dense = CuSparseMatrixCOO(dense)
        CUDACore.@allowscalar begin
            for j in axes(dense, 2), i in axes(dense, 1)
                @test d_dense[i, j] == dense[i, j]
            end
        end
    end
    # sparse case with empty rows and missing entries
    let s = sparse([1, 1, 3, 4], [1, 3, 2, 4], [10, 20, 30, 40], 4, 4),
        d_s = CuSparseMatrixCOO(s)
        CUDACore.@allowscalar begin
            for j in axes(s, 2), i in axes(s, 1)
                @test d_s[i, j] == s[i, j]
            end
        end
    end
    # Sort unsorted buffers before indexing. COO entries must be ordered by row, then column.
    let dense = sparse(reshape(1:16, 4, 4)),
        d_scrambled = sort_coo(CuSparseMatrixCOO(
            CuArray(Int32[1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4,4]),
            CuArray(Int32[4,2,1,3, 2,4,3,1, 3,1,4,2, 1,4,2,3]),
            CuArray([13,5,1,9, 6,14,10,2, 11,3,15,7, 4,16,8,12]),
            (4, 4)))
        CUDACore.@allowscalar begin
            for j in axes(dense, 2), i in axes(dense, 1)
                @test d_scrambled[i, j] == dense[i, j]
            end
        end
    end
    # CSR with unsorted column indices within each row
    let dense = sparse(reshape(1:16, 4, 4)),
        d_scrambled = sort_csr(CuSparseMatrixCSR(
            CuArray(Int32[1, 5, 9, 13, 17]),
            CuArray(Int32[4,2,1,3, 2,4,3,1, 3,1,4,2, 1,4,2,3]),
            CuArray([13,5,1,9, 6,14,10,2, 11,3,15,7, 4,16,8,12]),
            (4, 4)))
        CUDACore.@allowscalar begin
            for j in axes(dense, 2), i in axes(dense, 1)
                @test d_scrambled[i, j] == dense[i, j]
            end
        end
    end
    # CSC with unsorted row indices within each column
    let dense = sparse(reshape(1:16, 4, 4)),
        d_scrambled = sort_csc(CuSparseMatrixCSC(
            CuArray(Int32[1, 5, 9, 13, 17]),
            CuArray(Int32[4,2,1,3, 2,4,3,1, 3,1,4,2, 1,4,2,3]),
            CuArray([4,2,1,3, 6,8,7,5, 11,9,12,10, 13,16,14,15]),
            (4, 4)))
        CUDACore.@allowscalar begin
            for j in axes(dense, 2), i in axes(dense, 1)
                @test d_scrambled[i, j] == dense[i, j]
            end
        end
    end
    # BSR in both block layouts, with missing blocks, and with blocks that extend past
    # the matrix
    for dims in ((6, 6), (5, 7)), dir in ('R', 'C'), Ti in (Int32, Int64)
        s = sparse(reshape(1.0:prod(dims), dims))
        s[1:2, 3:4] .= 0
        s[3:4, :] .= 0
        dropzeros!(s)
        d_s = CuSparseMatrixBSR{Float64}(CuSparseMatrixCSR{Float64, Ti}(s), 2; dir)
        CUDACore.@allowscalar begin
            @test [d_s[i, j] for i in axes(s, 1), j in axes(s, 2)] == s
            @test_throws BoundsError d_s[0, 1]
            @test_throws BoundsError d_s[dims[1] + 1, 1]
            @test_throws BoundsError d_s[1, dims[2] + 1]
        end
    end
    # Assemble repeated coordinates with `sparse` before indexing.
    CUDACore.@allowscalar begin
        let d_csr = sparse(CuArray(Int32[1, 1, 1]), CuArray(Int32[1, 1, 1]), CuArray([10, -3, -4]),
                           2, 2; fmt=:csr)
            @test d_csr[1, 1] == 3
            @test d_csr[2, 2] == 0
            @test d_csr[1, 2] == 0
        end
        let d_csc = sparse(CuArray(Int32[1, 1, 1]), CuArray(Int32[1, 1, 1]), CuArray([10, -3, -4]),
                           2, 2; fmt=:csc)
            @test d_csc[1, 1] == 3
            @test d_csc[2, 2] == 0
            @test d_csc[2, 1] == 0
        end
        let d_coo = sparse(CuArray(Int32[1, 1, 1]), CuArray(Int32[1, 1, 1]), CuArray([10, -3, -4]),
                           2, 2; fmt=:coo)
            @test d_coo[1, 1] == 3
            @test d_coo[2, 2] == 0
            @test d_coo[1, 2] == 0
        end
        let d_vec = sparsevec(CuArray(Int32[3, 1, 3]), CuArray([10, 7, -4]), 4)
            @test d_vec[1] == 7
            @test d_vec[3] == 6
            @test d_vec[2] == 0
            @test d_vec[4] == 0
        end
        # Bool duplicates combine via OR, not integer sum.
        let d_bool = CuSparseMatrixCSR(
                CuArray(Int32[1, 3, 3]),
                CuArray(Int32[1, 1]),
                CuArray([true, true]),
                (2, 2))
            @test d_bool[1, 1] === true
            @test d_bool[2, 2] === false
        end
    end
    y = sprand(k,n,0.2)
    d_y = CuSparseMatrixCOO(y)
    @test_throws DimensionMismatch copyto!(d_y,d_x)
    d_y = CuSparseMatrixCSR(d_y)
    d_x = CuSparseMatrixCSR(d_x)
    d_z = copy(d_x)
    CUDACore.unsafe_free!(d_z)
    @test CuSparseMatrixCSR(d_x) === d_x
    @test reshape(d_x, :, :, 1, 1, 1) isa CuSparseArrayCSR
    @test_throws ArgumentError("Cannot repeat matrix dimensions of CuSparseCSR") repeat(d_x, 2, 1, 3)
    @test repeat(d_x, 1, 1, 3) isa CuSparseArrayCSR
    @test reshape(repeat(d_x, 1, 1, 3), size(d_x, 1), size(d_x, 2), 3, 1, 1) isa CuSparseArrayCSR
    # to hit the CuSparseArrayCSR path
    CUDACore.unsafe_free!(repeat(d_x, 1, 1, 3))
    CUDACore.@allowscalar begin
        @test startswith(sprint(show, MIME"text/plain"(), repeat(d_x, 1, 1, 2); context=ctx), "$m×$n×2 CuSparseArrayCSR{Float64, Int32, 3} with $(2*nnz(d_x)) stored entries:\n")
    end
    @test length(d_x) == m*n
    @test_throws DimensionMismatch copyto!(d_y,d_x)
    CUDACore.@allowscalar begin
        for i in 1:size(y, 1)
          @test d_y[i, :] ≈ y[i, :]
        end
        for j in 1:size(y, 2)
          @test d_y[:, j] ≈ y[:, j]
        end
        @test d_y[1, 1] ≈ y[1, 1]
    end
    d_y = CuSparseMatrixBSR(d_y, blockdim)
    d_x = CuSparseMatrixBSR(d_x, blockdim)
    @test CuSparseMatrixBSR(d_x) === d_x
    d_z = copy(d_x)
    CUDACore.unsafe_free!(d_z)
    @test_throws DimensionMismatch copyto!(d_y,d_x)
    d_y_mat = CuMatrix{eltype(d_y)}(d_y)
    CUDACore.@allowscalar begin
        @test d_y[1, 1] ≈ y[1, 1]
        @test d_y_mat[1, 1] ≈ y[1, 1]
    end
    x = sprand(m,0.2)
    d_x = CuSparseVector(x)
    @test size(d_x, 1) == m
    @test size(d_x, 2) == 1
    @test_throws BoundsError size(d_x, 0)
    y = sprand(n,0.2)
    d_y = CuSparseVector(y)
    @test_throws DimensionMismatch copyto!(d_y,d_x)
    x = sprand(m,m,0.2)
    d_x = Symmetric(CuSparseMatrixCSC(x + transpose(x)))
    @test issymmetric(d_x)
    x = sprand(ComplexF64, m, m, 0.2)
    d_x = Hermitian(CuSparseMatrixCSC(x + x'))
    @test ishermitian(d_x)
    d_x = Hermitian{ComplexF64}(CuSparseMatrixCSC(x + x'))
    @test ishermitian(d_x)
    x = sprand(m,m,0.2)
    d_x = UpperTriangular(CuSparseMatrixCSC(x))
    @test istriu(d_x)
    @test !istril(d_x)
    d_x = LowerTriangular(CuSparseMatrixCSC(x))
    @test !istriu(d_x)
    @test istril(d_x)
    d_x = UpperTriangular(transpose(CuSparseMatrixCSC(x)))
    @test istriu(d_x)
    @test !istril(d_x)
    d_x = LowerTriangular(transpose(CuSparseMatrixCSC(x)))
    @test !istriu(d_x)
    @test istril(d_x)
    d_x = UpperTriangular(triu(transpose(CuSparseMatrixCSC(x)), 1))
    @test istriu(d_x)
    @test !istril(d_x)
    d_x = UpperTriangular(triu(adjoint(CuSparseMatrixCSC(x)), 1))
    @test istriu(d_x)
    @test !istril(d_x)
    d_x = LowerTriangular(tril(transpose(CuSparseMatrixCSC(x)), -1))
    @test !istriu(d_x)
    @test istril(d_x)
    d_x = LowerTriangular(tril(adjoint(CuSparseMatrixCSC(x)), -1))
    @test !istriu(d_x)
    @test istril(d_x)

    A = sprand(n, n, 0.2)
    i, j, v = findnz(A)
    d_A = CuSparseMatrixCSC(A)
    @test Array(getcolptr(d_A)) == getcolptr(A)
    @testset "findnz $SparseMatrixType" for SparseMatrixType in
            (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
        d_A = SparseMatrixType(A)
        d_i, d_j, d_v = findnz(d_A)
        @test Array(d_i) == i
        @test Array(d_j) == j
        @test Array(d_v) == v
    end
    i = unique(sort(rand(1:n, 10)))
    vals = rand(length(i))
    d_i = CuArray(i)
    d_vals = CuArray(vals)
    v = sparsevec(i, vals, n)
    d_v = sparsevec(d_i, d_vals, n)
    @test Array(nonzeroinds(d_v)) == v.nzind
    @test Array(d_v.nzVal) == v.nzval
    @test length(d_v) == v.n

    # `cu` should propagate the requested memory type to inner CuArrays (#2974),
    # and apply the same opinionated eltype conversion as the dense path
    let A = sprand(ComplexF64, m, n, 0.2)
        d_A = cu(A; unified=true)
        @test d_A isa CuSparseMatrixCSC{ComplexF32}
        @test d_A.colPtr isa CuArray{Int32, 1, CUDACore.UnifiedMemory}
        @test d_A.rowVal isa CuArray{Int32, 1, CUDACore.UnifiedMemory}
        @test d_A.nzVal  isa CuArray{ComplexF32, 1, CUDACore.UnifiedMemory}

        d_A = cu(A)
        @test d_A isa CuSparseMatrixCSC{ComplexF32}
        @test d_A.colPtr isa CuArray{Int32, 1, CUDACore.DeviceMemory}
        @test d_A.rowVal isa CuArray{Int32, 1, CUDACore.DeviceMemory}
        @test d_A.nzVal  isa CuArray{ComplexF32, 1, CUDACore.DeviceMemory}
    end
    let B = sprand(Float64, m, n, 0.2)
        d_B = cu(B; unified=true)
        @test d_B isa CuSparseMatrixCSC{Float32}
        @test d_B.nzVal isa CuArray{Float32, 1, CUDACore.UnifiedMemory}
    end
    let v = sprand(Float64, m, 0.2)
        d_v = cu(v; unified=true)
        @test d_v isa CuSparseVector{Float32}
        @test d_v.nzInd isa CuArray{Int32, 1, CUDACore.UnifiedMemory}
        @test d_v.nzVal isa CuArray{Float32, 1, CUDACore.UnifiedMemory}
    end
    # Float16 should be preserved (matching dense `cu` semantics)
    let A = SparseMatrixCSC{Float16}(sprand(Float32, m, n, 0.2))
        d_A = cu(A; unified=true)
        @test d_A isa CuSparseMatrixCSC{Float16}
        @test d_A.nzVal isa CuArray{Float16, 1, CUDACore.UnifiedMemory}
    end
    # the plain constructor must keep its non-opinionated semantics
    let A = sprand(Float64, m, n, 0.2)
        @test CuSparseMatrixCSC(A) isa CuSparseMatrixCSC{Float64}
    end

    @testset "adapt" begin
        # CPU sparse array to specific GPU sparse array
        let A = sprand(Float64, m, n, 0.2)
            @test Adapt.adapt(CuSparseMatrixCSC, A) isa CuSparseMatrixCSC{Float64}
            @test Adapt.adapt(CuSparseMatrixCSR, A) isa CuSparseMatrixCSR{Float64}
            @test Adapt.adapt(CuSparseMatrixCOO, A) isa CuSparseMatrixCOO{Float64}
            @test Adapt.adapt(CuSparseMatrixCSC{Float32}, A) isa CuSparseMatrixCSC{Float32}
            @test Adapt.adapt(CuSparseMatrixCSR{Float32}, A) isa CuSparseMatrixCSR{Float32}
            @test Adapt.adapt(CuSparseMatrixCOO{Float32}, A) isa CuSparseMatrixCOO{Float32}
            @test Adapt.adapt(CuSparseMatrixCSC{Float32, Int64}, A) isa CuSparseMatrixCSC{Float32, Int64}
            @test Adapt.adapt(CuSparseMatrixCSR{Float32, Int64}, A) isa CuSparseMatrixCSR{Float32, Int64}
            @test Adapt.adapt(CuSparseMatrixCOO{Float32, Int64}, A) isa CuSparseMatrixCOO{Float32, Int64}
        end
        let v = sprand(Float64, m, 0.2)
            @test Adapt.adapt(CuSparseVector, v) isa CuSparseVector{Float64}
            @test Adapt.adapt(CuSparseVector{Float32}, v) isa CuSparseVector{Float32}
            @test Adapt.adapt(CuSparseVector{Float32, Int64}, v) isa CuSparseVector{Float32, Int64}
        end

        # CuArray target keeps defaults
        let A = sprand(Float64, m, n, 0.2)
            @test Adapt.adapt(CuArray, A) isa CuSparseMatrixCSC{Float64}
            @test Adapt.adapt(CuArray{Float32}, A) isa CuSparseMatrixCSC{Float32}
        end
        let v = sprand(Float64, m, 0.2)
            @test Adapt.adapt(CuArray, v) isa CuSparseVector{Float64}
            @test Adapt.adapt(CuArray{Float32}, v) isa CuSparseVector{Float32}
        end

        # partially specified CuArray targets also produce sparse arrays
        let A = sprand(Float64, m, n, 0.2)
            dA = Adapt.adapt(CuMatrix, A)
            @test dA isa CuSparseMatrixCSC{Float64}
            @test dA.nzVal isa CuArray{Float64, 1, CUDACore.default_memory}
            dA = Adapt.adapt(CuArray{<:Any, <:Any, CUDACore.UnifiedMemory}, A)
            @test dA isa CuSparseMatrixCSC{Float64}
            @test dA.nzVal isa CuArray{Float64, 1, CUDACore.UnifiedMemory}
            dA = Adapt.adapt(CuArray{Float32, <:Any, CUDACore.UnifiedMemory}, A)
            @test dA isa CuSparseMatrixCSC{Float32}
            @test dA.nzVal isa CuArray{Float32, 1, CUDACore.UnifiedMemory}
        end
        let v = sprand(Float64, m, 0.2)
            dv = Adapt.adapt(CuArray{<:Any, <:Any, CUDACore.UnifiedMemory}, v)
            @test dv isa CuSparseVector{Float64}
            @test dv.nzVal isa CuArray{Float64, 1, CUDACore.UnifiedMemory}
        end
    end

    @testset "similar (out-of-shape) — $SparseT" for SparseT in
            (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
        A = SparseT(sprand(Float32, m, n, 0.2))
        Ti = typeof(A).parameters[2]
        # 2D — sparse, with Ti inherited from source
        @test similar(A, 4, 4)            isa SparseT{Float32, Ti}
        @test similar(A, Float64, (4, 4)) isa SparseT{Float64, Ti}
        # 1D — sparse vector, with Ti inherited from source
        @test similar(A, 7)               isa CuSparseVector{Float32, Ti}
        @test similar(A, Float64, (7,))   isa CuSparseVector{Float64, Ti}
        @test length(similar(A, 7))       == 7
        # N≥3 — dense CuArray, matching SparseArrays.jl's fallback to Array (issue #3061)
        for shape in ((4, 4, 4), (3, 4, 5, 2))
            @test similar(A, shape...)          isa CuArray{Float32, length(shape)}
            @test similar(A, shape)             isa CuArray{Float32, length(shape)}
            @test similar(A, Float64, shape...) isa CuArray{Float64, length(shape)}
            @test similar(A, Float64, shape)    isa CuArray{Float64, length(shape)}
            @test size(similar(A, shape...))    == shape
        end
    end

    @testset "similar of a BSR matrix keeps the number of entries" begin
        A = CuSparseMatrixBSR(CuSparseMatrixCSR(sprand(Float32, m, n, 0.2)), blockdim)
        for B in (similar(A), similar(A, Float64), similar(A, Float64, Int64))
            @test nnz(B) == nnz(A) == length(nonzeros(B))
        end
    end

    @testset "similar (out-of-shape) returns a valid empty matrix" begin
        A = sprand(Float32, m, n, 0.2)
        csc = CuSparseMatrixCSC(A)
        csr = CuSparseMatrixCSR(A)
        bsr = CuSparseMatrixBSR(csr, blockdim)
        @testset for dims in ((10, 15), (10, 0), (0, 15)), T in ((), (Float64, Int64))
            @test Array(similar(csc, T..., dims...).colPtr) == ones(dims[2] + 1)
            @test Array(similar(csr, T..., dims...).rowPtr) == ones(dims[1] + 1)
            @test Array(similar(bsr, T..., dims...).rowPtr) == ones(dims[1] ÷ blockdim + 1)
            for B in (csc, csr, bsr)
                @test SparseMatrixCSC(similar(B, T..., dims...)) == spzeros(dims...)
            end
        end
        # partial blocks have a pointer too
        @test Array(similar(bsr, blockdim + 1, blockdim).rowPtr) == ones(3)
    end

    @testset "similar (explicit Ti override) — $SparseT" for SparseT in
            (CuSparseMatrixCSC, CuSparseMatrixCSR, CuSparseMatrixCOO)
        A = SparseT(sprand(Float32, m, n, 0.2))
        # Structure-preserving (no dims): types swap, sparsity pattern copied
        let B = similar(A, Float64, Int64)
            @test B isa SparseT{Float64, Int64}
            @test size(B) == size(A)
            @test nnz(B) == nnz(A)
        end
        # 2D with explicit Ti
        @test similar(A, Float64, Int64, 4, 4)      isa SparseT{Float64, Int64}
        @test similar(A, Float64, Int64, (4, 4))    isa SparseT{Float64, Int64}
        # 1D with explicit Ti
        @test similar(A, Float64, Int64, 7)         isa CuSparseVector{Float64, Int64}
        @test similar(A, Float64, Int64, (7,))      isa CuSparseVector{Float64, Int64}
        # Arrays with three or more dimensions are dense.
        @test similar(A, Float64, Int64, (4, 4, 4)) isa CuArray{Float64, 3}
    end
end

@testset "copyto! to the CPU" begin
    x = sprand(ComplexF64, m, n, 0.2)
    d_x = CuSparseMatrixCSC(x)
    # the destination can have more or fewer entries, and other element and index types
    for y in (spzeros(ComplexF64, Int32, m, n), spzeros(ComplexF64, m, n),
              sprand(ComplexF64, m, n, 0.9), spzeros(ComplexF32, m, n))
        @test copyto!(y, d_x) === y
        @test y == convert(typeof(y), x)
    end
    for d_x in (CuSparseMatrixCSC(x), CuSparseMatrixCSR(x), CuSparseMatrixCOO(x),
                CuSparseMatrixBSR(CuSparseMatrixCSR(x), blockdim))
        y = sprand(ComplexF64, m, n, 0.9)
        @test copyto!(y, d_x) === y
        @test y == x
        @test_throws DimensionMismatch copyto!(spzeros(ComplexF64, n, m), d_x)

        # sources without entries, including ones from `similar`
        for dims in ((m, n), (m, 0), (0, n))
            y = sprand(ComplexF64, dims..., 0.9)
            copyto!(y, similar(d_x, dims...))
            @test getcolptr(y) == ones(dims[2] + 1)
            @test isempty(rowvals(y)) && isempty(nonzeros(y))
        end
    end
    y = copy(x)
    @test copyto!(y, CuSparseMatrixCSC(spzeros(ComplexF64, m, n))) == spzeros(m, n)

    # partial blocks
    x = sprand(4, 5, 0.6)
    d_x = CuSparseMatrixBSR(CuSparseMatrixCSR(x), 2)
    @test copyto!(spzeros(4, 5), d_x) == x
    @test_throws DimensionMismatch copyto!(spzeros(4, 6), d_x)

    x = sprand(m, 0.2)
    d_x = CuSparseVector(x)
    for y in (spzeros(Float64, Int32, m), spzeros(m), sprand(m, 0.9))
        @test copyto!(y, d_x) === y
        @test y == x
    end
    @test_throws DimensionMismatch copyto!(spzeros(n), d_x)
end

@testset "constructors from buffers" begin
    ptr, ind, val = CuVector([1, 2, 3]), CuVector([2, 1]), CuVector([3f0, 4f0])
    A = sparse([1, 2], [2, 1], [3f0, 4f0])

    # the indices are `Cint` by default
    for (S, args) in ((CuSparseMatrixCSR, (ptr, ind, val, (2, 2))),
                      (CuSparseMatrixCSC, (ptr, ind, reverse(val), (2, 2))),
                      (CuSparseMatrixCOO, (CuVector([1, 2]), ind, val, (2, 2))),
                      (CuSparseVector, (CuVector([1, 2]), val, 2)))
        @test S(args...) isa S{Float32, Cint}
        @test S{Float64}(args...) isa S{Float64, Cint}
        @test S{Float32, Int64}(args...) isa S{Float32, Int64}
        S === CuSparseVector || @test SparseMatrixCSC(S(args...)) == A
    end
    @test CuSparseMatrixBSR(ptr, ind, val, 1, 'R', 2, (2, 2)) isa CuSparseMatrixBSR{Float32, Cint}
    @test CuSparseArrayCSR(reshape(ptr, :, 1), reshape(ind, :, 1), reshape(val, :, 1), (2, 2, 1)) isa
          CuSparseArrayCSR{Float32, Cint, 3}

    # the index type of the result determines the maximum size, not that of the buffers
    @test CuSparseVector(CuVector(Int8[1]), CuVector([2f0]), 128)[128:128] isa CuSparseVector{Float32, Cint}
    @test_throws ArgumentError CuSparseVector(CuVector([1]), CuVector([2f0]), 2^32)
    @test CuSparseVector{Float32, Int64}(CuVector([1]), CuVector([2f0]), 2^32) isa CuSparseVector{Float32, Int64}
end

@testset "deprecated properties" begin
    x = CuSparseVector(sparsevec([1, 3], [2f0, 4f0], 4))
    @test Array(@test_deprecated x.iPtr) == [1, 3]
    @test (@test_deprecated x.nnz) == 2
    @test_deprecated x.iPtr = CuVector(Cint[2, 4])
    @test SparseVector(x) == sparsevec([2, 4], [2f0, 4f0], 4)
    @test_deprecated x.nzVal = CuVector([5f0, 6f0])
    @test SparseVector(x) == sparsevec([2, 4], [5f0, 6f0], 4)
end

@testset "slicing BSR matrices" begin
    A = sprand(Float32, 4, 6, 0.5)
    dA = CuSparseMatrixBSR(CuSparseMatrixCSR(A), 2)
    dB = dA[:, :]
    @test dB isa CuSparseMatrixBSR{Float32}
    @test dB.blockDim == 2
    @test SparseMatrixCSC(dB) == A
    nonzeros(dB) .= 0
    @test SparseMatrixCSC(dA) == A
end
