# generic APIs

export gather!, scatter!, axpby!, rot!
export vv!, sv!, sm!, mv!, mm!, gemv, gemm, gemm!, sddmm!
export bmm!

## API functions

# implement Int conversions using reinterpreted Float
for (elty, felty) in ((:Int16, :Float16),
                      (:Int32, :Float32),
                      (:Int64, :Float64),
                      (:Int128, :ComplexF64))
    @eval begin
        function sparsetodense(coo::CuSparseMatrixCOO{$elty}, index::SparseChar, algo::cusparseSparseToDenseAlg_t=CUSPARSE_SPARSETODENSE_ALG_DEFAULT)
            version() < v"11.3" && throw(ErrorException("This operation is not supported by the current CUDA version."))
            m,n = size(coo)
            coo_compat = CuSparseMatrixCOO(
                coo.rowInd,
                coo.colInd,
                reinterpret($felty, coo.nzVal),
                size(coo)
            )
            B = CuMatrix{$felty}(undef, m, n)
            desc_sparse = CuSparseMatrixDescriptor(coo_compat, index)
            desc_dense = CuDenseMatrixDescriptor(B)

            function bufferSize()
                out = Ref{Csize_t}()
                cusparseSparseToDense_bufferSize(handle(), desc_sparse, desc_dense, algo, out)
                return out[]
            end
            with_workspace(bufferSize) do buffer
                cusparseSparseToDense(handle(), desc_sparse, desc_dense, algo, buffer)
            end
            return reinterpret($elty, B)
        end
        function sparsetodense(bsr::CuSparseMatrixBSR{$elty}, index::SparseChar, algo::cusparseSparseToDenseAlg_t=CUSPARSE_SPARSETODENSE_ALG_DEFAULT)
            version() < v"11.3" && throw(ErrorException("This operation is not supported by the current CUDA version."))
            m,n = size(bsr)
            bsr_compat = CuSparseMatrixBSR(
                bsr.rowPtr,
                bsr.colVal,
                reinterpret($felty, bsr.nzVal),
                bsr.blockDim,
                bsr.dir,
                bsr.nnzb,
                size(bsr)
            )
            B = CuMatrix{$felty}(undef, m, n)
            desc_sparse = CuSparseMatrixDescriptor(bsr_compat, index)
            desc_dense = CuDenseMatrixDescriptor(B)

            function bufferSize()
                out = Ref{Csize_t}()
                cusparseSparseToDense_bufferSize(handle(), desc_sparse, desc_dense, algo, out)
                return out[]
            end
            with_workspace(bufferSize) do buffer
                cusparseSparseToDense(handle(), desc_sparse, desc_dense, algo, buffer)
            end
            return reinterpret($elty, B)
        end
        function sparsetodense(csr::CuSparseMatrixCSR{$elty}, index::SparseChar, algo::cusparseSparseToDenseAlg_t=CUSPARSE_SPARSETODENSE_ALG_DEFAULT)
            version() < v"11.3" && throw(ErrorException("This operation is not supported by the current CUDA version."))
            m,n = size(csr)
            csr_compat = CuSparseMatrixCSR(
                csr.rowPtr,
                csr.colVal,
                reinterpret($felty, csr.nzVal),
                size(csr)
            )
            B = CuMatrix{$felty}(undef, m, n)
            desc_sparse = CuSparseMatrixDescriptor(csr_compat, index)
            desc_dense = CuDenseMatrixDescriptor(B)

            function bufferSize()
                out = Ref{Csize_t}()
                cusparseSparseToDense_bufferSize(handle(), desc_sparse, desc_dense, algo, out)
                return out[]
            end
            with_workspace(bufferSize) do buffer
                cusparseSparseToDense(handle(), desc_sparse, desc_dense, algo, buffer)
            end
            return reinterpret($elty, B)
        end
        function sparsetodense(csc::CuSparseMatrixCSC{$elty}, index::SparseChar, algo::cusparseSparseToDenseAlg_t=CUSPARSE_SPARSETODENSE_ALG_DEFAULT)
            csc_compat = CuSparseMatrixCSC(
                csc.colPtr,
                csc.rowVal,
                reinterpret($felty, csc.nzVal),
                size(csc)
            )
            return reinterpret($elty, sparsetodense(csc_compat, index, algo))
        end
    end
end

function sparsetodense(A::Union{CuSparseMatrixCSC{T},CuSparseMatrixCSR{T},CuSparseMatrixCOO{T}}, index::SparseChar, algo::cusparseSparseToDenseAlg_t=CUSPARSE_SPARSETODENSE_ALG_DEFAULT) where {T}
    if version() < v"11.3"
        # These generic conversions were introduced in cuSPARSE 11.3. Fall back to
        # legacy per-type routines, which only handle BLAS types and 32-bit indices.
        isa(A, Union{CuSparseMatrixCSR{T,Cint},CuSparseMatrixCSC{T,Cint}}) && T <: BlasFloat ||
            throw(ErrorException("This operation is not supported by the current CUDA version."))
        return sparsetodense_old(A, index)
    end
    m,n = size(A)
    B = CuMatrix{T}(undef, m, n)
    desc_sparse = CuSparseMatrixDescriptor(A, index)
    desc_dense = CuDenseMatrixDescriptor(B)

    function bufferSize()
        out = Ref{Csize_t}()
        cusparseSparseToDense_bufferSize(handle(), desc_sparse, desc_dense, algo, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        cusparseSparseToDense(handle(), desc_sparse, desc_dense, algo, buffer)
    end
    return B
end

function densetosparse(A::CuMatrix{T}, fmt::Symbol, index::SparseChar, algo::cusparseDenseToSparseAlg_t=CUSPARSE_DENSETOSPARSE_ALG_DEFAULT) where {T}
    fmt in (:coo, :csr, :csc) ||
        throw(ArgumentError("Format :$fmt not available, use :csc, :csr or :coo."))
    if version() < v"11.3"
        # These generic conversions were introduced in cuSPARSE 11.3. Fall back to
        # legacy per-type routines, which only handle BLAS types.
        T <: BlasFloat && fmt in (:csr, :csc) ||
            throw(ErrorException("This operation is not supported by the current CUDA version."))
        return densetosparse_old(A, fmt, index)
    end
    m,n = size(A)
    # the row or column pointers of a CSR or CSC matrix are computed by the analysis
    desc_sparse, ptr = if fmt == :coo
        CuSparseMatrixDescriptor(CuSparseMatrixCOO, T, Cint, m, n, index), nothing
    elseif fmt == :csr
        rowPtr = CuVector{Cint}(undef, m+1)
        CuSparseMatrixDescriptor(CuSparseMatrixCSR, rowPtr, T, Cint, m, n, index), rowPtr
    else
        colPtr = CuVector{Cint}(undef, n+1)
        CuSparseMatrixDescriptor(CuSparseMatrixCSC, colPtr, T, Cint, m, n, index), colPtr
    end
    desc_dense = CuDenseMatrixDescriptor(A)

    function bufferSize()
        out = Ref{Csize_t}()
        cusparseDenseToSparse_bufferSize(handle(), desc_dense, desc_sparse, algo, out)
        return out[]
    end
    return with_workspace(bufferSize) do buffer
        cusparseDenseToSparse_analysis(handle(), desc_dense, desc_sparse, algo, buffer)
        nnzB = Ref{Int64}()
        cusparseSpMatGetSize(desc_sparse, Ref{Int64}(), Ref{Int64}(), nnzB)
        if fmt == :coo
            rowInd = CuVector{Cint}(undef, nnzB[])
            colInd = CuVector{Cint}(undef, nnzB[])
            nzVal = CuVector{T}(undef, nnzB[])
            B = CuSparseMatrixCOO{T, Cint}(rowInd, colInd, nzVal, (m,n))
            cusparseCooSetPointers(desc_sparse, B.rowInd, B.colInd, B.nzVal)
        elseif fmt == :csr
            colVal = CuVector{Cint}(undef, nnzB[])
            nzVal = CuVector{T}(undef, nnzB[])
            B = CuSparseMatrixCSR{T, Cint}(ptr, colVal, nzVal, (m,n))
            cusparseCsrSetPointers(desc_sparse, B.rowPtr, B.colVal, B.nzVal)
        elseif fmt == :csc
            rowVal = CuVector{Cint}(undef, nnzB[])
            nzVal = CuVector{T}(undef, nnzB[])
            B = CuSparseMatrixCSC{T, Cint}(ptr, rowVal, nzVal, (m,n))
            cusparseCscSetPointers(desc_sparse, B.colPtr, B.rowVal, B.nzVal)
        end
        cusparseDenseToSparse_convert(handle(), desc_dense, desc_sparse, algo, buffer)
        # cusparseDenseToSparse_convert does not initialize colPtr/rowPtr for empty matrices;
        # fill with the empty-matrix sentinel for the active indexing mode.
        if fmt == :csc && iszero(n)
            fill!(B.colPtr, index == 'O' ? one(Cint) : zero(Cint))
        elseif fmt == :csr && iszero(m)
            fill!(B.rowPtr, index == 'O' ? one(Cint) : zero(Cint))
        end
        B
    end
end

# cuSPARSE has no data type for Bool, so widen the values to one it supports.
# TODO: cuSPARSE 12 supports CUDA_R_8I, which could carry Bool without widening.
for (fmt, ptr, ind) in ((:CuSparseMatrixCSC, :colPtr, :rowVal),
                        (:CuSparseMatrixCSR, :rowPtr, :colVal),
                        (:CuSparseMatrixCOO, :rowInd, :colInd))
    @eval function sparsetodense(A::$fmt{Bool}, index::SparseChar, algo::cusparseSparseToDenseAlg_t=CUSPARSE_SPARSETODENSE_ALG_DEFAULT)
        wide = $fmt(A.$ptr, A.$ind, Float32.(nonzeros(A)), size(A))
        return sparsetodense(wide, index, algo) .!= 0
    end
end

function densetosparse(A::CuMatrix{Bool}, fmt::Symbol, index::SparseChar, algo::cusparseDenseToSparseAlg_t=CUSPARSE_DENSETOSPARSE_ALG_DEFAULT)
    wide = densetosparse(Float32.(A), fmt, index, algo)
    nzVal = nonzeros(wide) .!= 0
    if fmt == :coo
        CuSparseMatrixCOO(wide.rowInd, wide.colInd, nzVal, size(wide))
    elseif fmt == :csr
        CuSparseMatrixCSR(wide.rowPtr, wide.colVal, nzVal, size(wide))
    else
        CuSparseMatrixCSC(wide.colPtr, wide.rowVal, nzVal, size(wide))
    end
end

"""
    gather!(X::CuSparseVector, Y::CuVector; index='O') -> X

Gather the elements of the dense vector `Y` at the indices of the nonzeros of the sparse
vector `X` into the nonzero values of `X`.

Wraps `cusparseGather`. Requires cuSPARSE 11.
"""
function gather!(X::CuSparseVector, Y::CuVector; index::SparseChar='O')
    version() < v"11" && throw(ErrorException("This operation is not supported by the current CUDA version."))
    descX = CuSparseVectorDescriptor(X, index)
    descY = CuDenseVectorDescriptor(Y)
    cusparseGather(handle(), descY, descX)
    return X
end

"""
    scatter!(Y::CuVector, X::CuSparseVector; index='O') -> Y

Scatter the nonzeros of the sparse vector `X` into the dense vector `Y`, leaving the other
elements of `Y` unchanged.

Wraps `cusparseScatter`. Requires cuSPARSE 11.
"""
function scatter!(Y::CuVector, X::CuSparseVector; index::SparseChar='O')
    version() < v"11" && throw(ErrorException("This operation is not supported by the current CUDA version."))
    descX = CuSparseVectorDescriptor(X, index)
    descY = CuDenseVectorDescriptor(Y)
    cusparseScatter(handle(), descX, descY)
    return Y
end

"""
    axpby!(alpha, X::CuSparseVector, beta, Y::CuVector; index='O') -> Y

Compute `Y = alpha * X + beta * Y` for a sparse vector `X` and a dense vector `Y`. To add two
sparse vectors into a new one, use [`axpby`](@ref).

This function is not `LinearAlgebra.axpby!`, which works on `CuArray`s through cuBLAS.

Wraps `cusparseAxpby`, which NVIDIA deprecated in CUDA 12.8. Requires cuSPARSE 11.
"""
function axpby!(alpha::Number, X::CuSparseVector{T}, beta::Number, Y::CuVector{T}; index::SparseChar='O') where {T}
    version() < v"11" && throw(ErrorException("This operation is not supported by the current CUDA version."))
    descX = CuSparseVectorDescriptor(X, index)
    descY = CuDenseVectorDescriptor(Y)
    cusparseAxpby(handle(), Ref{T}(alpha), descX, Ref{T}(beta), descY)
    return Y
end

"""
    rot!(X::CuSparseVector, Y::CuVector, c, s; index='O') -> X, Y

Apply the Givens rotation with cosine `c` and sine `s` to the sparse vector `X` and the
dense vector `Y` at the indices of the nonzeros of `X`: `X = c * X + s * Y` and
`Y = c * Y - s * X`.

Wraps `cusparseRot`, which NVIDIA has deprecated. Requires cuSPARSE 11.
"""
function rot!(X::CuSparseVector{T}, Y::CuVector{T}, c::Number, s::Number; index::SparseChar='O') where {T}
    version() < v"11" && throw(ErrorException("This operation is not supported by the current CUDA version."))
    descX = CuSparseVectorDescriptor(X, index)
    descY = CuDenseVectorDescriptor(Y)
    cusparseRot(handle(), Ref{T}(c), Ref{T}(s), descX, descY)
    return X, Y
end

"""
    vv!(transx, X::CuSparseVector, Y::DenseCuVector; index='O') -> Number

Compute the dot product of the sparse vector `X` and the dense vector `Y`. With
`transx = 'C'`, the elements of `X` are conjugated, as in `LinearAlgebra.dot(X, Y)`; with
`'N'` they are not. Despite the `!`, neither vector is modified.

Wraps `cusparseSpVV`, which NVIDIA deprecated in CUDA 12.8.
"""
function vv!(transx::SparseChar, X::CuSparseVector{T}, Y::DenseCuVector{T}; index::SparseChar='O') where {T}
    descX = CuSparseVectorDescriptor(X, index)
    descY = CuDenseVectorDescriptor(Y)
    result = Ref{T}()

    function bufferSize()
        out = Ref{Csize_t}()
        cusparseSpVV_bufferSize(handle(), transx, descX, descY, result, T, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        cusparseSpVV(handle(), transx, descX, descY, result, T, buffer)
    end
    return result[]
end

"""
    mv!(transa, alpha, A::CuSparseMatrix, X::DenseCuVector, beta, Y::DenseCuVector, [algo]; index='O') -> Y

Compute `Y = alpha * op(A) * X + beta * Y` for a sparse matrix `A` and dense vectors `X` and
`Y`, where `transa` selects `op` (`'N'`, `'T'` or `'C'`).

`A` can be a CSR, CSC, COO or BSR matrix. `algo` is a `cusparseSpMVAlg_t`, by default
`CUSPARSE_SPMV_ALG_DEFAULT`. `Float16` and `ComplexF16` are computed in single precision,
from cuSPARSE 11.4 and 11.7.2 respectively.

Wraps `cusparseSpMV`. Before cuSPARSE 12.6.3, BSR matrices use `cusparse<t>bsrmv` instead,
which only supports `transa = 'N'` and the `Float32`, `Float64`, `ComplexF32` and
`ComplexF64` element types. Before cuSPARSE 12, `transa = 'C'` is not supported for complex
CSC matrices.
"""
function mv!(transa::SparseChar, alpha::Number, A::CuSparseMatrix{TA}, X::DenseCuVector{T},
             beta::Number, Y::DenseCuVector{T}, algo::cusparseSpMVAlg_t=CUSPARSE_SPMV_ALG_DEFAULT; index::SparseChar='O') where {TA, T}

    # the generic SpMV supports BSR matrices from cuSPARSE 12.6.3
    if A isa CuSparseMatrixBSR && cuSPARSE.version() < v"12.6.3"
        return bsrmv!(transa, alpha, A, X, beta, Y, index)
    end

    if cuSPARSE.version() < v"12.0" && isa(A, CuSparseMatrixCSC) && transa == 'C' && TA <: Complex
        throw(ArgumentError("Matrix-vector multiplication with the adjoint of a complex CSC matrix" *
                            " is not supported by the current CUDA version. Use a CSR or COO matrix instead."))
    end

    descA, transa, (m,n) = if cuSPARSE.version() < v"12.0" && isa(A, CuSparseMatrixCSC)
        # Before cuSPARSE 12, model CSC input as its transposed CSR representation.
        CuSparseMatrixDescriptor(A, index, transposed=true), (transa == 'N' ? 'T' : 'N'), reverse(size(A))
    else
        # Support transa = 'C' for real matrices
        CuSparseMatrixDescriptor(A, index), (T <: Real && transa == 'C' ? 'T' : transa), size(A)
    end

    if transa == 'N'
        chkmvdims(X,n,Y,m)
    elseif transa == 'T' || transa == 'C'
        chkmvdims(X,m,Y,n)
    end

    descX = CuDenseVectorDescriptor(X)
    descY = CuDenseVectorDescriptor(Y)

    # operations with 16-bit numbers always imply mixed-precision computation
    # TODO: we should better model the supported combinations here,
    #       and error if using an unsupported one (like with gemmEx!)
    compute_type = if cuSPARSE.version() >= v"11.4" && T == Float16
        Float32
    elseif cuSPARSE.version() >= v"11.7.2" && T == ComplexF16
        ComplexF32
    else
        T
    end

    function bufferSize()
        out = Ref{Csize_t}()
        cusparseSpMV_bufferSize(handle(), transa, Ref{compute_type}(alpha), descA, descX, Ref{compute_type}(beta),
                                descY, compute_type, algo, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        cusparseSpMV(handle(), transa, Ref{compute_type}(alpha), descA, descX, Ref{compute_type}(beta),
                     descY, compute_type, algo, buffer)
    end
    return Y
end

"""
    mm!(transa, transb, alpha, A::CuSparseMatrix, B, beta, C, [algo]; index='O') -> C
    mm!(transa, transb, alpha, A::DenseCuMatrix, B::CuSparseMatrix, beta, C, [algo]; index='O') -> C

Compute `C = alpha * op(A) * op(B) + beta * C` for a sparse and a dense matrix, where
`transa` and `transb` select `op` (`'N'`, `'T'` or `'C'`) and `C` is a dense matrix.

In the first form, `A` can be a CSR, CSC, COO or BSR matrix (BSR from cuSPARSE 12.5.1),
and `B` and `C` can also be the `transpose` of a dense matrix, to use row-major storage. In
the second form, `B` can be a CSR, CSC or COO matrix. `algo` is a `cusparseSpMMAlg_t`, by
default `CUSPARSE_SPMM_ALG_DEFAULT`. `Float16` and `ComplexF16` are computed in single
precision.

Wraps `cusparseSpMM`. Before cuSPARSE 11, `B` and `C` must be column-major and, unless `A`
is a COO matrix, `transb` must be `'N'`. Before cuSPARSE 12, `transa = 'C'` is not supported
for complex CSC matrices.
"""
function mm!(transa::SparseChar, transb::SparseChar, alpha::Number, A::CuSparseMatrix{T},
             B::Union{DenseCuMatrix{T}, Transpose{T, <:DenseCuMatrix{T}}}, beta::Number, C::Union{DenseCuMatrix{T}, Transpose{T, <:DenseCuMatrix{T}}}, algo::cusparseSpMMAlg_t=CUSPARSE_SPMM_ALG_DEFAULT; index::SparseChar='O') where {T}

    (A isa CuSparseMatrixBSR) && (cuSPARSE.version() < v"12.5.1") && throw(ErrorException("This operation is not supported by the current CUDA version."))

    # Support transb = 'C' for real matrices
    transb = T <: Real && transb == 'C' ? 'T' : transb

    if cuSPARSE.version() < v"12.0" && isa(A, CuSparseMatrixCSC) && transa == 'C' && T <: Complex
        throw(ArgumentError("Matrix-matrix multiplication with the adjoint of a complex CSC matrix" *
                            " is not supported by the current CUDA version. Use a CSR or COO matrix instead."))
    end

    descA, transa, (m,k) = if cuSPARSE.version() < v"12.0" && isa(A, CuSparseMatrixCSC)
        # Before cuSPARSE 12, model CSC input as its transposed CSR representation.
        CuSparseMatrixDescriptor(A, index, transposed=true), (transa == 'N' ? 'T' : 'N'), reverse(size(A))
    else
        # Support transa = 'C' for real matrices
        CuSparseMatrixDescriptor(A, index), (T <: Real && transa == 'C' ? 'T' : transa), size(A)
    end
    n = size(C)[2]

    if transa == 'N' && transb == 'N'
        chkmmdims(B,C,k,n,m,n)
    elseif transa == 'N' && transb != 'N'
        chkmmdims(B,C,n,k,m,n)
    elseif transa != 'N' && transb == 'N'
        chkmmdims(B,C,m,n,k,n)
    elseif transa != 'N' && transb != 'N'
        chkmmdims(B,C,n,m,k,n)
    end

    # cuSPARSE 10 rejects row-major operands and can silently miscompute CSR
    # SpMM with transposed B. CSC is represented as transposed CSR here.
    if version() < v"11" && (B isa Transpose || C isa Transpose ||
                            (transb != 'N' && !(A isa CuSparseMatrixCOO)))
        error("These SpMM operand layouts require cuSPARSE 11 or later.")
    end

    descB = CuDenseMatrixDescriptor(B)
    descC = CuDenseMatrixDescriptor(C)

    # operations with 16-bit numbers always imply mixed-precision computation
    # TODO: we should better model the supported combinations here,
    #       and error if using an unsupported one (like with gemmEx!)
    compute_type = if T == Float16
        Float32
    elseif T == ComplexF16
        ComplexF32
    else
        T
    end

    # Set default buffer for small matrices (1000 chosen arbitrarly)
    # Otherwise tries to allocate 120TB of memory (see #2296)
    function bufferSize()
        out = Ref{Csize_t}(1000)
        cusparseSpMM_bufferSize(
            handle(), transa, transb, Ref{compute_type}(alpha), descA, descB, Ref{compute_type}(beta),
            descC, compute_type, algo, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        # `cusparseSpMM_preprocess` is skipped: we recreate descriptors and
        # buffers each call, so there is no buffer to reuse (see issue #1362).
        cusparseSpMM(
            handle(), transa, transb, Ref{compute_type}(alpha), descA, descB, Ref{compute_type}(beta),
            descC, compute_type, algo, buffer)
    end
    return C
end

function mm!(transa::SparseChar, transb::SparseChar, alpha::Number, A::DenseCuMatrix{T}, B::CuSparseMatrixCSC{T}, beta::Number, C::DenseCuMatrix{T}, algo::cusparseSpMMAlg_t=CUSPARSE_SPMM_ALG_DEFAULT; index::SparseChar='O') where T
    _B = CuSparseMatrixCSR{T}(B.colPtr, B.rowVal, B.nzVal, reverse(B.dims))
    mm!(transb, transa, alpha, _B, transpose(A), beta, transpose(C), algo; index)
    return C
end

function mm!(transa::SparseChar, transb::SparseChar, alpha::Number, A::DenseCuMatrix{T}, B::CuSparseMatrixCSR{T}, beta::Number, C::DenseCuMatrix{T}, algo::cusparseSpMMAlg_t=CUSPARSE_SPMM_ALG_DEFAULT; index::SparseChar='O') where T
    _B = CuSparseMatrixCSC{T}(B.rowPtr, B.colVal, B.nzVal, reverse(B.dims))
    mm!(transb, transa, alpha, _B, transpose(A), beta, transpose(C), algo; index)
    return C
end

function mm!(transa::SparseChar, transb::SparseChar, alpha::Number, A::DenseCuMatrix{T}, B::CuSparseMatrixCOO{T}, beta::Number, C::DenseCuMatrix{T}, algo::cusparseSpMMAlg_t=CUSPARSE_SPMM_ALG_DEFAULT; index::SparseChar='O') where T
    if T <: Real || transb == 'N' || transb == 'T'
        mm!((transb == 'N') ? 'T' : 'N', transa, alpha, B, transpose(A), beta, transpose(C), algo; index)
    else # transb == 'C'
        _B = CuSparseMatrixCOO{T}(B.rowInd, B.colInd, conj.(B.nzVal), B.dims)
        mm!('N', transa, alpha, _B, transpose(A), beta, transpose(C), algo; index)
    end
    return C
end

"""
    bmm!(transa, transb, alpha, A::CuSparseArrayCSR, B::DenseCuArray, beta, C::DenseCuArray, [algo]; index='O') -> C

Compute `C[:, :, i] = alpha * op(A[:, :, i]) * op(B[:, :, i]) + beta * C[:, :, i]` for a
batch of CSR matrices `A` and batches of dense matrices `B` and `C`. `transa` and `transb`
select `op` (`'N'`, `'T'` or `'C'`).

Dimensions beyond the third are folded into the batch dimension. A batch of size one in `A`
or `B` is broadcast over the batch of `C`. `C` must have more than one column when the batch
has more than one matrix. `algo` is a `cusparseSpMMAlg_t`, by default
`CUSPARSE_SPMM_ALG_DEFAULT`.

Wraps `cusparseSpMM` with strided batches. Requires cuSPARSE 11.7.2.
"""
function bmm!(transa::SparseChar, transb::SparseChar, alpha::Number, A::CuSparseArrayCSR{T,Ti,N},
              B::DenseCuArray{T,N}, beta::Number, C::DenseCuArray{T,N}, algo::cusparseSpMMAlg_t=CUSPARSE_SPMM_ALG_DEFAULT; index::SparseChar='O') where {T,Ti,N}
    Ar = reshape(A, :, :, :)
    Br = reshape(B, size(B,1), size(B,2), :)
    Cr = reshape(C, size(C,1), size(C,2), :)
    bmm!(transa, transb, alpha, Ar, Br, beta, Cr, algo; index)
    return C
end

# batched sparse * dense -> dense matmul
function bmm!(transa::SparseChar, transb::SparseChar, alpha::Number, A::CuSparseArrayCSR{T,Ti,3},
              B::DenseCuArray{T,3}, beta::Number, C::DenseCuArray{T,3}, algo::cusparseSpMMAlg_t=CUSPARSE_SPMM_ALG_DEFAULT; index::SparseChar='O') where {T,Ti}

    if cuSPARSE.version() < v"11.7.2"
        throw(ErrorException("Batched sparse-matrix times batched dense-matrix (bmm!) requires a CUSPARSE version ≥ 11.7.2 (yours: $(cuSPARSE.version()))."))
    end

    # Support transa = 'C' and `transb = 'C' for real matrices
    transa = T <: Real && transa == 'C' ? 'T' : transa
    transb = T <: Real && transb == 'C' ? 'T' : transb

    m, k = size(A)[1:2]
    n, bc = size(C)[2:3]
    b = max(size(A, 3), size(B, 3))

    if b != bc
        throw(ArgumentError("C must have same batch-dimension as max(size(A,3)=$(size(A,3)), size(B,3)=$(size(B,3))), got $(size(C,3))."))
    end

    if n == 1 && b > 1
        throw(ArgumentError("bmm! does not work for n==1 and b>1 due to CUDA error."))
    end

    if transa == 'N' && transb == 'N'
        chkbmmdims(B,C,k,n,m,n)
    elseif transa == 'N' && transb != 'N'
        chkbmmdims(B,C,n,k,m,n)
    elseif transa != 'N' && transb == 'N'
        chkbmmdims(B,C,m,n,k,n)
    elseif transa != 'N' && transb != 'N'
        chkbmmdims(B,C,n,m,k,n)
    end

    descA = CuSparseMatrixDescriptor(A, index)
    descB = CuDenseMatrixDescriptor(B)
    descC = CuDenseMatrixDescriptor(C)

    cusparseCsrSetStridedBatch(descA, b, ptrstride(A), valstride(A))

    strideB = stride(B, 3)
    cusparseDnMatSetStridedBatch(descB, b, strideB)

    strideC = stride(C, 3)
    cusparseDnMatSetStridedBatch(descC, b, strideC)

    # operations with 16-bit numbers always imply mixed-precision computation
    # TODO: we should better model the supported combinations here,
    #       and error if using an unsupported one (like with gemmEx!)
    compute_type = if T == Float16
        Float32
    elseif T == ComplexF16
        ComplexF32
    else
        T
    end

    # Set default buffer for small matrices (1000 chosen arbitrarly)
    # Otherwise tries to allocate 120TB of memory (see #2296)
    function bufferSize()
        out = Ref{Csize_t}(1000)
        cusparseSpMM_bufferSize(
            handle(), transa, transb, Ref{compute_type}(alpha), descA, descB, Ref{compute_type}(beta),
            descC, compute_type, algo, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        # `cusparseSpMM_preprocess` is skipped: we recreate descriptors and
        # buffers each call, so there is no buffer to reuse (see issue #1362).
        cusparseSpMM(
            handle(), transa, transb, Ref{compute_type}(alpha), descA, descB, Ref{compute_type}(beta),
            descC, compute_type, algo, buffer)
    end
    return C
end

# AB and C must have the same sparsity pattern if β ≠ 0.
"""
    gemm!(transa, transb, alpha, A, B, beta, C, [algo]; index='O') -> C

Compute `C = alpha * A * B + beta * C` for sparse matrices `A`, `B` and `C`, all in CSR or
all in CSC format. Only `transa = transb = 'N'` is supported.

With `beta ≠ 0`, `A * B` must have the same sparsity pattern as `C`; an error is thrown if
it has a different number of nonzeros, but a different pattern with the same number of
nonzeros is not detected. With `beta = 0`, the storage of `C` is replaced when the number
of nonzeros differs. `algo` is a `cusparseSpGEMMAlg_t`, by default
`CUSPARSE_SPGEMM_DEFAULT`.

Wraps `cusparseSpGEMM`. Requires cuSPARSE 11.
"""
function gemm!(transa::SparseChar, transb::SparseChar, alpha::Number, A::CuSparseMatrixCSR{T}, B::CuSparseMatrixCSR{T},
               beta::Number, C::CuSparseMatrixCSR{T}, algo::cusparseSpGEMMAlg_t=CUSPARSE_SPGEMM_DEFAULT; index::SparseChar='O') where {T}
    version() < v"11" && throw(ErrorException("This operation is not supported by the current CUDA version."))

    m,k = size(A)
    n = size(C)[2]

    if transa == 'N' && transb == 'N'
        chkmmdims(B,C,k,n,m,n)
    else
        throw(ArgumentError("Sparse matrix-matrix multiplication only supports transa ($transa) = 'N' and transb ($transb) = 'N'"))
    end

    alpha_ref = Ref{T}(alpha)
    beta_ref  = Ref{T}(beta)

    descA = CuSparseMatrixDescriptor(A, index)
    descB = CuSparseMatrixDescriptor(B, index)
    descC = CuSparseMatrixDescriptor(C, index)

    spgemm_desc = CuSpGEMMDescriptor()

    buffer1 = CuVector{UInt8}(undef, 0)
    buffer2 = CuVector{UInt8}(undef, 0)
    GC.@preserve buffer1 buffer2 begin
        # compute an upper bound of the memory required for the intermediate products
        function buffer1Size()
            out = Ref{Csize_t}(0)
            cusparseSpGEMM_workEstimation(
                handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                descC, T, algo, spgemm_desc, out, CU_NULL)
            return out[]
        end
        with_workspace(buffer1, buffer1Size) do buffer
            out = Ref{Csize_t}(sizeof(buffer))
            cusparseSpGEMM_workEstimation(
                handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                descC, T, algo, spgemm_desc, out, buffer)
        end

        # compute the structure of the output matrix and its values in a temporary buffer
        if algo == CUSPARSE_SPGEMM_DEFAULT || algo == CUSPARSE_SPGEMM_ALG1
            function buffer2Size()
                out = Ref{Csize_t}(0)
                cusparseSpGEMM_compute(
                    handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                    descC, T, algo, spgemm_desc, out, CU_NULL)
                return out[]
            end
            with_workspace(buffer2, buffer2Size) do buffer
                out = Ref{Csize_t}(sizeof(buffer))
                cusparseSpGEMM_compute(
                    handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                    descC, T, algo, spgemm_desc, out, buffer)
            end
        elseif algo == CUSPARSE_SPGEMM_ALG2 || algo == CUSPARSE_SPGEMM_ALG3
            chunk_fraction = Cfloat(0.2) # as per NVIDIA example (make it configurable?)
            function buffer3Size()
                out = Ref{Csize_t}(0)
                cusparseSpGEMM_estimateMemory(
                    handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                    descC, T, algo, spgemm_desc, chunk_fraction, out, CU_NULL, 0)
                return out[]
            end
            with_workspace(buffer3Size) do buffer3
                function estimatedBuffer2Size()
                    out = Ref{Csize_t}(0)
                    cusparseSpGEMM_estimateMemory(
                        handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                        descC, T, algo, spgemm_desc, chunk_fraction, sizeof(buffer3),
                        buffer3, out)
                    return out[]
                end
                with_workspace(buffer2, estimatedBuffer2Size) do buffer
                    unsafe_free!(buffer3)

                    out = Ref{Csize_t}(sizeof(buffer))
                    cusparseSpGEMM_compute(
                        handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                        descC, T, algo, spgemm_desc, out, buffer)
                end
            end
        else
            throw(ArgumentError("Unsupported SpGEMM algorithm: $algo"))
        end
        CUDACore.unsafe_free!(buffer1)

        # retrieve the size of the output matrix and the number of non-zero elements
        nnzC = Ref{Int64}()
        cusparseSpMatGetSize(descC, Ref{Int64}(), Ref{Int64}(), nnzC)
        # assume that AB and C have the same sparsity pattern if they have the same number
        # of non-zero elements.
        #
        # XXX: even if AB and C have the same number of non-zero elements they could have
        #      different sparsity patterns and the result will be wrong with β ≠ 0...
        if nnz(C) ≠ nnzC[]
            beta ≠ zero(T) && throw(ErrorException("AB and C must have the same sparsity pattern."))
            # AB and C don't have the same sparsity pattern but we are still able to
            # reallocate the memory to store the result of αAB in C because β = 0.
            unsafe_free!(C.rowPtr)
            unsafe_free!(C.colVal)
            unsafe_free!(C.nzVal)
            C.rowPtr = CuVector{Cint}(undef, m+1)
            C.colVal = CuVector{Cint}(undef, nnzC[])
            C.nzVal  = CuVector{T}(undef, nnzC[])
            C.nnz    = nnzC[]
            ## update the descriptor
            cusparseCsrSetPointers(descC, C.rowPtr, C.colVal, C.nzVal)
        end

        # copy the offsets, column indices, and values to the output matrix
        cusparseSpGEMM_copy(handle(), transa, transb, alpha_ref, descA, descB,
                            beta_ref, descC, T, algo, spgemm_desc)
        CUDACore.unsafe_free!(buffer2)
    end

    return C
end

function gemm!(transa::SparseChar, transb::SparseChar, alpha::Number, A::CuSparseMatrixCSC{T}, B::CuSparseMatrixCSC{T},
               beta::Number, C::CuSparseMatrixCSC{T}, algo::cusparseSpGEMMAlg_t=CUSPARSE_SPGEMM_DEFAULT; index::SparseChar='O') where {T}
    # C = AB <---> Cᵀ = BᵀAᵀ
    Aᵀ = CuSparseMatrixCSR(A.colPtr, A.rowVal, A.nzVal, reverse(size(A)))
    Bᵀ = CuSparseMatrixCSR(B.colPtr, B.rowVal, B.nzVal, reverse(size(B)))
    Cᵀ = CuSparseMatrixCSR(C.colPtr, C.rowVal, C.nzVal, reverse(size(C)))
    gemm!(transb, transa, alpha, Bᵀ, Aᵀ, beta, Cᵀ, algo; index)
    # if the number of non-zeros changed, Cᵀ's arrays were reallocated (freeing C's)
    C.colPtr = Cᵀ.rowPtr
    C.rowVal = Cᵀ.colVal
    C.nzVal = Cᵀ.nzVal
    C.nnz = Cᵀ.nnz
    return C
end

"""
    gemm(transa, transb, alpha, A, B, [algo]; index='O') -> C
    gemm(transa, transb, alpha, A, B, beta, C, [algo]; index='O', same_pattern=false) -> D

Compute `alpha * A * B`, or `alpha * A * B + beta * C`, into a new sparse matrix, for sparse
matrices `A`, `B` and `C`, all in CSR or all in CSC format. Only `transa = transb = 'N'` is
supported.

With `same_pattern = true`, `A * B` must have the same sparsity pattern as `C`, and the
result is computed in a copy of `C` with [`gemm!`](@ref). Otherwise `alpha * A * B` and
`beta * C` are added with [`geam`](@ref). `algo` is a `cusparseSpGEMMAlg_t`, by default
`CUSPARSE_SPGEMM_DEFAULT`.

Wraps `cusparseSpGEMM`. Requires cuSPARSE 11.
"""
function gemm(transa::SparseChar, transb::SparseChar, alpha::Number, A::CuSparseMatrixCSR{T},
              B::CuSparseMatrixCSR{T}, algo::cusparseSpGEMMAlg_t=CUSPARSE_SPGEMM_DEFAULT; index::SparseChar='O') where {T}
    version() < v"11" && throw(ErrorException("This operation is not supported by the current CUDA version."))

    m, k = size(A)
    l, n = size(B)

    (k != l) && throw(DimensionMismatch("A must have the same number of columns that B has as rows, but A has $k columns and B has $l rows."))
    !(transa == 'N' && transb == 'N') && throw(ArgumentError("Sparse matrix-matrix multiplication only supports transa ($transa) = 'N' and transb ($transb) = 'N'"))

    alpha_ref = Ref{T}(convert(T, alpha))
    beta_ref  = Ref{T}(zero(T))

    descA = CuSparseMatrixDescriptor(A, index)
    descB = CuSparseMatrixDescriptor(B, index)

    rowPtr = CuVector{Cint}(undef, m + 1)
    descC = CuSparseMatrixDescriptor(CuSparseMatrixCSR, rowPtr, T, Cint, m, n, index)

    spgemm_desc = CuSpGEMMDescriptor()

    buffer1 = CuVector{UInt8}(undef, 0)
    buffer2 = CuVector{UInt8}(undef, 0)
    GC.@preserve buffer1 buffer2 rowPtr begin
        # compute an upper bound of the memory required for the intermediate products.
        function buffer1Size()
            out = Ref{Csize_t}(0)
            cusparseSpGEMM_workEstimation(
                handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                descC, T, algo, spgemm_desc, out, CU_NULL)
            return out[]
        end
        with_workspace(buffer1, buffer1Size) do buffer
            out = Ref{Csize_t}(sizeof(buffer))
            cusparseSpGEMM_workEstimation(
                handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                descC, T, algo, spgemm_desc, out, buffer)
        end

        # compute the structure of the output matrix and its values in a temporary buffer
        if algo == CUSPARSE_SPGEMM_DEFAULT || algo == CUSPARSE_SPGEMM_ALG1
            function buffer2Size()
                out = Ref{Csize_t}(0)
                cusparseSpGEMM_compute(
                    handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                    descC, T, algo, spgemm_desc, out, CU_NULL)
                return out[]
            end
            with_workspace(buffer2, buffer2Size) do buffer
                out = Ref{Csize_t}(sizeof(buffer))
                cusparseSpGEMM_compute(
                    handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                    descC, T, algo, spgemm_desc, out, buffer)
            end
        elseif algo == CUSPARSE_SPGEMM_ALG2 || algo == CUSPARSE_SPGEMM_ALG3
            chunk_fraction = Cfloat(0.2) # as per NVIDIA example (make it configurable?)
            function buffer3Size()
                out = Ref{Csize_t}(0)
                cusparseSpGEMM_estimateMemory(
                    handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                    descC, T, algo, spgemm_desc, chunk_fraction, out, CU_NULL, 0)
                return out[]
            end
            with_workspace(buffer3Size) do buffer3
                function estimatedBuffer2Size()
                    out = Ref{Csize_t}(0)
                    cusparseSpGEMM_estimateMemory(
                        handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                        descC, T, algo, spgemm_desc, chunk_fraction, sizeof(buffer3),
                        buffer3, out)
                    return out[]
                end
                with_workspace(buffer2, estimatedBuffer2Size) do buffer
                    unsafe_free!(buffer3)

                    out = Ref{Csize_t}(sizeof(buffer))
                    cusparseSpGEMM_compute(
                        handle(), transa, transb, alpha_ref, descA, descB, beta_ref,
                        descC, T, algo, spgemm_desc, out, buffer)
                end
            end
        else
            throw(ArgumentError("Unsupported SpGEMM algorithm: $algo"))
        end
        CUDACore.unsafe_free!(buffer1)

        # retrieve the size of the output matrix and the number of non-zero elements
        nnzC = Ref{Int64}()
        cusparseSpMatGetSize(descC, Ref{Int64}(), Ref{Int64}(), nnzC)
        ## allocate the memory to store the result of αAB
        colVal = CuVector{Cint}(undef, nnzC[])
        nzVal = CuVector{T}(undef, nnzC[])
        C = CuSparseMatrixCSR{T, Cint}(rowPtr, colVal, nzVal, (m,n))
        ## update the descriptor
        cusparseCsrSetPointers(descC, C.rowPtr, C.colVal, C.nzVal)

        # copy the offsets, column indices, and values to the output matrix
        cusparseSpGEMM_copy(handle(), transa, transb, Ref{T}(alpha), descA, descB, Ref{T}(0),
                            descC, T, algo, spgemm_desc)
        CUDACore.unsafe_free!(buffer2)
    end

    # older versions (e.g., 12.0 and 12.5.1) return zero-based offsets if the product is empty
    iszero(nnzC[]) && fill!(rowPtr, index == 'Z' ? 0 : 1)

    return C
end

function gemm(transa::SparseChar, transb::SparseChar, alpha::Number, A::CuSparseMatrixCSC{T},
              B::CuSparseMatrixCSC{T}, algo::cusparseSpGEMMAlg_t=CUSPARSE_SPGEMM_DEFAULT; index::SparseChar='O') where {T}
    # C = AB <---> Cᵀ = BᵀAᵀ
    Aᵀ = CuSparseMatrixCSR(A.colPtr, A.rowVal, A.nzVal, reverse(size(A)))
    Bᵀ = CuSparseMatrixCSR(B.colPtr, B.rowVal, B.nzVal, reverse(size(B)))
    Cᵀ = gemm(transb, transa, alpha, Bᵀ, Aᵀ, algo; index)
    C = CuSparseMatrixCSC(Cᵀ.rowPtr, Cᵀ.colVal, Cᵀ.nzVal, reverse(size(Cᵀ)))
    return C
end

"""
    gemv(transa, alpha, A, x::CuSparseVector, [algo]; index='O') -> CuSparseVector

Compute `alpha * A * x` for a sparse CSR or CSC matrix `A` and a sparse vector `x`, returning
a new sparse vector. Only `transa = 'N'` is supported.

Like [`gemm`](@ref), this is a sparse-sparse product, computed by treating `x` as a sparse
matrix with one column. It only pays off when the result is very sparse too: `A * x` and
`mul!` convert `x` to a dense vector and use [`mv!`](@ref) instead. `algo` is a
`cusparseSpGEMMAlg_t`, by default `CUSPARSE_SPGEMM_DEFAULT`.

Wraps `cusparseSpGEMM`. Requires cuSPARSE 11.
"""
function gemv end

function gemv(transa::SparseChar, alpha::Number, A::CuSparseMatrixCSC{T},
              x::CuSparseVector{T}, algo::cusparseSpGEMMAlg_t=CUSPARSE_SPGEMM_DEFAULT; index::SparseChar='O') where {T}
    m, n = size(A)
    p = length(x)
    p == n || throw(DimensionMismatch("dimensions must match: x has length $p, A has length $m × $n"))
    # we model x as a CuSparseMatrixCSC with one column.
    B = CuSparseMatrixCSC(x)
    C = gemm(transa, 'N', alpha, A, B, algo; index)
    y = CuSparseVector(C)
    return y
end

function gemv(transa::SparseChar, alpha::Number, A::CuSparseMatrixCSR{T},
              x::CuSparseVector{T}, algo::cusparseSpGEMMAlg_t=CUSPARSE_SPGEMM_DEFAULT; index::SparseChar='O') where {T}
    m, n = size(A)
    p = length(x)
    p == n || throw(DimensionMismatch("dimensions must match: x has length $p, A has length $m × $n"))
    # we model x as a CuSparseMatrixCSR with one column.
    B = CuSparseMatrixCSR(x)
    C = gemm(transa, 'N', alpha, A, B, algo; index)
    y = CuSparseVector(C)
    return y
end

for SparseMatrixType in (:CuSparseMatrixCSC, :CuSparseMatrixCSR)
    @eval begin
        function gemm(transa::SparseChar, transb::SparseChar, alpha::Number, A::$SparseMatrixType{T}, B::$SparseMatrixType{T},
                      beta::Number, C::$SparseMatrixType{T}, algo::cusparseSpGEMMAlg_t=CUSPARSE_SPGEMM_DEFAULT; index::SparseChar='O', same_pattern::Bool=false) where {T}
            if same_pattern
                D = copy(C)
                gemm!(transa, transb, alpha, A, B, beta, D, algo; index)
            else
                AB = gemm(transa, transb, one(T), A, B, algo; index)
                D = geam(alpha, AB, beta, C; index)
            end
            return D
        end
    end
end

"""
    sv!(transa, uplo, diag, alpha, A, X::DenseCuVector, Y::DenseCuVector, [algo]; index='O') -> Y

Solve `op(A) * Y = alpha * X` for `Y`, where `A` is a sparse triangular matrix in CSR, CSC
or COO format and `transa` selects `op` (`'N'`, `'T'` or `'C'`).

`uplo` selects the triangle of `A` to use (`'U'` or `'L'`), and `diag` is `'U'` for a unit
diagonal, which is not read, or `'N'`. `algo` is a `cusparseSpSVAlg_t`, by default
`CUSPARSE_SPSV_ALG_DEFAULT`.

Wraps `cusparseSpSV`. Requires cuSPARSE 11.5. Before cuSPARSE 12.8.1, `transa = 'C'` is not
supported for complex CSC matrices.
"""
function sv!(transa::SparseChar, uplo::SparseChar, diag::SparseChar,
             alpha::Number, A::Union{CuSparseMatrixCSC{T},CuSparseMatrixCSR{T},CuSparseMatrixCOO{T}}, X::DenseCuVector{T},
             Y::DenseCuVector{T}, algo::cusparseSpSVAlg_t=CUSPARSE_SPSV_ALG_DEFAULT; index::SparseChar='O') where {T}
    version() < v"11.5" && throw(ErrorException("This operation is not supported by the current CUDA version."))

    # native CSC support was added in cuSPARSE 12.8.1 (CUDA 13.3); older versions
    # model a CSC matrix as its transposed CSR, which cannot represent transa = 'C'.
    csc_workaround = isa(A, CuSparseMatrixCSC) && version() < v"12.8.1"
    if csc_workaround && transa == 'C' && T <: Complex
        throw(ArgumentError("Backward and forward sweeps with the adjoint of a complex CSC matrix is not supported. Use a CSR or COO matrix instead."))
    end

    mA,nA = size(A)
    mX = length(X)
    mY = length(Y)

    (mA != nA) && throw(DimensionMismatch("A must be square, but has dimensions ($mA,$nA)!"))
    (mX != mA) && throw(DimensionMismatch("X must have length $mA, but has length $mX"))
    (mY != mA) && throw(DimensionMismatch("Y must have length $mA, but has length $mY"))

    descA, transa, uplo = if csc_workaround
        CuSparseMatrixDescriptor(A, index, transposed=true), (transa == 'N' ? 'T' : 'N'), (uplo == 'U' ? 'L' : 'U')
    else
        # Support transa = 'C' for real matrices
        CuSparseMatrixDescriptor(A, index), (T <: Real && transa == 'C' ? 'T' : transa), uplo
    end

    cusparse_uplo = Ref{cusparseFillMode_t}(uplo)
    cusparse_diag = Ref{cusparseDiagType_t}(diag)

    cusparseSpMatSetAttribute(descA, 'F', cusparse_uplo, Csize_t(sizeof(cusparse_uplo)))
    cusparseSpMatSetAttribute(descA, 'D', cusparse_diag, Csize_t(sizeof(cusparse_diag)))

    descX = CuDenseVectorDescriptor(X)
    descY = CuDenseVectorDescriptor(Y)

    spsv_desc = CuSparseSpSVDescriptor()
    function bufferSize()
        out = Ref{Csize_t}()
        cusparseSpSV_bufferSize(handle(), transa, Ref{T}(alpha), descA, descX, descY, T, algo, spsv_desc, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        cusparseSpSV_analysis(handle(), transa, Ref{T}(alpha), descA, descX, descY, T, algo, spsv_desc, buffer)
        cusparseSpSV_solve(handle(), transa, Ref{T}(alpha), descA, descX, descY, T, algo, spsv_desc)
    end
    return Y
end

"""
    sm!(transa, transb, uplo, diag, alpha, A, B::DenseCuMatrix, C::DenseCuMatrix, [algo]; index='O') -> C

Solve `op(A) * C = alpha * op(B)` for `C`, where `A` is a sparse triangular matrix in CSR,
CSC or COO format, and `transa` and `transb` select `op` (`'N'`, `'T'` or `'C'`).

`uplo` selects the triangle of `A` to use (`'U'` or `'L'`), and `diag` is `'U'` for a unit
diagonal, which is not read, or `'N'`. `algo` is a `cusparseSpSMAlg_t`, by default
`CUSPARSE_SPSM_ALG_DEFAULT`.

`B` and `C` can be the same matrix. With `transb ≠ 'N'`, the solution is then written
transposed into it, in the shape of `B`.

Wraps `cusparseSpSM`. Requires cuSPARSE 11.6. Before cuSPARSE 12.8.1, `transa = 'C'` is not
supported for complex CSC matrices.
"""
function sm!(transa::SparseChar, transb::SparseChar, uplo::SparseChar, diag::SparseChar,
             alpha::Number, A::Union{CuSparseMatrixCSC{T},CuSparseMatrixCSR{T},CuSparseMatrixCOO{T}}, B::DenseCuMatrix{T},
             C::DenseCuMatrix{T}, algo::cusparseSpSMAlg_t=CUSPARSE_SPSM_ALG_DEFAULT; index::SparseChar='O') where {T}
    version() < v"11.6" && throw(ErrorException("This operation is not supported by the current CUDA version."))

    # Support transb = 'C' for real matrices
    transb = T <: Real && transb == 'C' ? 'T' : transb

    # Check if we solve a triangular system in-place with transb != 'N'.
    # In that case we need to update the descriptor of C such that it represents Bᵀ.
    is_C_transposed = (B === C) && (transb != 'N')

    # native CSC support was added in cuSPARSE 12.8.1 (CUDA 13.3); older versions
    # model a CSC matrix as its transposed CSR, which cannot represent transa = 'C'.
    csc_workaround = isa(A, CuSparseMatrixCSC) && version() < v"12.8.1"
    if csc_workaround && transa == 'C' && T <: Complex
        throw(ArgumentError("Backward and forward sweeps with the adjoint of a complex CSC matrix is not supported. Use a CSR or COO matrix instead."))
    end

    mA,nA = size(A)
    mB,nB = size(B)
    mC,nC = !is_C_transposed ? size(C) : reverse(size(C))

    (mA != nA) && throw(DimensionMismatch("A must be square, but has dimensions ($mA,$nA)!"))
    (mC != mA) && throw(DimensionMismatch("C must have $mA rows, but has $mC rows"))
    (mB != mA) && (transb == 'N') && throw(DimensionMismatch("B must have $mA rows, but has $mB rows"))
    (nB != mA) && (transb != 'N') && throw(DimensionMismatch("B must have $mA columns, but has $nB columns"))
    (nB != nC) && (transb == 'N') && throw(DimensionMismatch("B and C must have the same number of columns, but B has $nB columns and C has $nC columns"))
    (mB != nC) && (transb != 'N') && throw(DimensionMismatch("B must have the same the number of rows that C has as columns, but B has $mB rows and C has $nC columns"))

    descA, transa, uplo = if csc_workaround
        CuSparseMatrixDescriptor(A, index, transposed=true), (transa == 'N' ? 'T' : 'N'), (uplo == 'U' ? 'L' : 'U')
    else
        # Support transa = 'C' for real matrices
        CuSparseMatrixDescriptor(A, index), (T <: Real && transa == 'C' ? 'T' : transa), uplo
    end

    cusparse_uplo = Ref{cusparseFillMode_t}(uplo)
    cusparse_diag = Ref{cusparseDiagType_t}(diag)

    cusparseSpMatSetAttribute(descA, 'F', cusparse_uplo, Csize_t(sizeof(cusparse_uplo)))
    cusparseSpMatSetAttribute(descA, 'D', cusparse_diag, Csize_t(sizeof(cusparse_diag)))

    descB = CuDenseMatrixDescriptor(B)
    descC = CuDenseMatrixDescriptor(C, transposed=is_C_transposed)

    spsm_desc = CuSparseSpSMDescriptor()
    function bufferSize()
        out = Ref{Csize_t}()
        cusparseSpSM_bufferSize(handle(), transa, transb, Ref{T}(alpha), descA, descB, descC, T, algo, spsm_desc, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        # cuSPARSE 12.0 and 12.1 (CUDA 12.0-12.2) read the workspace uninitialized when B
        # is transposed, returning NaNs if it holds stale data from the memory pool
        if transb != 'N' && version() < v"12.2"
            fill!(buffer, 0x00)
        end
        cusparseSpSM_analysis(handle(), transa, transb, Ref{T}(alpha), descA, descB, descC, T, algo, spsm_desc, buffer)
        cusparseSpSM_solve(handle(), transa, transb, Ref{T}(alpha), descA, descB, descC, T, algo, spsm_desc)
    end
    return C
end

"""
    sddmm!(transa, transb, alpha, A::DenseCuMatrix, B::DenseCuMatrix, beta, C, [algo]; index='O') -> C

Compute `C = alpha * op(A) * op(B) + beta * C` at the nonzeros of the sparse matrix `C`
only, for dense matrices `A` and `B`. `transa` and `transb` select `op` (`'N'`, `'T'` or
`'C'`).

`C` can be a CSR matrix, or a BSR matrix from cuSPARSE 12.1. `algo` is a
`cusparseSDDMMAlg_t`, by default `CUSPARSE_SDDMM_ALG_DEFAULT`.

Wraps `cusparseSDDMM`. Requires cuSPARSE 11.4.1.
"""
function sddmm!(transa::SparseChar, transb::SparseChar, alpha::Number, A::DenseCuMatrix{T}, B::DenseCuMatrix{T},
                beta::Number, C::Union{CuSparseMatrixCSR{T},CuSparseMatrixBSR{T}}, algo::cusparseSDDMMAlg_t=CUSPARSE_SDDMM_ALG_DEFAULT; index::SparseChar='O') where {T}

    cuSPARSE.version() < v"11.4.1" && throw(ErrorException("This operation is not supported by the current CUDA version."))
    (C isa CuSparseMatrixBSR) && (cuSPARSE.version() < v"12.1.0") && throw(ErrorException("This operation is not supported by the current CUDA version."))

    # Support transa = 'C' and `transb = 'C' for real matrices
    transa = T <: Real && transa == 'C' ? 'T' : transa
    transb = T <: Real && transb == 'C' ? 'T' : transb

    m,k = size(A)
    n = size(C)[2]

    if transa == 'N' && transb == 'N'
        chkmmdims(B,C,k,n,m,n)
    elseif transa == 'N' && transb != 'N'
        chkmmdims(B,C,n,k,m,n)
    elseif transa != 'N' && transb == 'N'
        chkmmdims(B,C,m,n,k,n)
    elseif transa != 'N' && transb != 'N'
        chkmmdims(B,C,n,m,k,n)
    end

    descA = CuDenseMatrixDescriptor(A)
    descB = CuDenseMatrixDescriptor(B)
    descC = CuSparseMatrixDescriptor(C, index)

    function bufferSize()
        out = Ref{Csize_t}()
        cusparseSDDMM_bufferSize(handle(), transa, transb, Ref{T}(alpha), descA, descB, Ref{T}(beta), descC, T, algo, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        # We should find a way to reuse the buffer (issue #1362)
        cusparseSDDMM_preprocess(handle(), transa, transb, Ref{T}(alpha), descA, descB, Ref{T}(beta), descC, T, algo, buffer)
        cusparseSDDMM(handle(), transa, transb, Ref{T}(alpha), descA, descB, Ref{T}(beta), descC, T, algo, buffer)
    end
    return C
end

## legacy dense <-> sparse conversions, for cuSPARSE before 11.3

for (nname, d2rname, d2cname, r2dname, c2dname, elty) in
        ((:cusparseSnnz, :cusparseSdense2csr, :cusparseSdense2csc, :cusparseScsr2dense, :cusparseScsc2dense, :Float32),
         (:cusparseDnnz, :cusparseDdense2csr, :cusparseDdense2csc, :cusparseDcsr2dense, :cusparseDcsc2dense, :Float64),
         (:cusparseCnnz, :cusparseCdense2csr, :cusparseCdense2csc, :cusparseCcsr2dense, :cusparseCcsc2dense, :ComplexF32),
         (:cusparseZnnz, :cusparseZdense2csr, :cusparseZdense2csc, :cusparseZcsr2dense, :cusparseZcsc2dense, :ComplexF64))
    @eval begin
        function sparsetodense_old(csr::CuSparseMatrixCSR{$elty,Cint}, index::SparseChar)
            m,n = size(csr)
            A = CuMatrix{$elty}(undef, m, n)
            descr = CuMatrixDescriptor('G', 'L', 'N', index)
            $r2dname(handle(), m, n, descr, nonzeros(csr), csr.rowPtr, csr.colVal,
                     A, max(1, stride(A, 2)))
            return A
        end
        function sparsetodense_old(csc::CuSparseMatrixCSC{$elty,Cint}, index::SparseChar)
            m,n = size(csc)
            A = CuMatrix{$elty}(undef, m, n)
            descr = CuMatrixDescriptor('G', 'L', 'N', index)
            $c2dname(handle(), m, n, descr, nonzeros(csc), rowvals(csc), csc.colPtr,
                     A, max(1, stride(A, 2)))
            return A
        end
        function densetosparse_old(A::CuMatrix{$elty}, fmt::Symbol, index::SparseChar)
            m,n = size(A)
            if iszero(m) || iszero(n)
                # the legacy nnz routine leaves its output untouched for empty
                # matrices, so don't ask it; the result is an empty matrix.
                ptr = CuVector{Cint}(undef, (fmt == :csr ? m : n) + 1)
                fill!(ptr, index == 'O' ? one(Cint) : zero(Cint))
                ind = CuVector{Cint}(undef, 0)
                nzVal = CuVector{$elty}(undef, 0)
                return fmt == :csr ? CuSparseMatrixCSR{$elty, Cint}(ptr, ind, nzVal, (m, n)) :
                                     CuSparseMatrixCSC{$elty, Cint}(ptr, ind, nzVal, (m, n))
            end
            lda = max(1, stride(A, 2))
            descr = CuMatrixDescriptor('G', 'L', 'N', index)
            nnzTotal = Ref{Cint}()
            if fmt == :csr
                nnzPerRow = CuVector{Cint}(undef, m)
                $nname(handle(), 'R', m, n, descr, A, lda, nnzPerRow, nnzTotal)
                rowPtr = CuVector{Cint}(undef, m+1)
                colVal = CuVector{Cint}(undef, nnzTotal[])
                nzVal = CuVector{$elty}(undef, nnzTotal[])
                $d2rname(handle(), m, n, descr, A, lda, nnzPerRow, nzVal, rowPtr, colVal)
                return CuSparseMatrixCSR{$elty, Cint}(rowPtr, colVal, nzVal, (m, n))
            else
                nnzPerCol = CuVector{Cint}(undef, n)
                $nname(handle(), 'C', m, n, descr, A, lda, nnzPerCol, nnzTotal)
                colPtr = CuVector{Cint}(undef, n+1)
                rowVal = CuVector{Cint}(undef, nnzTotal[])
                nzVal = CuVector{$elty}(undef, nnzTotal[])
                $d2cname(handle(), m, n, descr, A, lda, nnzPerCol, nzVal, rowVal, colPtr)
                return CuSparseMatrixCSC{$elty, Cint}(colPtr, rowVal, nzVal, (m, n))
            end
        end
    end
end
