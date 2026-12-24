export geam, axpby

"""
    geam(alpha, A, beta, B; index='O') -> C

Compute `C = alpha * A + beta * B` into a new sparse matrix, for sparse matrices `A` and `B`
that are both in CSR or both in CSC format.

Wraps `cusparseSpGEAM` from cuSPARSE 12.8.1, and `cusparse<t>csrgeam2` before, for the
`Float32`, `Float64`, `ComplexF32` and `ComplexF64` element types.
"""
function geam(alpha::Number, A::CuSparseMatrixCSR{T}, beta::Number, B::CuSparseMatrixCSR{T}; index::SparseChar='O') where {T <: BlasFloat}
    # neither implementation supports 64-bit indices
    A, B = cint_view(A), cint_view(B)

    # the generic SpGEAM API was added in cuSPARSE 12.8.1 (CUDA 13.3); use the
    # legacy csrgeam2 path on older versions.
    version() >= v"12.8.1" ? geam_spgeam(alpha, A, beta, B, index) :
                             geam_csrgeam2(alpha, A, beta, B, index)
end

function geam_spgeam(alpha::Number, A::CuSparseMatrixCSR{T}, beta::Number, B::CuSparseMatrixCSR{T}, index::SparseChar) where {T <: BlasFloat}
    m, n = size(A)
    (m, n) == size(B) || throw(DimensionMismatch("dimensions must match: A has dims $(size(A)), B has dims $(size(B))"))

    alpha_ref = Ref{T}(convert(T, alpha))
    beta_ref  = Ref{T}(convert(T, beta))
    descA = CuSparseMatrixDescriptor(A, index)
    descB = CuSparseMatrixDescriptor(B, index)

    rowPtrC = CuVector{Cint}(undef, m + 1)
    descC = CuSparseMatrixDescriptor(CuSparseMatrixCSR, rowPtrC, T, Cint, m, n, index)
    spgeam_desc = CuSpGEAMDescriptor()

    return GC.@preserve A B rowPtrC begin
        function bufferSize()
            out = Ref{Csize_t}()
            cusparseSpGEAM_bufferSize(handle(), 'N', 'N', alpha_ref, descA, beta_ref, descB,
                                      descC, T, CUSPARSE_SPGEAM_ALG_DEFAULT, spgeam_desc, out)
            return out[]
        end
        with_workspace(bufferSize) do buffer
            # determine the sparsity pattern (fills rowPtrC) and the number of nonzeros
            cusparseSpGEAM_nnz(handle(), 'N', 'N', alpha_ref, descA, beta_ref, descB,
                               descC, T, CUSPARSE_SPGEAM_ALG_DEFAULT, spgeam_desc, buffer)
            nnzC = Ref{Int64}()
            cusparseSpMatGetSize(descC, Ref{Int64}(), Ref{Int64}(), nnzC)

            colValC = CuVector{Cint}(undef, nnzC[])
            nzValC  = CuVector{T}(undef, nnzC[])
            C = CuSparseMatrixCSR{T, Cint}(rowPtrC, colValC, nzValC, (m, n))
            cusparseCsrSetPointers(descC, C.rowPtr, C.colVal, C.nzVal)

            cusparseSpGEAM(handle(), 'N', 'N', alpha_ref, descA, beta_ref, descB,
                           descC, T, CUSPARSE_SPGEAM_ALG_DEFAULT, spgeam_desc, buffer)
            C
        end
    end
end

for (bname,gname,elty) in ((:cusparseScsrgeam2_bufferSizeExt, :cusparseScsrgeam2, :Float32),
                           (:cusparseDcsrgeam2_bufferSizeExt, :cusparseDcsrgeam2, :Float64),
                           (:cusparseCcsrgeam2_bufferSizeExt, :cusparseCcsrgeam2, :ComplexF32),
                           (:cusparseZcsrgeam2_bufferSizeExt, :cusparseZcsrgeam2, :ComplexF64))
    @eval begin
        function geam_csrgeam2(alpha::Number, A::CuSparseMatrixCSR{$elty}, beta::Number, B::CuSparseMatrixCSR{$elty}, index::SparseChar)
            m, n = size(A)
            (m, n) == size(B) || throw(DimensionMismatch("dimensions must match: A has dims $(size(A)), B has dims $(size(B))"))
            descrA = CuMatrixDescriptor('G', 'L', 'N', index)
            descrB = CuMatrixDescriptor('G', 'L', 'N', index)
            descrC = CuMatrixDescriptor('G', 'L', 'N', index)

            rowPtrC = CuVector{Int32}(undef, m+1)

            function bufferSize()
                out = Ref{Csize_t}()
                $bname(handle(), m, n,
                    alpha, descrA, nnz(A), nonzeros(A), A.rowPtr, A.colVal,
                    beta, descrB, nnz(B), nonzeros(B), B.rowPtr, B.colVal,
                    descrC, CU_NULL, rowPtrC, CU_NULL,
                    out)
                return out[]
            end

            return with_workspace(bufferSize) do buffer
                nnzTotal = Ref{Cint}()
                cusparseXcsrgeam2Nnz(handle(), m, n,
                    descrA, nnz(A), A.rowPtr, A.colVal,
                    descrB, nnz(B), B.rowPtr, B.colVal,
                    descrC, rowPtrC, nnzTotal,
                    buffer)

                colValC = CuVector{Int32}(undef, nnzTotal[])
                nzValC  = CuVector{$elty}(undef, nnzTotal[])

                $gname(handle(), m, n,
                    alpha, descrA, nnz(A), nonzeros(A), A.rowPtr, A.colVal,
                    beta, descrB, nnz(B), nonzeros(B), B.rowPtr, B.colVal,
                    descrC, nzValC, rowPtrC, colValC,
                    buffer)
                CuSparseMatrixCSR(rowPtrC, colValC, nzValC, (m, n))
            end
        end
    end
end

function geam(alpha::Number, A::CuSparseMatrixCSC{T}, beta::Number, B::CuSparseMatrixCSC{T}; index::SparseChar='O') where {T <: BlasFloat}
    m, n = size(A)
    (m, n) == size(B) || throw(DimensionMismatch("dimensions must match: A has dims $(size(A)), B has dims $(size(B))"))

    Aᵀ = GPUSparseMatrixCSR(A.colPtr, A.rowVal, A.nzVal, (n, m))
    Bᵀ = GPUSparseMatrixCSR(B.colPtr, B.rowVal, B.nzVal, (n, m))
    Cᵀ = geam(alpha, Aᵀ, beta, Bᵀ; index)

    C = GPUSparseMatrixCSC(Cᵀ.rowPtr, Cᵀ.colVal, Cᵀ.nzVal, (m, n))
    return C
end

"""
    axpby(alpha, x::CuSparseVector, beta, y::CuSparseVector; index='O') -> CuSparseVector

Compute `alpha * x + beta * y` into a new sparse vector, for sparse vectors `x` and `y`. To
add a sparse vector to a dense one in place, use [`axpby!`](@ref).

Computed with [`geam`](@ref), treating `x` and `y` as sparse matrices with one row.
"""
function axpby(alpha::Number, x::CuSparseVector{T}, beta::Number, y::CuSparseVector{T}; index::SparseChar='O') where {T <: BlasFloat}
    n = length(x)
    n == length(y) || throw(DimensionMismatch("dimensions must match: x has length $(length(x)), y has length $(length(y))"))

    # the sum can have more entries than narrow index types can count.
    Ti = promote_type(Cint, SparseArrays.indtype(x), SparseArrays.indtype(y))
    base = index == 'O' ? 1 : 0
    row(v) = GPUSparseMatrixCSR(CuVector{Ti}([base, base + nnz(v)]),
                                convert(CuVector{Ti}, nonzeroinds(v)), nonzeros(v), (1,n))

    C = geam(alpha, row(x), beta, row(y); index)
    z = CuSparseVector{T,Ti}(C.colVal, C.nzVal, n)
    return z
end
