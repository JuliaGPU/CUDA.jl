# sparse linear algebra functions that perform operations between sparse matrices and dense
# vectors

export sv2!, sv2, gemvi!

# bsrmv, used by `mv!` for BSR matrices before cuSPARSE 12.6.3
for (fname,elty) in ((:cusparseSbsrmv, :Float32),
                     (:cusparseDbsrmv, :Float64),
                     (:cusparseCbsrmv, :ComplexF32),
                     (:cusparseZbsrmv, :ComplexF64))
    @eval begin
        function bsrmv!(transa::SparseChar,
                        alpha::Number,
                        A::CuSparseMatrixBSR{$elty},
                        X::DenseCuVector{$elty},
                        beta::Number,
                        Y::DenseCuVector{$elty},
                        index::SparseChar)

            # Support transa = 'C' for real matrices
            transa = $elty <: Real && transa == 'C' ? 'T' : transa

            m,n = size(A)
            if transa == 'N'
                chkmvdims(X,n,Y,m)
            end
            if transa == 'T' || transa == 'C'
                chkmvdims(X,m,Y,n)
            end
            mb = cld(m, A.blockDim)
            nb = cld(n, A.blockDim)
            check_cint_indices("bsrmv", mb, nb, A.nnzb + 1)
            rowPtr = cint_indices(A.rowPtr)
            colVal = cint_indices(A.colVal)
            desc = CuMatrixDescriptor('G', 'L', 'N', index)
            # bsrmv accesses whole blocks of X and Y, so pad them when the dimensions of
            # A are not a multiple of the block size
            Xp, Yp = X, Y
            if length(X) % A.blockDim != 0
                Xp = CUDACore.zeros($elty, cld(length(X), A.blockDim) * A.blockDim)
                copyto!(Xp, 1, X, 1, length(X))
            end
            if length(Y) % A.blockDim != 0
                Yp = CUDACore.zeros($elty, cld(length(Y), A.blockDim) * A.blockDim)
                copyto!(Yp, 1, Y, 1, length(Y))
            end
            $fname(handle(), A.dir, transa, mb, nb,
                   A.nnzb, alpha, desc, nonzeros(A), rowPtr,
                   colVal, A.blockDim, Xp, beta, Yp)
            Yp === Y || copyto!(Y, 1, Yp, 1, length(Y))
            Y
        end
    end
end
bsrmv!(transa::SparseChar, alpha::Number, A::CuSparseMatrixBSR, X::DenseCuVector,
       beta::Number, Y::DenseCuVector, index::SparseChar) =
    throw(ErrorException("This operation is not supported by the current CUDA version."))

"""
    sv2!(transa, uplo, diag, alpha, A::CuSparseMatrixBSR, X::CuVector; index='O') -> X

Solve `op(A) * Y = alpha * X` in place in `X`, where `A` is a sparse triangular matrix in BSR
format and `transa` selects `op` (`'N'`, `'T'` or `'C'`).

`uplo` selects the triangle of `A` to use (`'U'` or `'L'`), and `diag` is `'U'` for a unit
diagonal, which is not read, or `'N'`. An error is thrown when the diagonal has a structural
or numerical zero. The dimensions of `A` must be a multiple of its block size. For CSR, CSC
and COO matrices, use [`sv!`](@ref).

Wraps `cusparse<t>bsrsv2_solve`, which NVIDIA has deprecated, for the `Float32`, `Float64`,
`ComplexF32` and `ComplexF64` element types.
"""
function sv2! end

# bsrsv2
for (bname,aname,sname,elty) in ((:cusparseSbsrsv2_bufferSize, :cusparseSbsrsv2_analysis, :cusparseSbsrsv2_solve, :Float32),
                                 (:cusparseDbsrsv2_bufferSize, :cusparseDbsrsv2_analysis, :cusparseDbsrsv2_solve, :Float64),
                                 (:cusparseCbsrsv2_bufferSize, :cusparseCbsrsv2_analysis, :cusparseCbsrsv2_solve, :ComplexF32),
                                 (:cusparseZbsrsv2_bufferSize, :cusparseZbsrsv2_analysis, :cusparseZbsrsv2_solve, :ComplexF64))
    @eval begin
        function sv2!(transa::SparseChar,
                      uplo::SparseChar,
                      diag::SparseChar,
                      alpha::Number,
                      A::CuSparseMatrixBSR{$elty,Cint},
                      X::CuVector{$elty};
                      index::SparseChar='O')

            # Support transa = 'C' for real matrices
            transa = $elty <: Real && transa == 'C' ? 'T' : transa

            desc = CuMatrixDescriptor('G', uplo, diag, index)
            m,n = size(A)
            if m != n
                throw(DimensionMismatch("A must be square, but has dimensions ($m,$n)!"))
            end
            chkwholeblocks(A)
            mb = div(m, A.blockDim)
            mX = length(X)
            if mX != m
                throw(DimensionMismatch("X must have length $m, but has length $mX"))
            end
            info = bsrsv2Info_t[0]
            cusparseCreateBsrsv2Info(info)
            try
                function bufferSize()
                    out = Ref{Cint}(1)
                    $bname(handle(), A.dir, transa, mb, A.nnzb,
                           desc, nonzeros(A), A.rowPtr, A.colVal, A.blockDim,
                           info[1], out)
                    return out[]
                end
                with_workspace(bufferSize) do buffer
                    $aname(handle(), A.dir, transa, mb, A.nnzb,
                            desc, nonzeros(A), A.rowPtr, A.colVal, A.blockDim,
                            info[1], CUSPARSE_SOLVE_POLICY_USE_LEVEL, buffer)
                    # these throw on a zero pivot; numerical ones are only found by the solve
                    cusparseXbsrsv2_zeroPivot(handle(), info[1], Ref{Cint}())
                    $sname(handle(), A.dir, transa, mb, A.nnzb,
                            alpha, desc, nonzeros(A), A.rowPtr, A.colVal,
                            A.blockDim, info[1], X, X,
                            CUSPARSE_SOLVE_POLICY_USE_LEVEL, buffer)
                    cusparseXbsrsv2_zeroPivot(handle(), info[1], Ref{Cint}())
                end
            finally
                cusparseDestroyBsrsv2Info(info[1])
            end
            X
        end
    end
end

"""
    sv2(transa, uplo, [diag='N'], [alpha=1], A::CuSparseMatrixBSR, X::CuVector; index='O') -> Y

Solve `op(A) * Y = alpha * X` for `Y`, like [`sv2!`](@ref) but without overwriting `X`.
`alpha` can only be given together with `diag`.
"""
function sv2(transa::SparseChar, uplo::SparseChar, diag::SparseChar, alpha::Number,
             A::CuSparseMatrixBSR{T}, X::CuVector{T}; index::SparseChar='O') where T
    sv2!(transa,uplo,diag,alpha,A,copy(X); index)
end
function sv2(transa::SparseChar, uplo::SparseChar, diag::SparseChar,
             A::CuSparseMatrixBSR{T}, X::CuVector{T}; index::SparseChar='O') where T
    sv2!(transa,uplo,diag,one(T),A,copy(X); index)
end
function sv2(transa::SparseChar, uplo::SparseChar,
             A::CuSparseMatrixBSR{T}, X::CuVector{T}; index::SparseChar='O') where T
    sv2!(transa,uplo,'N',one(T),A,copy(X); index)
end

"""
    gemvi!(transa, alpha, A::CuMatrix, X::CuSparseVector, beta, Y::CuVector; index='O') -> Y

Compute `Y = alpha * op(A) * X + beta * Y` for a dense matrix `A`, a sparse vector `X` and a
dense vector `Y`, where `transa` selects `op` (`'N'`, `'T'` or, for real matrices, `'C'`).

Wraps `cusparse<t>gemvi`, which NVIDIA deprecated in CUDA 12.8, for the `Float32`,
`Float64`, `ComplexF32` and `ComplexF64` element types.
"""
function gemvi! end

for (bname,fname,elty) in ((:cusparseSgemvi_bufferSize, :cusparseSgemvi, :Float32),
                           (:cusparseDgemvi_bufferSize, :cusparseDgemvi, :Float64),
                           (:cusparseCgemvi_bufferSize, :cusparseCgemvi, :ComplexF32),
                           (:cusparseZgemvi_bufferSize, :cusparseZgemvi, :ComplexF64))
    @eval begin
        function gemvi!(transa::SparseChar,
                        alpha::Number,
                        A::CuMatrix{$elty},
                        X::CuSparseVector{$elty,Cint},
                        beta::Number,
                        Y::CuVector{$elty};
                        index::SparseChar='O')

            # Support transa = 'C' for real matrices
            transa = $elty <: Real && transa == 'C' ? 'T' : transa
            $elty <: Complex && transa == 'C' && throw(ArgumentError("Dense matrix - sparse vector multiplication with the adjoint of a complex matrix is not supported."))

            m,n = size(A)
            lda = max(1,stride(A,2))
            nnzX = nnz(X)

            function bufferSize()
                out = Ref{Cint}()
                $bname(handle(), transa, m, n, nnzX, out)
                return out[]
            end
            with_workspace(bufferSize) do buffer
                $fname(handle(), transa, m, n, alpha, A, lda, nnzX, nonzeros(X), nonzeroinds(X), beta, Y, index, buffer)
            end
            Y
        end
    end
end

function sv2!(transa::SparseChar, uplo::SparseChar, diag::SparseChar, alpha::Number, A::CuSparseMatrixBSR, X::CuVector; index::SparseChar='O')
    sv2!(transa, uplo, diag, alpha, forwarding_view(sv2!, A), X; index)
end
function gemvi!(transa::SparseChar, alpha::Number, A::CuMatrix, X::CuSparseVector, beta::Number, Y::CuVector; index::SparseChar='O')
    gemvi!(transa, alpha, A, forwarding_view(gemvi!, X), beta, Y; index)
end
