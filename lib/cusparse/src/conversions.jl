export sort_csc, sort_csr, sort_coo

adjtrans_wrappers = ((identity, identity),
                     (M -> :(Transpose{T, <:$M}), M -> :(GPUArrays._sptranspose(parent($M)))),
                     (M -> :(Adjoint{T, <:$M}), M -> :(GPUArrays._spadjoint(parent($M)))))

# conversion routines between different sparse and dense storage formats

"""
    sparse(x::DenseCuMatrix; fmt=:csc)
    sparse(I::CuVector, J::CuVector, V::CuVector, [m, n]; fmt=:csc)

Return a sparse cuda matrix, with type determined by `fmt`.
Possible formats are :csc, :csr, :bsr, and :coo.
"""
function SparseArrays.sparse(x::DenseCuMatrix; fmt=:csc)
    if fmt == :csc
        return CuSparseMatrixCSC(x)
    elseif fmt == :csr
        return CuSparseMatrixCSR(x)
    elseif fmt == :bsr
        return CuSparseMatrixBSR(x)
    elseif fmt == :coo
        return CuSparseMatrixCOO(x)
    else
        throw(ArgumentError("Format :$fmt not available, use :csc, :csr, :bsr or :coo."))
    end
end

function SparseArrays.sparse(I::CuVector, J::CuVector, V::CuVector, args...; kwargs...)
    sparse(Cint.(I), Cint.(J), V, args...; kwargs...)
end

function SparseArrays.sparse(I::CuVector{Cint}, J::CuVector{Cint}, V::CuVector{Tv},
                             m=maximum(I), n=maximum(J);
                             fmt=:csc, combine=nothing) where Tv
    # we use COO as an intermediate format, as it's easy to construct from I/J/V.
    coo = CuSparseMatrixCOO{Tv}(I, J, V, (m, n))

    # The sorting kernel cannot launch for an empty input. Return the requested
    # canonical empty format directly instead.
    if nnz(coo) == 0
        if fmt == :coo
            return coo
        elseif fmt == :csc
            return CuSparseMatrixCSC{Tv,Cint}(CUDACore.ones(Cint, n + 1),
                                              coo.rowInd, nonzeros(coo), (m, n))
        elseif fmt == :csr
            return CuSparseMatrixCSR{Tv,Cint}(CUDACore.ones(Cint, m + 1),
                                              coo.colInd, nonzeros(coo), (m, n))
        end
    end

    # find groups of values that correspond to the same position in the matrix.
    # if there's no duplicates, `groups` will just be a vector of ones.
    # otherwise, it will contain gaps of zeros that indicates duplicate values.
    coo = sort_coo(coo)
    groups = similar(I, Int)
    function find_groups(groups, I, J)
        i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
        if i > length(groups)
            return
        end
        len = 0

        # check if we're at the start of a new group
        @inbounds groups[i] = i == 1 || I[i] != I[i-1] || J[i] != J[i-1]

        return
    end
    call = CUDACore.KernelCall(find_groups, groups, coo.rowInd, coo.colInd)
    kernel = CUDACore.kernel_compile(call)
    config = launch_configuration(kernel.fun)
    threads = min(length(groups), config.threads)
    blocks = cld(length(groups), threads)
    CUDACore.kernel_launch(kernel, call; threads, blocks)

    # if we got any group of more than one element, we need to combine them.
    # this may actually not be required, as some CUSPARSE functions can handle
    # duplicate entries, but it's not clear which ones do and which ones don't.
    # also, to ensure matrix display is correct, combine values eagerly.
    ngroups = mapreduce(!iszero, +, groups)
    if ngroups != length(groups)
        if combine === nothing
            combine = if Tv === Bool
                |
            else
                +
            end
        end

        # by scanning the mask of groups, we can find a mapping for old to new indices
        indices = accumulate(+, groups)

        I = similar(I, ngroups)
        J = similar(J, ngroups)
        V = similar(V, ngroups)

        # use one thread per (old) value, and if it's at the start of a group,
        # combine (if needed) all values and update the output vectors.
        function combine_groups(groups, indices, oldI, oldJ, oldV, newI, newJ, newV, combine)
            i = threadIdx().x + (blockIdx().x - 1) * blockDim().x
            if i > length(groups)
                return
            end

            # check if we're at the start of a group
            @inbounds if groups[i] != 0
                # get a destination index
                j = indices[i]

                # copy values
                newI[j] = oldI[i]
                newJ[j] = oldJ[i]
                val = oldV[i]
                while i < length(groups) && groups[i+1] == 0
                    i += 1
                    val = combine(val, oldV[i])
                end
                newV[j] = val
            end

            return
        end
        call = CUDACore.KernelCall(combine_groups, groups, indices, coo.rowInd, coo.colInd,
                                   coo.nzVal, I, J, V, combine)
        kernel = CUDACore.kernel_compile(call)
        config = launch_configuration(kernel.fun)
        threads = min(length(groups), config.threads)
        blocks = cld(length(groups), threads)
        CUDACore.kernel_launch(kernel, call; threads, blocks)
        synchronize()
        coo = CuSparseMatrixCOO{Tv}(I, J, V, (m, n))
    end

    if fmt == :coo
        return coo
    elseif fmt == :csc
        return CuSparseMatrixCSC(coo)
    elseif fmt == :csr
        return CuSparseMatrixCSR(coo)
    else
        throw(ArgumentError("Format :$fmt not available, use :csc, :csr, or :coo."))
    end
end

# like `sparse(::SparseMatrixCSC)`, never return the input itself
for SparseMatrixType in (:CuSparseMatrixCSC, :CuSparseMatrixCSR, :CuSparseMatrixCOO)
    @eval SparseArrays.sparse(A::$SparseMatrixType) = copy(A)
end
for (wrapa, unwrapa) in Base.tail(adjtrans_wrappers)
    for SparseMatrixType in (:(CuSparseMatrixCSC{T}), :(CuSparseMatrixCSR{T}), :(CuSparseMatrixCOO{T}))
        TypeA = wrapa(SparseMatrixType)
        @eval SparseArrays.sparse(A::$TypeA) where {T} = $(unwrapa(:A))
    end
end

# The SparseArrays fallback recurses forever on AbstractSparseArray parents
# (issue #3042), so materialize the full matrix from the referenced triangle.
function sparse_symmherm(A::Union{Symmetric{T},Hermitian{T}}, fmt::Symbol) where T
    P = CuSparseMatrixCOO(parent(A))
    diag_mask = P.rowInd .== P.colInd
    strict_mask = A.uplo == 'U' ? P.rowInd .< P.colInd : P.rowInd .> P.colInd
    op = A isa Hermitian ? conj : identity
    diag_vals = A isa Hermitian ? T.(real.(P.nzVal[diag_mask])) : P.nzVal[diag_mask]
    strict_rows = P.rowInd[strict_mask]
    strict_cols = P.colInd[strict_mask]
    strict_vals = P.nzVal[strict_mask]
    diag_rows = P.rowInd[diag_mask]
    m, n = size(A)
    sparse(vcat(diag_rows, strict_rows, strict_cols),
           vcat(diag_rows, strict_cols, strict_rows),
           vcat(diag_vals, strict_vals, op.(strict_vals)),
           m, n; fmt)
end

for (SparseMatrixType, fmt) in ((:CuSparseMatrixCSC, :csc),
                                (:CuSparseMatrixCSR, :csr),
                                (:CuSparseMatrixCOO, :coo))
    @eval SparseArrays.sparse(A::Symmetric{T,<:$SparseMatrixType}) where {T} =
        sparse_symmherm(A, $(QuoteNode(fmt)))
    @eval SparseArrays.sparse(A::Hermitian{T,<:$SparseMatrixType}) where {T} =
        sparse_symmherm(A, $(QuoteNode(fmt)))
end

# The sorting and format conversion routines of cuSPARSE only support 32-bit indices.
# Matrices with other index types are narrowed to `Cint` around these calls, and the
# results are widened back to the index type of the input.
function check_cint_indices(op, sizes::Integer...)
    for sz in sizes
        sz <= typemax(Cint) || throw(ArgumentError(
            "$op uses 32-bit indices in cuSPARSE, which cannot represent a size of $sz"))
    end
    return
end

cint_indices(x::CuVector) = convert(CuVector{Cint}, x)

"""
    sort_csc(A::CuSparseMatrixCSC; index='O') -> CuSparseMatrixCSC

Return a copy of `A` with the row indices sorted within each column.

Wraps `cusparseXcscsort`, which uses 32-bit indices: an error is thrown when the size or
number of nonzeros of `A` doesn't fit.
"""
function sort_csc(A::CuSparseMatrixCSC{Tv,Ti}; index::SparseChar='O') where {Tv,Ti}

    m,n = size(A)
    check_cint_indices("sort_csc", m, n, nnz(A) + 1)
    perm = CuArray{Cint}(undef, nnz(A))
    cusparseCreateIdentityPermutation(handle(), nnz(A), perm)

    descA = CuMatrixDescriptor('G', 'L', 'N', index)
    sorted_colPtr = CuVector{Cint}(A.colPtr)
    sorted_rowVal = CuVector{Cint}(A.rowVal)
    function bufferSize()
        out = Ref{Csize_t}()
        cusparseXcscsort_bufferSizeExt(handle(), m, n, nnz(A), sorted_colPtr, sorted_rowVal, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        cusparseXcscsort(handle(), m, n, nnz(A), descA, sorted_colPtr, sorted_rowVal, perm, buffer)
    end
    perm .+= one(Cint)
    sorted_nzVal = A.nzVal[perm]
    CUDACore.unsafe_free!(perm)
    CuSparseMatrixCSC{Tv,Ti}(sorted_colPtr, sorted_rowVal, sorted_nzVal, size(A))
end

"""
    sort_csr(A::CuSparseMatrixCSR; index='O') -> CuSparseMatrixCSR

Return a copy of `A` with the column indices sorted within each row.

Wraps `cusparseXcsrsort`, which uses 32-bit indices: an error is thrown when the size or
number of nonzeros of `A` doesn't fit.
"""
function sort_csr(A::CuSparseMatrixCSR{Tv,Ti}; index::SparseChar='O') where {Tv,Ti}

    m,n = size(A)
    (iszero(m) || iszero(n)) && return A
    check_cint_indices("sort_csr", m, n, nnz(A) + 1)
    perm = CuArray{Cint}(undef, nnz(A))
    cusparseCreateIdentityPermutation(handle(), nnz(A), perm)

    descA = CuMatrixDescriptor('G', 'L', 'N', index)
    sorted_rowPtr = CuVector{Cint}(A.rowPtr)
    sorted_colVal = CuVector{Cint}(A.colVal)
    function bufferSize()
        out = Ref{Csize_t}()
        cusparseXcsrsort_bufferSizeExt(handle(), m, n, nnz(A), sorted_rowPtr, sorted_colVal, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        cusparseXcsrsort(handle(), m, n, nnz(A), descA, sorted_rowPtr, sorted_colVal, perm, buffer)
    end
    perm .+= one(Cint)
    sorted_nzVal = A.nzVal[perm]
    CUDACore.unsafe_free!(perm)
    CuSparseMatrixCSR{Tv,Ti}(sorted_rowPtr, sorted_colVal, sorted_nzVal, size(A))
end

"""
    sort_coo(A::CuSparseMatrixCOO; by=:row) -> CuSparseMatrixCOO

Return a copy of `A` with its entries sorted by row (`by = :row`), or by column
(`by = :col`).

Wraps `cusparseXcoosortByRow` and `cusparseXcoosortByColumn`, which use 32-bit indices: an
error is thrown when the size or number of nonzeros of `A` doesn't fit.
"""
function sort_coo(A::CuSparseMatrixCOO{Tv,Ti}; by::Symbol=:row) where {Tv,Ti}

    by in (:row, :col) || throw(ArgumentError("sort_coo can sort by :row or :col, not :$by"))

    m,n = size(A)
    check_cint_indices("sort_coo", m, n, nnz(A))
    perm = CuArray{Cint}(undef, nnz(A))
    cusparseCreateIdentityPermutation(handle(), nnz(A), perm)

    sorted_rowInd = CuVector{Cint}(A.rowInd)
    sorted_colInd = CuVector{Cint}(A.colInd)
    function bufferSize()
        # It seems that in some cases `out` is not updated
        # and we have the following error in the tests:
        # "Out of GPU memory trying to allocate 127.781 TiB".
        # We set 0 as default value to avoid it.
        out = Ref{Csize_t}(1)
        cusparseXcoosort_bufferSizeExt(handle(), m, n, nnz(A), sorted_rowInd, sorted_colInd, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        by == :row && cusparseXcoosortByRow(handle(), m, n, nnz(A), sorted_rowInd, sorted_colInd, perm, buffer)
        by == :col && cusparseXcoosortByColumn(handle(), m, n, nnz(A), sorted_rowInd, sorted_colInd, perm, buffer)
    end

    perm .+= one(Cint)
    sorted_nzVal = A.nzVal[perm]
    CUDACore.unsafe_free!(perm)
    CuSparseMatrixCOO{Tv,Ti}(sorted_rowInd, sorted_colInd, sorted_nzVal, size(A))
end

@public prune

"""
    prune(A, threshold; index='O')

Return a copy of the sparse CSR or CSC matrix `A` without the entries whose absolute value is
not larger than `threshold`.

Wraps `cusparse<t>pruneCsr2csr`, which NVIDIA has deprecated, for the `Float32` and
`Float64` element types. It uses 32-bit indices: an error is thrown when the size or number
of nonzeros of `A` doesn't fit.
"""
function prune end

for (bname, fname, pname, elty) in ((:cusparseSpruneCsr2csr_bufferSizeExt, :cusparseSpruneCsr2csrNnz, :cusparseSpruneCsr2csr, :Float32),
                                    (:cusparseDpruneCsr2csr_bufferSizeExt, :cusparseDpruneCsr2csrNnz, :cusparseDpruneCsr2csr, :Float64))
    @eval begin
        function prune(A::CuSparseMatrixCSR{$elty, Ti}, threshold::Number; index::SparseChar='O') where {Ti}
            m, n = size(A)
            check_cint_indices("prune", m, n, nnz(A) + 1)
            rowPtr = cint_indices(A.rowPtr)
            colVal = cint_indices(A.colVal)
            descA = CuMatrixDescriptor('G', 'L', 'N', index)
            descC = CuMatrixDescriptor('G', 'L', 'N', index)
            rowPtrC = CuVector{Int32}(undef, m+1)

            function bufferSize()
                out = Ref{Csize_t}()
                $bname(handle(), m, n, nnz(A), descA, nonzeros(A), rowPtr, colVal,
                       Ref{$elty}(threshold), descC, CuPtr{$elty}(CU_NULL), rowPtrC, CuPtr{Int32}(CU_NULL), out)
                return out[]
            end

            return with_workspace(bufferSize) do buffer
                nnzTotal = Ref{Cint}()
                $fname(handle(), m, n, nnz(A), descA, nonzeros(A), rowPtr, colVal,
                       Ref{$elty}(threshold), descC, rowPtrC, nnzTotal, buffer)

                colValC = CuVector{Int32}(undef, nnzTotal[])
                nzValC  = CuVector{$elty}(undef, nnzTotal[])

                $pname(handle(), m, n, nnz(A), descA, nonzeros(A), rowPtr, colVal,
                       Ref{$elty}(threshold), descC, nzValC, rowPtrC, colValC, buffer)
                CuSparseMatrixCSR{$elty, Ti}(rowPtrC, colValC, nzValC, (m, n))
            end
        end

        function prune(A::CuSparseMatrixCSC{$elty, Ti}, threshold::Number; index::SparseChar='O') where {Ti}
            m, n = size(A)
            check_cint_indices("prune", m, n, nnz(A) + 1)
            colPtr = cint_indices(A.colPtr)
            rowVal = cint_indices(A.rowVal)
            descA = CuMatrixDescriptor('G', 'L', 'N', index)
            descC = CuMatrixDescriptor('G', 'L', 'N', index)
            colPtrC = CuVector{Int32}(undef, n+1)

            function bufferSize()
                out = Ref{Csize_t}()
                $bname(handle(), n, m, nnz(A), descA, nonzeros(A), colPtr, rowVal,
                       Ref{$elty}(threshold), descC, CuPtr{$elty}(CU_NULL), colPtrC, CuPtr{Int32}(CU_NULL), out)
                return out[]
            end

            return with_workspace(bufferSize) do buffer
                nnzTotal = Ref{Cint}()
                $fname(handle(), n, m, nnz(A), descA, nonzeros(A), colPtr, rowVal,
                       Ref{$elty}(threshold), descC, colPtrC, nnzTotal, buffer)

                rowValC = CuVector{Int32}(undef, nnzTotal[])
                nzValC  = CuVector{$elty}(undef, nnzTotal[])

                $pname(handle(), n, m, nnz(A), descA, nonzeros(A), colPtr, rowVal,
                       Ref{$elty}(threshold), descC, nzValC, colPtrC, rowValC, buffer)
                CuSparseMatrixCSC{$elty, Ti}(colPtrC, rowValC, nzValC, (m, n))
            end
        end
    end
end

## CSR to CSC

function CuSparseMatrixCSC{T}(S::Transpose{T, <:CuSparseMatrixCSR{T}}) where T
    csr = parent(S)
    return CuSparseMatrixCSC{T}(csr.rowPtr, csr.colVal, csr.nzVal, size(csr))
end

function CuSparseMatrixCSR{T}(S::Transpose{T, <:CuSparseMatrixCSC{T}}) where T
    csc = parent(S)
    return CuSparseMatrixCSR{T}(csc.colPtr, csc.rowVal, csc.nzVal, size(csc))
end

function CuSparseMatrixCSC{T}(S::Adjoint{T, <:CuSparseMatrixCSR{T}}) where {T <: Real}
    csr = parent(S)
    return CuSparseMatrixCSC{T}(csr.rowPtr, csr.colVal, csr.nzVal, size(csr))
end

function CuSparseMatrixCSR{T}(S::Adjoint{T, <:CuSparseMatrixCSC{T}}) where {T <: Real}
    csc = parent(S)
    return CuSparseMatrixCSR{T}(csc.colPtr, csc.rowVal, csc.nzVal, size(csc))
end

function CuSparseMatrixCSC{T}(S::Adjoint{T, <:CuSparseMatrixCSR{T}}) where {T <: Complex}
    csr = parent(S)
    return CuSparseMatrixCSC{T}(csr.rowPtr, csr.colVal, conj.(csr.nzVal), size(csr))
end

function CuSparseMatrixCSR{T}(S::Adjoint{T, <:CuSparseMatrixCSC{T}}) where {T <: Complex}
    csc = parent(S)
    return CuSparseMatrixCSR{T}(csc.colPtr, csc.rowVal, conj.(csc.nzVal), size(csc))
end

for SparseMatrixType in (:CuSparseMatrixCSC, :CuSparseMatrixCSR, :CuSparseMatrixCOO)
    @eval begin
        $SparseMatrixType(S::Diagonal{Tv, <:AbstractVector}) where {Tv} = $SparseMatrixType(cu(S))
        $SparseMatrixType(S::Diagonal{Tv, <:CuArray}) where Tv = $SparseMatrixType{Tv}(S)
        $SparseMatrixType{Tv}(S::Diagonal) where {Tv} = $SparseMatrixType{Tv, Cint}(S)
    end

    if SparseMatrixType == :CuSparseMatrixCOO
        @eval function $SparseMatrixType{Tv, Ti}(S::Diagonal) where {Tv, Ti}
            m = size(S, 1)
            return $SparseMatrixType{Tv, Ti}(CuVector(1:m), CuVector(1:m), convert(CuVector{Tv}, S.diag), (m, m))
        end
    else
        @eval function $SparseMatrixType{Tv, Ti}(S::Diagonal) where {Tv, Ti}
            m = size(S, 1)
            return $SparseMatrixType{Tv, Ti}(CuVector(1:(m+1)), CuVector(1:m), convert(CuVector{Tv}, S.diag), (m, m))
        end
    end
end

# Wrapper around `cusparseCsr2cscEx2` that works around two cuSPARSE bugs:
# - cuSPARSE 12.0: invoking the routine with one-based indexing silently
#   corrupts `cscVal` for matrices with certain shapes (e.g. even `m`). On
#   affected versions we shift the index arrays to zero-based around the call;
#   zero-based indexing returns correct results.
# - cuSPARSE <= 12.6 (NVBUG 5384319, JuliaGPU/CUDA.jl#2806): the routine does
#   not initialize `cscColPtr` for matrices with `n == 0`.
# - cuSPARSE 10.x: the routine rejects matrices without stored elements with
#   CUSPARSE_STATUS_INVALID_VALUE.
# Both empty cases are handled here instead of by the library: the result is an
# empty matrix, whose `cscColPtr` consists of the index base alone.
function _csr2cscEx2!(m, n, nnz_, csrVal::CuVector{T}, csrRowPtr, csrColInd,
                      cscVal::CuVector{T}, cscColPtr::CuVector{Cint}, cscRowInd::CuVector{Cint},
                      action, index, algo) where T
    if iszero(nnz_) || iszero(m) || iszero(n)
        cscColPtr .= (index == 'O' ? one(Cint) : zero(Cint))
        return
    end

    buggy = index == 'O' && v"12.0" <= version() < v"12.1"
    csrRowPtr = buggy ? cint_indices(csrRowPtr) .- one(Cint) : cint_indices(csrRowPtr)
    csrColInd = buggy ? cint_indices(csrColInd) .- one(Cint) : cint_indices(csrColInd)
    effidx = buggy ? 'Z' : index
    function bufferSize()
        out = Ref{Csize_t}(1)
        cusparseCsr2cscEx2_bufferSize(handle(), m, n, nnz_, csrVal,
            csrRowPtr, csrColInd, cscVal, cscColPtr, cscRowInd,
            T, action, effidx, algo, out)
        return out[]
    end
    with_workspace(bufferSize) do buffer
        cusparseCsr2cscEx2(handle(), m, n, nnz_, csrVal,
            csrRowPtr, csrColInd, cscVal, cscColPtr, cscRowInd,
            T, action, effidx, algo, buffer)
    end
    if buggy
        cscColPtr .+= one(Cint)
        cscRowInd .+= one(Cint)
    end
    return
end

# by flipping rows and columns, we can use that to get CSC to CSR too
for elty in (:Float16, :Float32, :Float64, :ComplexF32, :ComplexF64)
    @eval begin
        function CuSparseMatrixCSC{$elty, Ti}(csr::CuSparseMatrixCSR{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti}
            m,n = size(csr)
            check_cint_indices("CSR to CSC conversion", m, n, nnz(csr) + 1)
            colPtr = CUDACore.zeros(Cint, n+1)
            rowVal = CUDACore.zeros(Cint, nnz(csr))
            nzVal = CUDACore.zeros($elty, nnz(csr))
            _csr2cscEx2!(m, n, nnz(csr), nonzeros(csr), csr.rowPtr, csr.colVal,
                         nzVal, colPtr, rowVal, action, index, algo)
            CuSparseMatrixCSC{$elty, Ti}(colPtr,rowVal,nzVal,size(csr))
        end
        CuSparseMatrixCSC{$elty}(csr::CuSparseMatrixCSR{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti} =
            CuSparseMatrixCSC{$elty, Ti}(csr; index=index, action=action, algo=algo)
        CuSparseMatrixCSC(csr::CuSparseMatrixCSR{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti} =
            CuSparseMatrixCSC{$elty, Ti}(csr; index=index, action=action, algo=algo)
        function CuSparseMatrixCSR{$elty, Ti}(csc::CuSparseMatrixCSC{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti}
            m,n    = size(csc)
            check_cint_indices("CSC to CSR conversion", m, n, nnz(csc) + 1)
            rowPtr = CUDACore.zeros(Cint,m+1)
            colVal = CUDACore.zeros(Cint,nnz(csc))
            nzVal  = CUDACore.zeros($elty,nnz(csc))
            _csr2cscEx2!(n, m, nnz(csc), nonzeros(csc), csc.colPtr, rowvals(csc),
                         nzVal, rowPtr, colVal, action, index, algo)
            CuSparseMatrixCSR{$elty, Ti}(rowPtr,colVal,nzVal,size(csc))
        end
        CuSparseMatrixCSR(csc::CuSparseMatrixCSC{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti} =
            CuSparseMatrixCSR{$elty, Ti}(csc; index=index, action=action, algo=algo)
        CuSparseMatrixCSR{$elty}(csc::CuSparseMatrixCSC{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti} =
            CuSparseMatrixCSR{$elty, Ti}(csc; index=index, action=action, algo=algo)
    end
end

# implement conversions for types cuSPARSE has no data type for by widening to one it
# supports. the conversion only moves values around, so narrowing back is exact.
# TODO: cuSPARSE 12 supports CUDA_R_8I, which could carry Bool without widening.
for (elty, welty) in ((:ComplexF16, :ComplexF32),
                      (:Bool, :Float32))
    @eval begin
        function CuSparseMatrixCSC{$elty, Ti}(csr::CuSparseMatrixCSR{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti}
            wide_csr = CuSparseMatrixCSR{$welty, Ti}(csr.rowPtr, csr.colVal, convert(CuVector{$welty}, nonzeros(csr)), size(csr))
            wide_csc = CuSparseMatrixCSC(wide_csr; index=index, action=action, algo=algo)
            return CuSparseMatrixCSC{$elty, Ti}(wide_csc.colPtr, wide_csc.rowVal, convert(CuVector{$elty}, nonzeros(wide_csc)), size(wide_csc))
        end
        CuSparseMatrixCSC{$elty}(csr::CuSparseMatrixCSR{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti} =
            CuSparseMatrixCSC{$elty, Ti}(csr; index=index, action=action, algo=algo)
        CuSparseMatrixCSC(csr::CuSparseMatrixCSR{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti} =
            CuSparseMatrixCSC{$elty, Ti}(csr; index=index, action=action, algo=algo)
        function CuSparseMatrixCSR{$elty, Ti}(csc::CuSparseMatrixCSC{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti}
            wide_csc = CuSparseMatrixCSC{$welty, Ti}(csc.colPtr, csc.rowVal, convert(CuVector{$welty}, nonzeros(csc)), size(csc))
            wide_csr = CuSparseMatrixCSR(wide_csc; index=index, action=action, algo=algo)
            return CuSparseMatrixCSR{$elty, Ti}(wide_csr.rowPtr, wide_csr.colVal, convert(CuVector{$elty}, nonzeros(wide_csr)), size(wide_csr))
        end
        CuSparseMatrixCSR(csc::CuSparseMatrixCSC{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti} =
            CuSparseMatrixCSR{$elty, Ti}(csc; index=index, action=action, algo=algo)
        CuSparseMatrixCSR{$elty}(csc::CuSparseMatrixCSC{$elty, Ti}; index::SparseChar='O', action::cusparseAction_t=CUSPARSE_ACTION_NUMERIC, algo::cusparseCsr2CscAlg_t=CUSPARSE_CSR2CSC_ALG1) where {Ti} =
            CuSparseMatrixCSR{$elty, Ti}(csc; index=index, action=action, algo=algo)
    end
end

# implement Int conversions using reinterpreted Float
for (elty, felty) in ((:Int16, :Float16),
                      (:Int32, :Float32),
                      (:Int64, :Float64),
                      (:Int128, :ComplexF64))
    @eval begin
        function CuSparseMatrixCSR{$elty, Ti}(csc::CuSparseMatrixCSC{$elty, Ti}) where {Ti}
            csc_compat = CuSparseMatrixCSC{$felty, Ti}(
                csc.colPtr,
                csc.rowVal,
                reinterpret($felty, csc.nzVal),
                size(csc)
            )
            csr_compat = CuSparseMatrixCSR(csc_compat)
            CuSparseMatrixCSR{$elty, Ti}(
                csr_compat.rowPtr,
                csr_compat.colVal,
                reinterpret($elty, csr_compat.nzVal),
                size(csr_compat)
            )
        end
        CuSparseMatrixCSR(csc::CuSparseMatrixCSC{$elty, Ti}) where {Ti} =
            CuSparseMatrixCSR{$elty, Ti}(csc)
        CuSparseMatrixCSR{$elty}(csc::CuSparseMatrixCSC{$elty, Ti}) where {Ti} =
            CuSparseMatrixCSR{$elty, Ti}(csc)
        function CuSparseMatrixCSC{$elty, Ti}(csr::CuSparseMatrixCSR{$elty, Ti}) where {Ti}
            csr_compat = CuSparseMatrixCSR{$felty, Ti}(
                csr.rowPtr,
                csr.colVal,
                reinterpret($felty, csr.nzVal),
                size(csr)
            )
            csc_compat = CuSparseMatrixCSC(csr_compat)
            CuSparseMatrixCSC{$elty, Ti}(
                csc_compat.colPtr,
                csc_compat.rowVal,
                reinterpret($elty, csc_compat.nzVal),
                size(csc_compat)
            )
        end
        CuSparseMatrixCSC(csr::CuSparseMatrixCSR{$elty, Ti}) where {Ti} =
            CuSparseMatrixCSC{$elty, Ti}(csr)
        CuSparseMatrixCSC{$elty}(csr::CuSparseMatrixCSR{$elty, Ti}) where {Ti} =
            CuSparseMatrixCSC{$elty, Ti}(csr)
    end
end

## CuSparseVector to CuVector
CUDACore.CuVector(x::CuSparseVector{T}) where {T} = CuVector{T}(x)

function CUDACore.CuVector{T}(sv::CuSparseVector{T}) where {T}
    n = length(sv)
    dv = CUDACore.zeros(T, n)
    scatter!(dv, sv)
end

## CSR to BSR and vice-versa

for (fname,elty) in ((:cusparseScsr2bsr, :Float32),
                     (:cusparseDcsr2bsr, :Float64),
                     (:cusparseCcsr2bsr, :ComplexF32),
                     (:cusparseZcsr2bsr, :ComplexF64))
    @eval begin
        function CuSparseMatrixBSR{$elty}(csr::CuSparseMatrixCSR{$elty, Ti}, blockDim::Integer;
                                          dir::SparseChar='R', index::SparseChar='O') where {Ti}
            m,n = size(csr)
            mb = cld(m, blockDim)
            nb = cld(n, blockDim)
            # cusparseXcsr2bsrNnz rejects zero-dim inputs with CUSPARSE_STATUS_INVALID_VALUE;
            # the result is unambiguously empty, so construct it directly.
            if iszero(m) || iszero(n)
                bsrRowPtr = CuArray{Ti}(undef, mb + 1)
                bsrRowPtr .= one(Ti)
                bsrColInd = CuArray{Ti}(undef, 0)
                bsrNzVal  = CuArray{$elty}(undef, 0)
                return CuSparseMatrixBSR{$elty, Ti}(bsrRowPtr, bsrColInd, bsrNzVal, size(csr), blockDim, dir, 0)
            end
            check_cint_indices("CSR to BSR conversion", m, n, nnz(csr) + 1)
            csrRowPtr = cint_indices(csr.rowPtr)
            csrColInd = cint_indices(csr.colVal)
            nnz_ref = Ref{Cint}(1)
            bsrRowPtr = CUDACore.zeros(Cint, mb + 1)
            cudesca = CuMatrixDescriptor('G', 'L', 'N', index)
            cudescc = CuMatrixDescriptor('G', 'L', 'N', 'O')
            cusparseXcsr2bsrNnz(handle(), dir, m, n, cudesca, csrRowPtr,
                                csrColInd, blockDim, cudescc, bsrRowPtr, nnz_ref)
            (nnz_ref[] > mb * nb) && error("The number of nonzero blocks of the BSR matrix is incorrect.")
            bsrNzVal = CUDACore.zeros($elty, nnz_ref[] * blockDim * blockDim )
            bsrColInd = CUDACore.zeros(Cint, nnz_ref[])
            $fname(handle(), dir, m, n,
                   cudesca, nonzeros(csr), csrRowPtr, csrColInd,
                   blockDim, cudescc, bsrNzVal, bsrRowPtr,
                   bsrColInd)
            CuSparseMatrixBSR{$elty, Ti}(bsrRowPtr, bsrColInd, bsrNzVal, size(csr), blockDim, dir, nnz_ref[])
        end
    end
end

for (fname,elty) in ((:cusparseSbsr2csr, :Float32),
                     (:cusparseDbsr2csr, :Float64),
                     (:cusparseCbsr2csr, :ComplexF32),
                     (:cusparseZbsr2csr, :ComplexF64))
    @eval begin
        function CuSparseMatrixCSR{$elty}(bsr::CuSparseMatrixBSR{$elty, Ti};
                                          index::SparseChar='O') where {Ti}
            m,n = size(bsr)
            mb = cld(m, bsr.blockDim)
            nb = cld(n, bsr.blockDim)
            check_cint_indices("BSR to CSR conversion", widemul(mb, bsr.blockDim),
                               widemul(nb, bsr.blockDim), widemul(bsr.nnzb, widemul(bsr.blockDim, bsr.blockDim)) + 1)
            cudesca = CuMatrixDescriptor('G', 'L', 'N', index)
            cudescc = CuMatrixDescriptor('G', 'L', 'N', 'O')
            # cuSPARSE converts whole blocks, which can extend past the matrix
            padded_m, padded_n = mb*bsr.blockDim, nb*bsr.blockDim
            csrRowPtr = CuArray{Cint}(undef, padded_m + 1)
            # cusparse*bsr2csr does not initialize csrRowPtr when the block grid
            # is empty; pre-fill with the empty-matrix sentinel.
            if iszero(mb) || iszero(nb)
                csrRowPtr .= one(Cint)
            end
            csrColInd = CUDACore.zeros(Cint, nnz(bsr))
            csrNzVal  = CUDACore.zeros($elty, nnz(bsr))
            $fname(handle(), bsr.dir, mb, nb,
                   cudesca, nonzeros(bsr), cint_indices(bsr.rowPtr), cint_indices(bsr.colVal),
                   bsr.blockDim, cudescc, csrNzVal, csrRowPtr,
                   csrColInd)
            csr = CuSparseMatrixCSR{$elty, Ti}(csrRowPtr, csrColInd, csrNzVal, (padded_m, padded_n))
            size(csr) == size(bsr) && return csr
            return csr[CuVector(1:padded_m) .<= m, CuVector(1:padded_n) .<= n]
        end
    end
end

# implement Int conversions using reinterpreted Float
for (elty, felty) in ((:Int16, :Float16),
                      (:Int32, :Float32),
                      (:Int64, :Float64),
                      (:Int128, :ComplexF64))
    @eval begin
        function CuSparseMatrixCSR{$elty}(bsr::CuSparseMatrixBSR{$elty, Ti};
                                          index::SparseChar='O') where {Ti}
            bsr_compat = CuSparseMatrixBSR{$felty, Ti}(
                bsr.rowPtr,
                bsr.colVal,
                reinterpret($felty, bsr.nzVal),
                size(bsr),
                bsr.blockDim,
                bsr.dir,
                bsr.nnzb
            )
            csr_compat = CuSparseMatrixCSR{$felty}(bsr_compat; index)
            CuSparseMatrixCSR{$elty, Ti}(
                csr_compat.rowPtr,
                csr_compat.colVal,
                reinterpret($elty, csr_compat.nzVal),
                size(csr_compat)
            )
        end

        function CuSparseMatrixBSR{$elty}(csr::CuSparseMatrixCSR{$elty, Ti}, blockDim) where {Ti}
            csr_compat = CuSparseMatrixCSR{$felty, Ti}(
                csr.rowPtr,
                csr.colVal,
                reinterpret($felty, csr.nzVal),
                size(csr)
            )
            bsr_compat = CuSparseMatrixBSR(csr_compat, blockDim)
            CuSparseMatrixBSR{$elty, Ti}(
                bsr_compat.rowPtr,
                bsr_compat.colVal,
                reinterpret($elty, bsr_compat.nzVal),
                size(bsr_compat),
                bsr_compat.blockDim,
                bsr_compat.dir,
                bsr_compat.nnzb
            )
        end
    end
end

## CSR to COO and vice-versa

# need both typevars for compatibility with GPUArrays
function CuSparseMatrixCSR{Tv, Ti}(coo::CuSparseMatrixCOO{Tv, Ti}; index::SparseChar='O') where {Tv, Ti}
    m, n = size(coo)
    check_cint_indices("COO to CSR conversion", m, n, nnz(coo) + 1)
    csrRowPtr = CuArray{Cint}(undef, m + 1)
    if iszero(m)
        # cusparseXcoo2csr does not initialize csrRowPtr correctly if m == 0
        csrRowPtr .= (index == 'O' ? one(Cint) : zero(Cint))
    end
    coo = sort_coo(coo)
    cusparseXcoo2csr(handle(), cint_indices(coo.rowInd), nnz(coo), m, csrRowPtr, index)
    CuSparseMatrixCSR{Tv,Ti}(csrRowPtr, coo.colInd, nonzeros(coo), size(coo))
end
CuSparseMatrixCSR{Tv}(coo::CuSparseMatrixCOO{Tv, Ti}; index::SparseChar='O') where {Tv, Ti} = CuSparseMatrixCSR{Tv, Ti}(coo; index)
CuSparseMatrixCSR(coo::CuSparseMatrixCOO{Tv, Ti}; index::SparseChar='O') where {Tv, Ti} = CuSparseMatrixCSR{Tv, Ti}(coo; index)

function CuSparseMatrixCOO{Tv, Ti}(csr::CuSparseMatrixCSR{Tv, Ti}; index::SparseChar='O') where {Tv, Ti}
    m,n = size(csr)
    check_cint_indices("CSR to COO conversion", m, n, nnz(csr) + 1)
    cooRowInd = CuVector{Cint}(undef, nnz(csr))
    cusparseXcsr2coo(handle(), cint_indices(csr.rowPtr), nnz(csr), m, cooRowInd, index)
    CuSparseMatrixCOO{Tv,Ti}(cooRowInd, csr.colVal, nonzeros(csr), size(csr))
end
CuSparseMatrixCOO{Tv}(csr::CuSparseMatrixCSR{Tv, Ti}; index::SparseChar='O') where {Tv, Ti} = CuSparseMatrixCOO{Tv, Ti}(csr; index)
CuSparseMatrixCOO(csr::CuSparseMatrixCSR{Tv, Ti}; index::SparseChar='O') where {Tv, Ti} = CuSparseMatrixCOO{Tv, Ti}(csr; index)

### CSC to COO and viceversa

function CuSparseMatrixCSC{Tv, Ti}(coo::CuSparseMatrixCOO{Tv, Ti}; index::SparseChar='O') where {Tv, Ti}
    m, n = size(coo)
    check_cint_indices("COO to CSC conversion", m, n, nnz(coo) + 1)
    cscColPtr = CuArray{Cint}(undef, n + 1)
    if iszero(n)
        # cusparseXcoo2csr does not initialize cscColPtr correctly if n == 0
        cscColPtr .= (index == 'O' ? one(Cint) : zero(Cint))
    end
    coo = sort_coo(coo; by=:col)
    cusparseXcoo2csr(handle(), cint_indices(coo.colInd), nnz(coo), n, cscColPtr, index)
    CuSparseMatrixCSC{Tv,Ti}(cscColPtr, coo.rowInd, nonzeros(coo), size(coo))
end
CuSparseMatrixCSC{Tv}(coo::CuSparseMatrixCOO{Tv, Ti}; index::SparseChar='O') where {Tv, Ti} = CuSparseMatrixCSC{Tv, Ti}(coo; index)
CuSparseMatrixCSC(coo::CuSparseMatrixCOO{Tv, Ti}; index::SparseChar='O') where {Tv, Ti} = CuSparseMatrixCSC{Tv, Ti}(coo; index)

function CuSparseMatrixCOO{Tv, Ti}(csc::CuSparseMatrixCSC{Tv, Ti}; index::SparseChar='O') where {Tv, Ti}
    m,n = size(csc)
    check_cint_indices("CSC to COO conversion", m, n, nnz(csc) + 1)
    cooColInd = CuVector{Cint}(undef, nnz(csc))
    cusparseXcsr2coo(handle(), cint_indices(csc.colPtr), nnz(csc), n, cooColInd, index)
    coo = CuSparseMatrixCOO{Tv,Ti}(csc.rowVal, cooColInd, nonzeros(csc), size(csc))
    coo = sort_coo(coo)
end
CuSparseMatrixCOO{Tv}(csc::CuSparseMatrixCSC{Tv, Ti}; index::SparseChar='O') where {Tv, Ti} = CuSparseMatrixCOO{Tv, Ti}(csc; index)
CuSparseMatrixCOO(csc::CuSparseMatrixCSC{Tv, Ti}; index::SparseChar='O') where {Tv, Ti} = CuSparseMatrixCOO{Tv, Ti}(csc; index)

### BSR to COO and vice-versa

CuSparseMatrixBSR(coo::CuSparseMatrixCOO, blockdim) = CuSparseMatrixBSR(CuSparseMatrixCSR(coo), blockdim) # no direct conversion
CuSparseMatrixCOO(bsr::CuSparseMatrixBSR) = CuSparseMatrixCOO(CuSparseMatrixCSR(bsr)) # no direct conversion

### BSR to CSC and vice-versa

CuSparseMatrixBSR(csc::CuSparseMatrixCSC, blockdim) = CuSparseMatrixBSR(CuSparseMatrixCSR(csc), blockdim) # no direct conversion
CuSparseMatrixCSC(bsr::CuSparseMatrixBSR) = CuSparseMatrixCSC(CuSparseMatrixCSR(bsr)) # no direct conversion

## sparse to dense, and vice-versa
function CUDACore.CuMatrix{T}(csr::CuSparseMatrixCSR{T}; index::SparseChar='O') where {T}
    denseA = sparsetodense(csr, index)
    return denseA
end

function CUDACore.CuMatrix{T}(csc::CuSparseMatrixCSC{T}; index::SparseChar='O') where {T}
    denseA = sparsetodense(csc, index)
    return denseA
end

Base.copyto!(dest::Array, src::CuSparseMatrix) = copyto!(dest, CuMatrix(src))
# this densifies on the CPU because cuSPARSE cannot scatter all element types (e.g. Int64),
# and only takes a `Vector` to avoid an ambiguity with SparseArrays on Julia 1.14
Base.copyto!(dest::Vector, src::CuSparseVector) = copyto!(dest, Array(src))

function CuSparseMatrixCSR(A::CuMatrix{T}; index::SparseChar='O', sorted::Bool=false) where {T}
    csr = densetosparse(A, :csr, index)
    csr = sorted ? sort_csr(csr; index) : csr
    return csr
end

function CuSparseMatrixCSC(A::CuMatrix{T}; index::SparseChar='O', sorted::Bool=false) where {T}
    csc = densetosparse(A, :csc, index)
    csc = sorted ? sort_csc(csc; index) : csc
    return csc
end

function CUDACore.CuMatrix{T}(bsr::CuSparseMatrixBSR{T, Ti}; index::SparseChar='O') where {T, Ti}
    CuMatrix{T}(CuSparseMatrixCSR{T}(bsr; index))
end

function CuSparseMatrixBSR(A::CuMatrix, blockDim::Integer=max(gcd(size(A)...), 1); index::SparseChar='O')
    m,n = size(A)
    # csr.colVal should be sorted if we want to use "csr2bsr" routines.
    csr = CuSparseMatrixCSR(A; index, sorted=true)
    CuSparseMatrixBSR(csr, blockDim)
end

function CUDACore.CuMatrix{T}(coo::CuSparseMatrixCOO{T}; index::SparseChar='O') where {T}
    sparsetodense(coo, index)
end

function CuSparseMatrixCOO(A::CuMatrix{T}; index::SparseChar='O') where {T}
    densetosparse(A, :coo, index)
end

## CuSparseVector to CuSparseMatrices and vice-versa
function CuSparseVector(A::CuSparseMatrixCSC{T}) where T
    m, n = size(A)
    (n == 1) || error("A doesn't have one column and can't be converted to a CuSparseVector.")
    CuSparseVector{T}(A.rowVal, A.nzVal, m)
end

# no direct conversion
function CuSparseVector(A::CuSparseMatrixCSR{T}) where T
    m, n = size(A)
    (n == 1) || error("A doesn't have one column and can't be converted to a CuSparseVector.")
    B = CuSparseMatrixCSC{T}(A)
    CuSparseVector(B)
end

function CuSparseVector(A::CuSparseMatrixCOO{T}) where T
    m, n = size(A)
    (n == 1) || error("A doesn't have one column and can't be converted to a CuSparseVector.")
    CuSparseVector{T}(A.rowInd, A.nzVal, m)
end

function CuSparseMatrixCSC(x::CuSparseVector{T}) where T
    n = length(x)
    colPtr = CuVector{Int32}([1; nnz(x)+1])
    CuSparseMatrixCSC{T}(colPtr, x.iPtr, nonzeros(x), (n,1))
end

# no direct conversion
function CuSparseMatrixCSR(x::CuSparseVector{T}) where T
    A = CuSparseMatrixCSC(x)
    CuSparseMatrixCSR{T}(A)
end

function CuSparseMatrixCOO(x::CuSparseVector{T}) where T
    n = length(x)
    nnzx = nnz(x)
    colInd = CuVector{Int32}(undef, nnzx)
    fill!(colInd, one(Int32))
    CuSparseMatrixCOO{T}(x.iPtr, colInd, nonzeros(x), (n,1), nnzx)
end
