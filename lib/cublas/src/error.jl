export CUBLASError

struct CUBLASError <: Exception
    code::cublasStatus_t
end

Base.convert(::Type{cublasStatus_t}, err::CUBLASError) = err.code

function Base.showerror(io::IO, err::CUBLASError)
    print(io, "CUBLASError: ", description(err), " (code $(reinterpret(Int32, err.code)), $(name(err)))")
    if err.code == CUBLAS_STATUS_ARCH_MISMATCH
        CUDACore.explain_unsupported_device(io)
    end
    return
end

# cublasGetStatusName and cublasGetStatusString were added in cuBLAS 11.6.1. this is
# determined in `__init__`, so that printing an error doesn't need to query the library.
const status_api = Ref(false)
has_status_api() = status_api[]

name(err::CUBLASError) =
    has_status_api() ? unsafe_string(cublasGetStatusName(err)) : string(err.code)

description(err::CUBLASError) =
    has_status_api() ? unsafe_string(cublasGetStatusString(err)) : legacy_description(err)

## COV_EXCL_START
function legacy_description(err::CUBLASError)
    if err.code == CUBLAS_STATUS_SUCCESS
        "the operation completed successfully"
    elseif err.code == CUBLAS_STATUS_NOT_INITIALIZED
        "the library was not initialized"
    elseif err.code == CUBLAS_STATUS_ALLOC_FAILED
        "the resource allocation failed"
    elseif err.code == CUBLAS_STATUS_INVALID_VALUE
        "an invalid value was used as an argument"
    elseif err.code == CUBLAS_STATUS_ARCH_MISMATCH
        "an absent device architectural feature is required"
    elseif err.code == CUBLAS_STATUS_MAPPING_ERROR
        "an access to GPU memory space failed"
    elseif err.code == CUBLAS_STATUS_EXECUTION_FAILED
        "the GPU program failed to execute"
    elseif err.code == CUBLAS_STATUS_INTERNAL_ERROR
        "an internal operation failed"
    elseif err.code == CUBLAS_STATUS_NOT_SUPPORTED
        "the requested feature is not supported"
    elseif err.code == CUBLAS_STATUS_LICENSE_ERROR
        "error detected trying to check the license"
    else
        "no description for this error"
    end
end
## COV_EXCL_STOP
