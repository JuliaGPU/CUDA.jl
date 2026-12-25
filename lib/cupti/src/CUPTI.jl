"""
Julia wrappers for CUPTI, the CUDA Profiling Tools Interface, which CUDA.jl's profilers
(`CUDA.@profile`, `CUDA.@metrics`, `CUDA.@sample`) are built on. See
[`CUPTI.ActivityConfig`](@ref), [`CUPTI.range_profile`](@ref) and
[`CUPTI.pc_sample`](@ref).
"""
module CUPTI

using GPUToolbox

using CUDACore
using CUDACore: retry_reclaim, initialize_context
using CUDACore: CUuuid, CUcontext, CUstream, CUdevice, CUdevice_attribute, CUstreamAttrID,
              CUgraph, CUgraphNode, CUgraphNodeType, CUgraphExec, CUaccessPolicyWindow,
              CUstreamAttrValue, CUevent

if CUDACore.local_toolkit
    using CUDA_Runtime_Discovery
else
    import CUDA_Runtime_jll
end

using CEnum: @cenum

using Libdl

using LLVM: LLVM


# set by `__init__`, and undefined if CUPTI is not available
global libcupti::String

# core library
include("libcupti.jl")

include("error.jl")
include("wrappers.jl")
include("profiler.jl")
include("pcsampling.jl")


function __init__()
    native_callbacks[] = nothing
    native_jit[] = nothing

    CUDACore.functional() || return

    # find the library
    global libcupti
    if CUDACore.local_toolkit
        dirs = CUDA_Runtime_Discovery.find_toolkit()
        path = CUDA_Runtime_Discovery.get_library(dirs, "cupti"; optional=true)
        if path === nothing
            return
        end
        libcupti = path
    else
        libcupti = CUDA_Runtime_jll.libcupti
    end
end

include("precompile.jl")

end
