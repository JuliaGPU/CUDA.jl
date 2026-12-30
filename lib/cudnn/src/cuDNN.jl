"""
    cuDNN

High level interface to cuDNN functions. See
[README.md](https://github.com/JuliaGPU/CUDA.jl/blob/main/lib/cudnn/README.md) for a
design overview.
"""
module cuDNN

using CUDACore
using CUDACore: CUstream, CUgraph, libraryPropertyType
using CUDACore: retry_reclaim, isdebug, initialize_context, @gcsafe_ccall, @checked, resource_finalizer, GPUArrays,
                StridedSubCuArray

using CEnum: @cenum

if CUDACore.local_toolkit
    using CUDA_Runtime_Discovery
else
    import CUDNN_jll
end


@public functional, enable_logging

const _initialized = Ref{Bool}(false)

"""
    functional()

Whether cuDNN is initialized and supports the current device.
"""
function functional()
    _initialized[] || return false
    return supports(device())
end

# cuDNN 9.11 dropped Maxwell, Pascal, and Volta support.
supports(dev::CuDevice) = version() < v"9.11" || capability(dev) >= v"7.5"

# set by `__init__`, and undefined if cuDNN is not available
global libcudnn::String

# core library
include("libcudnn.jl")

# low-level wrappers
include("error.jl")
include("util.jl")
include("base.jl")
include("descriptors.jl")
include("tensor.jl")
include("backend.jl")
include("graph/graph.jl")
include("graph/lower.jl")
include("graph/ops.jl")
include("graph/engines.jl")
include("graph/execute.jl")
include("graph/autotune.jl")
include("graph/cache.jl")
include("ops/attention.jl")
include("ops/convolution.jl")
include("ops/pooling.jl")
include("ops/normalization.jl")

# fixed-function compatibility wrappers
include("legacy/descriptors.jl")
include("legacy/optensor.jl")
include("legacy/convolution.jl")
include("legacy/pooling.jl")
include("legacy/activation.jl")

include("dropout.jl")
include("rnn.jl")
include("softmax.jl")


function math_mode(mode=CUDACore.math_mode())
    if mode == CUDACore.PEDANTIC_MATH
        # don't use tensor cores.
        # on A100, only use them for TF32
        CUDNN_DEFAULT_MATH
    elseif mode == CUDACore.DEFAULT_MATH
        # allow tensor core usage
        CUDNN_TENSOR_OP_MATH
    elseif mode == CUDACore.FAST_MATH
        # also downcast inputs
        CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION
    end
end


## handles

# Execution plans and dropout state travel with their cuDNN handle, so that only one task
# uses them at a time: the plan cache is a `Dict`, which is not safe to modify concurrently.
struct PooledHandle
    handle::cudnnHandle_t
    plans::Dict{Any,Any}
    dropout::DropoutCache
end

# The plan caches of destroyed handles, for the next handles created on the same context.
# Reclaiming memory destroys idle handles, but plans don't hold workspace memory and can
# take long to build (compiling kernels, or timing every engine when autotuning).
# Plans run correctly with a handle other than the one they were built with, which
# `cudnnBackendExecute` takes as an argument.
const idle_plans = Dict{CuContext,Vector{Dict{Any,Any}}}()
const idle_plans_lock = ReentrantLock()

# (requires `idle_plans_lock`)
forget_destroyed_contexts!() = filter!(((ctx, _),) -> CUDACore.isvalid(ctx), idle_plans)

function take_plans!(ctx)
    @lock idle_plans_lock begin
        forget_destroyed_contexts!()
        plans = get(idle_plans, ctx, nothing)
        plans === nothing && return Dict{Any,Any}()
        length(plans) == 1 && delete!(idle_plans, ctx)
        pop!(plans)
    end
end

function handle_ctor(ctx)
    context!(ctx) do
        PooledHandle(cudnnCreate(), take_plans!(ctx), DropoutCache())
    end
end
function handle_dtor(ctx, pooled::PooledHandle)
    context!(ctx) do
        cudnnDestroy(pooled.handle)
    end
    @lock idle_plans_lock begin
        forget_destroyed_contexts!()
        isempty(pooled.plans) ||
            push!(get!(Vector{Dict{Any,Any}}, idle_plans, ctx), pooled.plans)
    end
    return
end
const idle_handles = HandleCache{CuContext,PooledHandle}(handle_ctor, handle_dtor)

# mutable wrapper so the raw handle is released via an object-bound
# finalizer: when TLS state is cleared on reclaim (or the owning task is
# collected) and GC runs, the wrapper is collected and its finalizer
# returns the handle to the idle cache.
mutable struct Handle
    const handle::cudnnHandle_t
    const ctx::CuContext
    const plans::Dict{Any,Any}
    const dropout::DropoutCache
end
Base.unsafe_convert(::Type{cudnnHandle_t}, h::Handle) = h.handle

function handle_finalizer(h::Handle)
    push!(idle_handles, h.ctx, PooledHandle(h.handle, h.plans, h.dropout))
end

const state_cache =
    CUDACore.TaskLocalCache{CuContext, CUDACore.TaskHandleState{Handle, Tuple{CuStream}}}(:cuDNN)

function handle()
    cuda = CUDACore.active_state()
    CUDACore.task_handle(handle_finalizer, state_cache, idle_handles, cuda.context,
                         (cuda.stream,), (cudnnSetStream,)) do pooled
        Handle(pooled.handle, cuda.context, pooled.plans, pooled.dropout)
    end
end


## logging

function log_message(sev::cudnnSeverity_t, udata::Ptr{Cvoid}, dbg::Ptr{cudnnDebug_t},
                     msg::Ptr{UInt8})
    CUDACore.guarded_callback() do
        # each line of the message is NUL-terminated, and the message ends with two NULs
        len = 0
        while len < 1 << 20
            if unsafe_load(msg, len + 1) == 0 && unsafe_load(msg, len + 2) == 0
                break
            end
            len += 1
        end
        lines = split(unsafe_string(msg, len), '\0')
        message = join(rstrip.(lines), '\n')

        level = if sev == CUDNN_SEV_INFO
            CUDACore.Debug
        elseif sev == CUDNN_SEV_WARNING
            CUDACore.Warn
        elseif sev == CUDNN_SEV_ERROR
            CUDACore.Error
        else
            CUDACore.Error
        end
        CUDACore.enqueue_log(cuDNN, level, message)
    end
    return
end

"""
    cuDNN.enable_logging(enable::Bool=true)

Forward log messages from cuDNN to Julia's logging system. API traces are reported at
`Debug` level, and problems (including the library's explanation of why a call failed) at
`Warn` or `Error` level. Starting Julia with `JULIA_DEBUG=cuDNN` enables this
automatically, and also shows the `Debug`-level messages.
"""
function enable_logging(enable::Bool=true)
    if enable
        CUDACore.init_logging()
        callback = @cfunction(log_message, Nothing,
                              (cudnnSeverity_t, Ptr{Cvoid}, Ptr{cudnnDebug_t}, Ptr{UInt8}))
        mask = UInt32(1) << UInt32(CUDNN_SEV_INFO) |
               UInt32(1) << UInt32(CUDNN_SEV_WARNING) |
               UInt32(1) << UInt32(CUDNN_SEV_ERROR)
        cudnnSetCallback(mask, C_NULL, callback)
    else
        # restores the built-in callback, which respects the CUDNN_LOG* environment variables
        cudnnSetCallback(0, C_NULL, C_NULL)
    end
    return
end

function __init__()
    precompiling = ccall(:jl_generating_output, Cint, ()) != 0

    CUDACore.functional() || return

    # find the library
    global libcudnn
    if CUDACore.local_toolkit
        dirs = CUDA_Runtime_Discovery.find_toolkit()
        path = CUDA_Runtime_Discovery.get_library(dirs, "cudnn"; optional=true)
        if path === nothing
            precompiling || @warn "cuDNN is not available on your system (looked in $(join(dirs, ", "))). cuDNN.functional() will return false."
            return
        end
        libcudnn = path
    else
        if !CUDNN_jll.is_available()
            precompiling || @warn "cuDNN is not available for your platform ($(Base.BinaryPlatforms.triplet(CUDNN_jll.host_platform))). cuDNN.functional() will return false."
            return
        end
        libcudnn = CUDNN_jll.libcudnn
    end

    # forward the library's log messages when debugging
    if !precompiling && isdebug(cuDNN)
        enable_logging(true)
    end

    CUDACore.register_reclaimable!(idle_handles)
    CUDACore.register_reclaimable!(state_cache)

    _initialized[] = true

    if !precompiling
        unsupported = filter(!supports, collect(devices()))
        if !isempty(unsupported)
            @warn "cuDNN $(version()) requires a GPU with compute capability 7.5 (Turing) or newer; cuDNN.functional() will return false on $(join(map(CUDACore.name, unsupported), ", "))."
        end
    end
end

include("precompile.jl")

end
