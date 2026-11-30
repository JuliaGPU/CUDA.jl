# device memory for CUDA libraries
#
# libraries like cuDSS, cuStateVec and cuTensorNet can take the device memory they need from
# the application, through callbacks they call from inside their own API calls. these run on
# the thread that called the library or on one of its worker threads, with the context of
# the device that needs memory current, which need not be the calling task's (cuDSS's
# multi-GPU mode allocates on every device of a call). CUDA.jl's regular allocator can't
# serve them: our driver wrappers, also the `unchecked_` ones, first make the task's context
# current, and `pool_alloc` allocates for the task's device and stream, may collect garbage
# or wait for the GPU, and throws.
#
# so the functions below take the device from the stream (or, to free, from the memory),
# call the driver directly, and only use what `library_allocator` looked up beforehand
# (memoized lookups can take a lock, and creating a pool may start a task). they hold off
# finalizers, take no lock that could switch tasks, don't allocate on the host, which could
# start a collection, and report failure by returning `nothing` or `false`. memory allocated
# in stream order while capturing would belong to the graph, so they fail on streams that
# are being captured.

@public library_alloc, library_free, library_allocator

# what allocating on a device needs, looked up by `library_allocator`
struct LibraryDevice
  ctx::CUcontext                            # CUDA.jl's context of the device
  pool::CUmemoryPool                        # CUDA.jl's memory pool of the device, or C_NULL
  stats::MemoryStats                        # `memory_stats(dev)`
  mark::Base.RefValue{Union{Nothing,Bool}}  # `pool_mark_ref(dev)`, see `pool_cleanup`
  limit::Int                                # the hard limit to apply here, or 0 for none
end

function LibraryDevice(dev::CuDevice)
  # in the device's context, as if a task on that device allocated memory first (which also
  # resolves a limit given as a percentage, if this reads it first)
  device!(dev) do
    hard = Int(memory_limits().hard)
    if stream_ordered(dev)
      # creating CUDA.jl's pool also makes it the device's current pool. from CUDA 12.2,
      # the pool enforces the hard limit itself (see `pool_create`); before, the memory it
      # has reserved is checked against the limit (see `pool_fits`)
      pool = pool_create(dev).handle
      limit = driver_version() >= v"12.2" ? 0 : hard
    else
      pool = CUmemoryPool(C_NULL)
      limit = hard
    end
    LibraryDevice(context(dev).handle, pool, memory_stats(dev), pool_mark_ref(dev), limit)
  end
end

# the prepared devices, by ordinal. read without locking, so only ever replaced (like
# `destroyed_contexts`)
mutable struct LibraryDevices
  Base.@atomic devices::Vector{Union{Nothing,LibraryDevice}}
end
const library_devices = LibraryDevices(Union{Nothing,LibraryDevice}[])
const library_devices_lock = ReentrantLock()

function library_device(ordinal::Integer)
  devices = Base.@atomic library_devices.devices
  1 <= ordinal + 1 <= length(devices) || return nothing
  return @inbounds devices[ordinal + 1]
end

# the prepared device of a stream. the NULL, legacy and per-thread streams are those of the
# current context
function library_device(stream::CUstream)
  driver_version() >= v"12.8" || return library_device_by_context(stream)
  dev = Ref{CUdevice}()
  res = @gcsafe_ccall libcuda.cuStreamGetDevice(stream::CUstream,
                                                dev::Ptr{CUdevice})::CUresult
  return res == SUCCESS ? library_device(dev[]) : nothing
end

# older drivers only report the stream's context, so look for a device of which that is
# CUDA.jl's context. streams of other contexts aren't found
function library_device_by_context(stream::CUstream)
  ctx = Ref{CUcontext}()
  res = @gcsafe_ccall libcuda.cuStreamGetCtx(stream::CUstream,
                                             ctx::Ptr{CUcontext})::CUresult
  res == SUCCESS || return nothing
  for d in (Base.@atomic library_devices.devices)
    d !== nothing && d.ctx == ctx[] && return d
  end
  return nothing
end

# the prepared device that memory was allocated on
function library_device(ptr::CuPtr{Cvoid})
  ordinal = Ref{Cint}()
  res = @gcsafe_ccall libcuda.cuPointerGetAttribute(
          ordinal::Ptr{Cvoid}, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL::CUpointer_attribute,
          ptr::CUdeviceptr)::CUresult
  return res == SUCCESS ? library_device(ordinal[]) : nothing
end

# whether `stream` is being captured into a graph, or may be: the driver can't tell for the
# legacy stream while a blocking stream of its context is captured. (unlike `is_capturing`,
# this doesn't make a context current)
function stream_capturing(stream::CUstream)
  status = Ref{CUstreamCaptureStatus}()
  res = @gcsafe_ccall libcuda.cuStreamIsCapturing(
          stream::CUstream, status::Ptr{CUstreamCaptureStatus})::CUresult
  return res != SUCCESS || status[] != STREAM_CAPTURE_STATUS_NONE
end

"""
    library_alloc(bytes::Integer, stream::CUstream) -> Union{CuPtr{Cvoid},Nothing}

Allocate `bytes` of device memory for use on `stream`, on behalf of a CUDA library that asks
for it from inside one of its API calls. The memory is allocated on the device of `stream`
(for the NULL, legacy and per-thread default streams: the device of the current context),
which must have been prepared with [`library_allocator`](@ref). With drivers older than CUDA
12.8, which can't report a stream's device, `stream` has to belong to CUDA.jl's context of
the device: its primary context, which libraries that use the CUDA runtime use too.

With CUDA.jl's memory pool (the default), the memory comes from the pool of that device, in
stream order. Without a pool (`JULIA_CUDA_MEMORY_POOL=none`), it is allocated with
`cuMemAlloc`, which requires CUDA.jl's context of the device to be current, as it is inside
libraries that use the CUDA runtime. Either way, the bytes, and the time spent allocating
them, count towards CUDA.jl's memory statistics, and `JULIA_CUDA_HARD_MEMORY_LIMIT` applies
as it does to arrays.

While `stream` is being captured into a graph, the allocation fails: the memory would become
part of the graph, outside of CUDA.jl's pool, limit and statistics, and without a pool the
graph wouldn't keep it alive. A library call that allocates memory this way therefore can't
be captured.

Returns `nothing` if the memory can't be allocated or `stream` is being captured, and
`CU_NULL` for zero bytes. As this is meant to be called from inside another library's call,
it doesn't make a context current or use the task's state, doesn't free memory or collect
garbage to retry, doesn't run finalizers, doesn't wait for the GPU or yield to other tasks,
doesn't allocate CPU memory (except to queue the driver's message about a failure when its
log is forwarded, see `CUDA.enable_logging`), and doesn't throw. When a library call fails
because it couldn't allocate memory, calling `CUDA.reclaim()` before retrying it may help.
"""
function library_alloc(bytes::Integer, stream::CUstream)
  bytes == 0 && return CU_NULL
  0 < bytes <= typemax(Int) || return nothing
  # the first call of a driver function takes the lock with which Julia looks it up
  without_finalizers(() -> _library_alloc(Int(bytes), stream))
end

function _library_alloc(sz::Int, stream::CUstream)
  # memory allocated in stream order while capturing would become part of the graph, outside
  # of the pool, the limit and the statistics, and without a pool the graph wouldn't keep it
  # alive (arrays avoid both by allocating outside the graph, see `capture_alloc`). check
  # before looking up the device: for the legacy stream, that would invalidate the capture
  # of a blocking stream
  stream_capturing(stream) && return nothing

  d = library_device(stream)
  d === nothing && return nothing

  # reserve the bytes before allocating, so that concurrent calls can't exceed the limit
  # together. (arrays check the limit, allocate, and count the bytes after, so an array
  # allocation that overlaps this one still can, as two array allocations can)
  limited = d.limit > 0
  limited && !reserve!(d.stats, sz, d.limit) && return nothing

  ptr = Ref{CUdeviceptr}()
  time = Base.@elapsed begin
    res = if d.pool == C_NULL
      # this allocates in the current context, which can't be changed here, so it has to be
      # CUDA.jl's context of the device
      ctx = Ref{CUcontext}()
      if unchecked_cuCtxGetCurrent(ctx) == SUCCESS && ctx[] == d.ctx
        @gcsafe_ccall libcuda.cuMemAlloc_v2(ptr::Ptr{CUdeviceptr}, sz::Csize_t)::CUresult
      else
        ERROR_INVALID_CONTEXT
      end
    elseif limited && !pool_fits(d.pool, sz, d.limit)
      ERROR_OUT_OF_MEMORY
    else
      d.mark[] = true
      @gcsafe_ccall libcuda.cuMemAllocFromPoolAsync(ptr::Ptr{CUdeviceptr}, sz::Csize_t,
                                                    d.pool::CUmemoryPool,
                                                    stream::CUstream)::CUresult
    end
  end
  if res != SUCCESS
    limited && account!(d.stats, -sz)
    return nothing
  end
  limited || account!(d.stats, sz)

  Base.@atomic alloc_stats.alloc_count += 1
  Base.@atomic alloc_stats.alloc_bytes += sz
  Base.@atomic alloc_stats.total_time += time
  return ptr[]
end

# whether a pool without a maximum size can take `bytes` more without exceeding `limit`.
# like `memory_limit_exceeded`, this checks the memory the pool has reserved, also the
# memory it caches, before allocating. the pool grows in chunks, so its reservation can end
# up to a chunk over the limit, as with arrays
function pool_fits(pool::CUmemoryPool, bytes::Int, limit::Int)
  reserved = Ref{UInt64}()
  res = @gcsafe_ccall libcuda.cuMemPoolGetAttribute(
          pool::CUmemoryPool, MEMPOOL_ATTR_RESERVED_MEM_CURRENT::CUmemPool_attribute,
          reserved::Ptr{Cvoid})::CUresult
  return res == SUCCESS && reserved[] + bytes <= limit
end

"""
    library_free(ptr::CuPtr{Cvoid}, bytes::Integer, stream::CUstream) -> Bool

Free the `bytes` of device memory at `ptr` that [`library_alloc`](@ref) allocated, in stream
order on `stream`. The memory is freed on, and counted for, the device it was allocated on,
whichever device `stream` belongs to. As with `cuMemFreeAsync`, the free has to follow the
allocation and every use of the memory: when those were on other streams than `stream`,
make `stream` wait for them first, e.g. with an event.

Without a memory pool, this waits for the work queued on `stream`, and frees the memory with
`cuMemFree`, which also waits for all work in CUDA.jl's context of its device, as `cudaFree`
does. While `stream` is being captured into a graph, the memory isn't freed (see
`library_alloc`); free it after the capture. Returns whether the memory was freed; freeing
`CU_NULL` does nothing and returns `true`.

Like `library_alloc`, this can be called from inside another library's call.
"""
function library_free(ptr::CuPtr{Cvoid}, bytes::Integer, stream::CUstream)
  ptr == CU_NULL && return true
  0 <= bytes <= typemax(Int) || return false
  without_finalizers(() -> _library_free(ptr, Int(bytes), stream))
end

function _library_free(ptr::CuPtr{Cvoid}, sz::Int, stream::CUstream)
  # while capturing, a free would have to become part of the graph, which the driver only
  # allows for memory the graph allocated, and without a pool `cuMemFree` would free the
  # memory right away, while the graph may still use it
  stream_capturing(stream) && return false

  d = library_device(ptr)
  d === nothing && return false
  time = Base.@elapsed begin
    res = if d.pool != C_NULL
      @gcsafe_ccall libcuda.cuMemFreeAsync(ptr::CUdeviceptr, stream::CUstream)::CUresult
    else
      # `cuMemFree` waits for the work in the memory's context, but not for that of a
      # `stream` of another context or device, whose kernels may still use the memory, so
      # wait for `stream` first. (CUDA.jl frees such memory in stream order on another
      # stream, see `_pool_free`, which needs a lock)
      synced = @gcsafe_ccall libcuda.cuStreamSynchronize(stream::CUstream)::CUresult
      synced == SUCCESS ? @gcsafe_ccall(libcuda.cuMemFree_v2(ptr::CUdeviceptr)::CUresult) :
                          synced
    end
  end
  res == SUCCESS || return false

  account!(d.stats, -sz)
  Base.@atomic alloc_stats.free_count += 1
  Base.@atomic alloc_stats.free_bytes += sz
  Base.@atomic alloc_stats.total_time += time
  return true
end

# the functions that `library_allocator` returns
function library_alloc_callback(ctx::Ptr{Cvoid}, ptr::Ptr{CuPtr{Cvoid}}, bytes::Csize_t,
                                stream::CUstream)
  ptr == C_NULL && return Cint(ERROR_OUT_OF_MEMORY)
  guarded_callback(Cint(ERROR_OUT_OF_MEMORY)) do
    mem = library_alloc(bytes, stream)
    mem === nothing && return Cint(ERROR_OUT_OF_MEMORY)
    unsafe_store!(ptr, mem)
    return Cint(SUCCESS)
  end
end
function library_free_callback(ctx::Ptr{Cvoid}, ptr::CuPtr{Cvoid}, bytes::Csize_t,
                               stream::CUstream)
  guarded_callback(Cint(ERROR_INVALID_VALUE)) do
    library_free(ptr, bytes, stream) ? Cint(SUCCESS) : Cint(ERROR_INVALID_VALUE)
  end
end

"""
    library_allocator([devs]) -> (; ctx, device_alloc, device_free)

Return a device memory handler for CUDA libraries that use the devices `devs`.

`devs` is a device or a collection of devices, by default the task's device, which this
prepares for [`library_alloc`](@ref) and [`library_free`](@ref). The handler consists of C
functions that call them:

    int device_alloc(void *ctx, void **ptr, size_t size, cudaStream_t stream);
    int device_free(void *ctx, void *ptr, size_t size, cudaStream_t stream);

These are the members of cuDSS's `cudssDeviceMemHandler_t`, cuStateVec's
`custatevecDeviceMemHandler_t` and cuTensorNet's `cutensornetDeviceMemHandler_t`. Like
`cudaMallocAsync` and `cudaFreeAsync`, they return 0 on success, and an error code
otherwise. `ctx` isn't used, and can be passed to the library as is. The functions serve all
prepared devices, so a library handle that uses several devices needs a single handler,
prepared for all of them:

```julia
h = CUDA.library_allocator(devs)
handler = cudssDeviceMemHandler_t(h.ctx, h.device_alloc, h.device_free, name)
cudssSetDeviceMemHandler(handle, Ref(handler))
```

Call this before the library may use these devices, and not from inside a library call: it
may create CUDA.jl's context and memory pool of a device (the pool then becomes the device's
current memory pool), and reads the memory limits. Preparing a device again does nothing.
Devices stay prepared, and the functions valid, for the rest of the session.

This also calls the functions once, so that Julia sets up their entry points outside of the
library's calls. On Julia 1.12 and later, that has to happen again after code is loaded or
methods are defined, so call `library_allocator` again then, e.g. when creating a library
handle.
"""
function library_allocator(devs=(device(),))
  init_logging()    # errors in callbacks are reported through the log queue
  @lock library_devices_lock begin
    old = Base.@atomic library_devices.devices
    devices = Union{Nothing,LibraryDevice}[i <= length(old) ? old[i] : nothing
                                           for i in 1:ndevices()]
    for dev in devs
      i = deviceid(dev) + 1
      devices[i] === nothing || continue
      devices[i] = LibraryDevice(dev)
    end
    Base.@atomic library_devices.devices = devices
  end

  # call the functions once: on recent Julia versions, a `@cfunction` sets up its entry
  # point (and compiles its function if needed) when first called, which would allocate and
  # take locks inside the library's call. on Julia 1.12 and later, that happens again on the
  # first call after the world age advanced, so this only covers the current world
  h = library_handler()
  ptr = Ref{CuPtr{Cvoid}}(CU_NULL)
  ccall(h.device_alloc, Cint, (Ptr{Cvoid}, Ptr{CuPtr{Cvoid}}, Csize_t, CUstream),
        h.ctx, ptr, 0, CUstream(C_NULL))
  ccall(h.device_free, Cint, (Ptr{Cvoid}, CuPtr{Cvoid}, Csize_t, CUstream),
        h.ctx, CU_NULL, 0, CUstream(C_NULL))
  return h
end
library_allocator(dev::CuDevice) = library_allocator((dev,))

# (taken in a function of its own, as every method instance that takes a `@cfunction` gets
#  its own, and the same functions should serve all devices)
@noinline library_handler() =
  (; ctx = C_NULL,
     device_alloc = @cfunction(library_alloc_callback, Cint,
                               (Ptr{Cvoid}, Ptr{CuPtr{Cvoid}}, Csize_t, CUstream)),
     device_free = @cfunction(library_free_callback, Cint,
                              (Ptr{Cvoid}, CuPtr{Cvoid}, Csize_t, CUstream)))
