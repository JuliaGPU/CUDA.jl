## stream-ordered memory pool

function stream_ordered(dev::CuDevice)
  @memoize index=deviceid(dev)+1 begin
    CUDACore.driver_version() >= v"11.3" && memory_pools_supported(dev) && pools_enabled()
  end::Bool
end

# Granting pool access could silently corrupt peer copies on older drivers (#3112).
# R620 adds IOMMU and PCI ACS checks to the peer APIs. Check both versions since a
# forward-compatible libcuda can expose CUDA 13.5 on an older system driver.
function pool_peer_access_supported()
  @memoize begin
    try
      driver_version() >= v"13.5" && NVML.has_nvml() && NVML.driver_version() >= v"620"
    catch err
      err isa Union{NVML.NVMLError, ArgumentError} || rethrow()
      @debug "Could not determine the NVIDIA driver version" exception=(err, catch_backtrace())
      false
    end
  end::Bool
end

# The permission applies to both existing and future allocations from this pool.
function enable_pool_peer_access!(pool::CuMemoryPool, dev::CuDevice)
  @memoize key=(pool, dev)::Tuple{CuMemoryPool,CuDevice} begin
    access!(pool, dev, ACCESS_FLAGS_PROT_READWRITE)
  end::Nothing
end

# whether memory can be freed in stream order, which is also supported for memory that wasn't
# allocated from a pool
function async_free_supported(dev::CuDevice)
  @memoize index=deviceid(dev)+1 begin
    CUDACore.driver_version() >= v"11.3" && memory_pools_supported(dev)
  end::Bool
end

# CUDA.jl's memory pool of a device, with what allocating from it takes
struct DevicePool
  pool::CuMemoryPool
  ctx::CUcontext              # CUDA.jl's context of the device
  stats::MemoryStats          # `memory_stats(dev)`
  used::Threads.Atomic{Bool}  # whether the pool was used since `pool_cleanup` last looked
  limit::UInt                 # the hard limit to check before allocating, or 0
end

# the pools by device ordinal. this is read without locking, so that memory can be allocated
# where a lock can't be taken (see `try_pool_alloc`), so it's only ever replaced. it's
# emptied when the package is loaded, as pools don't outlive the process that created them.
mutable struct DevicePools
  Base.@atomic pools::Vector{Union{Nothing,DevicePool}}
end
const device_pools = DevicePools(Union{Nothing,DevicePool}[])
const device_pools_lock = ReentrantLock()

# CUDA.jl's pool of the device with a given ordinal, or `nothing` if it wasn't created
function device_pool(ordinal::Integer)
  pools = Base.@atomic device_pools.pools
  1 <= ordinal + 1 <= length(pools) || return nothing
  return @inbounds pools[ordinal + 1]
end

# CUDA.jl's pool of a device, creating it if needed
function device_pool(dev::CuDevice)
  p = device_pool(deviceid(dev))
  return p === nothing ? create_device_pool(dev) : p
end

@noinline function create_device_pool(dev::CuDevice)
  @lock device_pools_lock begin
    p = device_pool(deviceid(dev))
    p === nothing || return p

    # in the device's context, as if a task on that device allocated memory first (which
    # also resolves a limit given as a percentage, if this reads it first)
    p = device!(dev) do
      limits = memory_limits()

      # create a custom memory pool and assign it to the device
      # so that other libraries and applications will use it.
      pool = if limits.hard > 0 && CUDACore.driver_version() >= v"12.2"
        CuMemoryPool(dev; maxSize=limits.hard)
      else
        CuMemoryPool(dev)
      end
      memory_pool!(dev, pool)

      # allow the pool to use up all memory of this device
      attribute!(pool, MEMPOOL_ATTR_RELEASE_THRESHOLD,
                 limits.soft == 0 ? typemax(UInt64) : limits.soft)

      # from CUDA 12.2, the pool enforces the hard limit itself
      limit = CUDACore.driver_version() >= v"12.2" ? UInt(0) : limits.hard
      DevicePool(pool, context(dev).handle, memory_stats(dev), Threads.Atomic{Bool}(false),
                 limit)
    end

    old = Base.@atomic device_pools.pools
    pools = Union{Nothing,DevicePool}[i <= length(old) ? old[i] : nothing
                                      for i in 1:max(length(old), deviceid(dev) + 1)]
    pools[deviceid(dev) + 1] = p
    Base.@atomic device_pools.pools = pools

    # launch a task to periodically trim the pool
    if isinteractive() && !isassigned(__pool_cleanup)
      __pool_cleanup[] = errormonitor(Threads.@spawn pool_cleanup())
    end

    return p
  end
end

"""
    pool_create(dev::CuDevice=device()) -> Union{CuMemoryPool,Nothing}

Return CUDA.jl's memory pool of `dev`, creating it, and CUDA.jl's context of the device, if
needed. When created, the pool becomes the device's current memory pool. CUDA.jl owns the
pool, so don't destroy it. Returns `nothing` if the device doesn't use a stream-ordered
memory pool, e.g. with `JULIA_CUDA_MEMORY_POOL=none`.

Call this to use [`try_pool_alloc`](@ref) on a device that CUDA.jl may not have allocated
memory on yet.
"""
pool_create(dev::CuDevice=device()) = stream_ordered(dev) ? device_pool(dev).pool : nothing

# allocate `sz` bytes from a device's memory pool, in stream order on `stream`, and count
# them. this makes a single attempt, only calling the driver: it doesn't make a context
# current, collect garbage or throw. returns the driver's status and the memory.
function alloc_from_pool(p::DevicePool, sz::Int, stream::CUstream)
  p.used[] = true
  if p.limit > 0
    # the memory the pool has reserved includes what it caches, so this can refuse an
    # allocation that would fit after trimming the pool
    reserved = Ref{UInt64}()
    res = @gcsafe_ccall libcuda.cuMemPoolGetAttribute(
            p.pool.handle::CUmemoryPool,
            MEMPOOL_ATTR_RESERVED_MEM_CURRENT::CUmemPool_attribute,
            reserved::Ptr{Cvoid})::CUresult
    res == SUCCESS || return res, CU_NULL
    if reserved[] > p.limit || sz > p.limit - reserved[]
      return ERROR_OUT_OF_MEMORY, CU_NULL
    end
  end

  ptr = Ref{CUdeviceptr}()
  res = @gcsafe_ccall libcuda.cuMemAllocFromPoolAsync(ptr::Ptr{CUdeviceptr}, sz::Csize_t,
                                                      p.pool.handle::CUmemoryPool,
                                                      stream::CUstream)::CUresult
  res == SUCCESS || return res, CU_NULL
  account!(p.stats, sz)
  return res, ptr[]
end


## single allocations, for use where `pool_alloc` can't be used

@public pool_create, try_pool_alloc, try_pool_free

# CUDA.jl's pool of the device of a stream. the NULL, legacy and per-thread streams are
# those of the current context
function stream_pool(stream::CUstream)
  driver_version() >= v"12.8" || return stream_pool_by_context(stream)
  dev = Ref{CUdevice}()
  res = @gcsafe_ccall libcuda.cuStreamGetDevice(stream::CUstream,
                                                dev::Ptr{CUdevice})::CUresult
  return res == SUCCESS ? device_pool(dev[]) : nothing
end

# older drivers only report the stream's context, so look for a device of which that is
# CUDA.jl's context. streams of other contexts aren't found
function stream_pool_by_context(stream::CUstream)
  ctx = Ref{CUcontext}()
  res = @gcsafe_ccall libcuda.cuStreamGetCtx(stream::CUstream,
                                             ctx::Ptr{CUcontext})::CUresult
  res == SUCCESS || return nothing
  for p in (Base.@atomic device_pools.pools)
    p !== nothing && p.ctx == ctx[] && return p
  end
  return nothing
end

# CUDA.jl's pool of the device that memory was allocated on
function memory_pool_of(ptr::CuPtr{Cvoid})
  ordinal = Ref{Cint}()
  res = @gcsafe_ccall libcuda.cuPointerGetAttribute(
          ordinal::Ptr{Cvoid}, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL::CUpointer_attribute,
          ptr::CUdeviceptr)::CUresult
  return res == SUCCESS ? device_pool(ordinal[]) : nothing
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
    try_pool_alloc(bytes::Integer, stream::Ptr) -> Union{CuPtr{Cvoid},Nothing}

Try to allocate `bytes` of device memory from CUDA.jl's memory pool of the device of
`stream` (a `CUstream` or `cudaStream_t`), in stream order on `stream`, like
`cudaMallocAsync`. Returns `nothing` if that fails, and `CU_NULL` for zero bytes. Free the
memory with [`try_pool_free`](@ref).

This is the allocation that `CUDACore.pool_alloc` makes, without what surrounds it: the bytes
count towards CUDA.jl's memory statistics and `JULIA_CUDA_HARD_MEMORY_LIMIT` (before CUDA
12.2, by checking the memory the pool has reserved, which concurrent allocations can
together exceed), but a failed allocation isn't retried after freeing cached memory or
collecting garbage, and the memory isn't managed. It doesn't make a context current, use the task's state, run finalizers, wait
for the GPU, yield, or throw, and it doesn't allocate CPU memory, except to queue the
driver's message about a failure when its log is forwarded (see `CUDA.enable_logging`).
That makes it usable where those things aren't allowed, like in the callbacks with which
CUDA libraries ask for memory from inside their calls (see the manual).

The device has to have CUDA.jl's memory pool, which [`pool_create`](@ref) creates. The
NULL, legacy and per-thread streams belong to the device of the current context. With
drivers older than CUDA 12.8, `stream` also has to belong to CUDA.jl's context of the
device, i.e., its primary context, which libraries that use the CUDA runtime use too.

While `stream` is being captured into a graph, the allocation fails, as the memory would
belong to the graph. A capture must not begin on `stream` while this call runs, as that
isn't detected.
"""
function try_pool_alloc(bytes::Integer, stream::Ptr)
  bytes == 0 && return CU_NULL
  0 < bytes <= typemax(Int) || return nothing
  # the first call of a driver function takes the lock with which Julia looks it up
  without_finalizers(() -> unsafe_try_pool_alloc(Int(bytes), CUstream(stream)))
end

function unsafe_try_pool_alloc(sz::Int, stream::CUstream)
  # memory allocated in stream order while capturing would become part of the graph, outside
  # of the pool, the limit and the statistics (arrays avoid that by allocating outside the
  # graph, see `capture_alloc`). check before looking up the device: for the legacy stream,
  # that would invalidate the capture of a blocking stream
  stream_capturing(stream) && return nothing

  p = stream_pool(stream)
  p === nothing && return nothing
  time = Base.@elapsed begin
    res, ptr = alloc_from_pool(p, sz, stream)
  end
  res == SUCCESS || return nothing

  Base.@atomic alloc_stats.alloc_count += 1
  Base.@atomic alloc_stats.alloc_bytes += sz
  Base.@atomic alloc_stats.total_time += time
  return ptr
end

"""
    try_pool_free(ptr::CuPtr{Cvoid}, bytes::Integer, stream::Ptr) -> Bool

Try to free the `bytes` of device memory at `ptr` that [`try_pool_alloc`](@ref) allocated
(`bytes` has to be the size that was allocated), in stream order on `stream`, which may
belong to another device, like `cudaFreeAsync`. As with `cudaFreeAsync`, the free has to
follow the allocation and every use of the memory: when those were on other streams than
`stream`, make `stream` wait for them first. While `stream` is being captured into a graph,
the memory isn't freed; free it after the capture.

Returns whether the memory was freed. Like `try_pool_alloc`, this can be called where
`CUDACore.pool_free` can't.
"""
function try_pool_free(ptr::CuPtr{Cvoid}, bytes::Integer, stream::Ptr)
  ptr == CU_NULL && return true
  0 <= bytes <= typemax(Int) || return false
  without_finalizers(() -> unsafe_try_pool_free(ptr, Int(bytes), CUstream(stream)))
end

function unsafe_try_pool_free(ptr::CuPtr{Cvoid}, sz::Int, stream::CUstream)
  # a free while capturing would have to become part of the graph, which the driver only
  # allows for memory the graph allocated
  stream_capturing(stream) && return false

  p = memory_pool_of(ptr)
  p === nothing && return false
  time = Base.@elapsed begin
    res = @gcsafe_ccall libcuda.cuMemFreeAsync(ptr::CUdeviceptr, stream::CUstream)::CUresult
  end
  res == SUCCESS || return false

  account!(p.stats, -sz)
  Base.@atomic alloc_stats.free_count += 1
  Base.@atomic alloc_stats.free_bytes += sz
  Base.@atomic alloc_stats.total_time += time
  return true
end


# reclaim unused pool memory after a certain time
const __pool_cleanup = Ref{Task}()
function pool_cleanup()
  idle_counters = Base.fill(0, ndevices())
  while true
    try
      sleep(60)
    catch ex
      if ex isa EOFError
        # If we get EOF here, it's because Julia is shutting down, so we should just exit the loop
        break
      else
        rethrow()
      end
    end

    for (i, dev) in enumerate(devices())
      p = device_pool(deviceid(dev))
      p === nothing && continue

      if Threads.atomic_xchg!(p.used, false)
        idle_counters[i] = 0
      else
        idle_counters[i] += 1
      end

      if idle_counters[i] == 5
        # the pool hasn't been used for a while, so release unused memory. (not using
        # `reclaim`, which would release resources whose release may wait for the GPU)
        device!(dev) do
          trim(p.pool)
        end
      end
    end
  end
end
