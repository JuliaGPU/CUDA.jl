## stream-ordered memory pool

function stream_ordered(dev::CuDevice)
  @memoize index=deviceid(dev)+1 begin
    CUDACore.driver_version() >= v"11.3" && memory_pools_supported(dev) && pools_enabled()
  end::Bool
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

pool_create(dev::CuDevice) = device_pool(dev).pool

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
