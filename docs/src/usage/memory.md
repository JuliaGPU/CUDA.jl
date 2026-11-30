# Memory management

A crucial aspect of working with a GPU is managing the data on it. The `CuArray` type is the
primary interface for doing so: Creating a `CuArray` will allocate data on the GPU, copying
elements to it will upload, and converting back to an `Array` will download values to the
CPU:

```julia
# generate some data on the CPU
cpu = rand(Float32, 1024)

# allocate on the GPU
gpu = CuArray{Float32}(undef, 1024)

# copy from the CPU to the GPU
copyto!(gpu, cpu)

# download and verify
@test cpu == Array(gpu)
```

A shorter way to accomplish these operations is to call the copy constructor, i.e.
`CuArray(cpu)`.


## Type-preserving upload

In many cases, you might not want to convert your input data to a dense `CuArray`. For
example, with array wrappers you will want to preserve that wrapper type on the GPU and only
upload the contained data. The [Adapt.jl](https://github.com/JuliaGPU/Adapt.jl) package does
exactly that, and contains a list of rules on how to unpack and reconstruct types like array
wrappers so that we can preserve the type when, e.g., uploading data to the GPU:

```julia-repl
julia> cpu = Diagonal([1,2])     # wrapped data on the CPU
2×2 Diagonal{Int64,Array{Int64,1}}:
 1  ⋅
 ⋅  2

julia> using Adapt

julia> gpu = adapt(CuArray, cpu) # upload to the GPU, keeping the wrapper intact
2×2 Diagonal{Int64,CuArray{Int64,1,Nothing}}:
 1  ⋅
 ⋅  2
```

Since this is a very common operation, the `cu` function conveniently does this for you:

```julia-repl
julia> cu(cpu)
2×2 Diagonal{Float32,CuArray{Float32,1,Nothing}}:
 1.0   ⋅
  ⋅   2.0
```

!!! warning

    The `cu` function is opinionated and converts input most floating-point scalars to
    `Float32`. This is often a good call, as `Float64` and many other scalar types perform
    badly on the GPU. If this is unwanted, use `adapt` directly.


## Unified memory

The `CuArray` constructor and the `cu` function default to allocating device memory, which
can be accessed only from the GPU. It is also possible to allocate unified memory, which is
accessible from both the CPU and GPU with the driver taking care of data movement:

```julia-repl
julia> cpu = [1,2]
2-element Vector{Int64}:
 1
 2

julia> gpu = CuVector{Int,CUDA.UnifiedMemory}(cpu)
2-element CuArray{Int64, 1, CUDA.UnifiedMemory}:
 1
 2

julia> gpu = cu(cpu; unified=true)
2-element CuArray{Int64, 1, CUDA.UnifiedMemory}:
 1
 2
```

On devices without concurrent managed access (Windows, and Jetson boards up to Orin), the CPU
cannot access unified memory that is visible to the GPU while any kernel is running, even
one that doesn't use that memory. CUDA.jl therefore keeps the unified memory it allocates
attached to the host until it's used on the GPU, and attaches it to the host again when the
CPU accesses it next, after waiting for the GPU to finish using it. That way, the CPU can
access unified arrays while other tasks keep the GPU busy. This doesn't apply to memory used
in a graph capture (which stays visible to the GPU until freed, because the graph can be
launched at any time), to memory with implicit synchronization disabled, to memory last used
on one of the default streams, or to memory wrapped with `unsafe_wrap`: accessing those on
the CPU still requires the GPU to be idle. Attachment applies to an entire allocation, so
using a wrapper of CUDA.jl-allocated unified memory on the GPU while the array it was taken
from is attached to the host is not supported; use the original array on the GPU first.

Using unified memory has several advantages: it is possible to allocate more memory than the
GPU has available, and the memory can be accessed efficiently from the CPU, either directly
or by wrapping the `CuArray` using an `Array`:

```julia-repl
julia> gpu[1]  # no scalar indexing error!
1

julia> cpu_again = unsafe_wrap(Array, gpu)
2-element Vector{Int64}:
 1
 2
```

This may make it significantly easier to port code to the GPU, as you can incrementally
port parts of your application without having to worry about executing CPU code, or
triggering an `AbstractArray` fallback. It may come at a cost however, as unified memory
needs to be paged in and out of the GPU memory, and cannot be allocated asynchronously. To
alleviate this cost, CUDA.jl automatically prefetches unified memory when passing it to a
kernel.

On recent systems (CUDA 12.2 with the open-source NVIDIA driver) it is also possible to do
the reverse, and access CPU memory from the GPU without having to explicitly allocate
unified memory using the `CuArray` constructor or `cu` function:

```julia-repl
julia> cpu = [1,2];

julia> gpu = unsafe_wrap(CuArray, cpu)
2-element CuArray{Int64, 1, CUDA.UnifiedMemory}:
 1
 2

julia> gpu .+= 1;

julia> cpu
2-element Vector{Int64}:
 2
 3
```

Right now, CUDA.jl still defaults to allocating device memory, but this may change in the
future. If you want to change the default behavior, you can set the `default_memory`
preference of the CUDACore package to `unified` or `host` instead of `device`, e.g., by
adding the following to the `LocalPreferences.toml` file of your active environment:

```toml
[CUDACore]
default_memory = "unified"
```

This preference is read when CUDACore is precompiled, so it only takes effect after
restarting Julia.


## Garbage collection

Instances of the `CuArray` type are managed by the Julia garbage collector. This means that
they will be collected once they are unreachable, and the memory hold by it will be
repurposed or freed. There is no need for manual memory management, just make sure your
objects are not reachable (i.e., there are no instances or references).

Note that the garbage collector itself does not release GPU memory: that happens shortly
after, as explained in the section on [Releasing resources](@ref) below.

### Memory pool

Behind the scenes, a memory pool will hold on to your objects and cache the underlying
memory to speed up future allocations. As a result, your GPU might seem to be running out of
memory while it isn't. When memory pressure is high, the pool will automatically free cached
objects:

```julia-repl
julia> CUDA.pool_status()             # initial state
Effective GPU memory usage: 16.12% (2.537 GiB/15.744 GiB)
Memory pool usage: 0 bytes (0 bytes reserved)

julia> a = CuArray{Int}(undef, 1024);   # allocate 8KB

julia> CUDA.pool_status()
Effective GPU memory usage: 16.35% (2.575 GiB/15.744 GiB)
Memory pool usage: 8.000 KiB (32.000 MiB reserved)

julia> a = nothing; GC.gc(true)

julia> CUDA.pool_status()             # 8KB is now cached
Effective GPU memory usage: 16.34% (2.573 GiB/15.744 GiB)
Memory pool usage: 0 bytes (32.000 MiB reserved)

```

If for some reason you need all cached memory to be reclaimed, call `CUDA.reclaim()`:

```julia-repl
julia> CUDA.reclaim()

julia> CUDA.pool_status()
Effective GPU memory usage: 16.17% (2.546 GiB/15.744 GiB)
Memory pool usage: 0 bytes (0 bytes reserved)
```

!!! note

    It should never be required to manually reclaim memory before performing any
    high-level GPU array operation: Functionality that allocates should itself call into the
    memory pool and free any cached memory if necessary. It is a bug if that operation
    runs into an out-of-memory situation only if not manually reclaiming memory beforehand.


!!! note

    If you need to disable the memory pool, e.g. because of incompatibility with certain
    CUDA APIs, set the environment variable `JULIA_CUDA_MEMORY_POOL` to `none` before
    importing CUDA.jl.


### Memory limits

If you're sharing a GPU with other users or applications, you might want to limit how much
memory is used. By default, CUDA.jl will configure the memory pool to use all available
device memory. You can change this using two environment variables:

* `JULIA_CUDA_SOFT_MEMORY_LIMIT`: This is an advisory limit, used to configure the memory
  pool. If you set this to a nonzero value, the memory pool will attempt to release cached
  memory until memory use falls below this limit. Note that this only happens at specific
  synchronization points, so memory use may temporarily exceed this limit. In addition,
  this limit is incompatible with `JULIA_CUDA_MEMORY_POOL=none`.
* `JULIA_CUDA_HARD_MEMORY_LIMIT`: This is a hard limit, checked before every allocation.
  On older versions of CUDA, before v12.2, this is a relatively expensive limit, so it is
  recommended to first try to use the soft limit.

The value of these variables can be formatted as a number of bytes, optionally followed by
a unit, or as a percentage of the total device memory. Examples: `100M`, `50%`, `1.5GiB`,
`10000`.


### Avoiding GC pressure

When your application performs a lot of memory operations, the time spent during GC might
increase significantly. This happens more often than it does on the CPU because GPUs tend to
have smaller memories and more frequently run out of it. When that happens, CUDA invokes
the Julia garbage collector, which then needs to scan objects to see if they can be freed to
get back some GPU memory.

To avoid having to depend on the Julia GC to free up memory, you can directly inform
CUDA.jl when an allocation can be freed (or reused) by calling the `unsafe_free!`
method. Once you've done so, you cannot use that array anymore:

```julia-repl
julia> a = CuArray([1])
1-element CuArray{Int64,1,Nothing}:
 1

julia> CUDA.unsafe_free!(a)

julia> a
1-element CuArray{Int64,1,Nothing}:
Error showing value of type CuArray{Int64,1,Nothing}:
ERROR: AssertionError: Use of freed memory
```

### Early garbage collection

When GPU memory use is high, CUDA.jl runs the Julia garbage collector before allocating
memory or waiting for the GPU, so that unreachable arrays are freed before memory runs
out. If your code already collects garbage at better moments, e.g., a training loop that
calls `GC.gc(false)` between steps, these extra collections can add needless pauses.
Disable them for a block of code with `CUDA.early_gc!`:

```julia
CUDA.early_gc!(false) do
    train_step!(model, batch)
end
GC.gc(false)
```

The setting applies to the tasks that the block runs and spawns. To disable early
collection everywhere, set the environment variable `JULIA_CUDA_GC_EARLY=false`. In both
cases, an allocation that runs out of memory still runs the garbage collector and retries.


## Batching iterator

If you are dealing with data sets that are too large to fit on the GPU all at once, you can
use `CuIterator` to batch operations:

```julia
julia> batches = [([1], [2]), ([3], [4])]

julia> for (batch, (a,b)) in enumerate(CuIterator(batches))
         println("Batch $batch: ", a .+ b)
       end
Batch 1: [3]
Batch 2: [7]
```

For each batch, every argument (assumed to be an array-like) is uploaded to the GPU using
the `adapt` mechanism from above. Afterwards, the memory is eagerly put back in the CUDA
memory pool using `unsafe_free!` to lower GC pressure.

### Releasing resources

Many CUDA operations that release resources wait for all kernels running on the device to
finish, and block kernel launches from other threads in the meantime. Doing so from a
finalizer could stall whichever thread the garbage collector happens to run on, or even
deadlock if the running kernels depend on that thread. That is why CUDA.jl doesn't release
resources from finalizers. Instead, collected resources are queued, and released later by a
regular task:

- Device memory, and pinned host or unified memory allocated from a memory pool (supported
  by CUDA 13 and later), is freed in stream order the next time CUDA.jl allocates memory or
  synchronizes, or within a second. `CUDA.pool_status()` also does so before reporting.
- Where host or unified memory cannot be allocated from a pool (e.g., on Jetson devices),
  freed allocations are cached and reused once the GPU has finished using them.
- Releasing other resources may wait for the GPU, so that only happens when memory is
  reclaimed: when an allocation runs out of memory, or when calling `CUDA.reclaim()`. This
  includes emptying the caches mentioned above, unpinning host memory (as pinned by
  `CUDA.pin`, or when wrapping an `Array` with `unsafe_wrap`), unloading modules, destroying
  texture arrays, and destroying some library objects. Arrays whose memory was pinned are
  kept alive until then.
- Memory that a graph uses is kept alive as long as the graph, or an executable graph
  instantiated from it, exists, even if the array it belonged to has been freed.

As `CUDA.reclaim()` may wait for the GPU, don't call it while GPU work depends on the calling
task to make progress. Nothing is released while a graph is being captured, and starting a
capture fails while `CUDA.reclaim()` is releasing resources that may wait for the GPU.

### Wrapping CUDA library objects

Packages that wrap objects of CUDA libraries can use [`CUDA.resource_finalizer`](@ref)
instead of `finalizer` to destroy them the same way:

```julia
using CUDA: resource_finalizer

obj = MyLibraryObject(handle)
resource_finalizer(obj) do obj
    destroy_library_object(obj.handle)
end
```

By default, the destructor is only called when memory is reclaimed. If it is known not to
wait for the GPU, pass `blocking=false` to have it called as soon as possible instead.

### Memory for CUDA libraries

Some CUDA libraries, like cuDSS, cuStateVec and cuTensorNet, take the device memory they
need from the application, through a *device memory handler*: a pair of C functions they
call from inside their own API calls. With the handler that [`CUDA.library_allocator`](@ref)
returns, they use CUDA.jl's allocator, and their memory counts towards the memory limits and
statistics like the memory of arrays. With the memory pool (the default), their memory also
comes from CUDA.jl's pool, can reuse memory cached there, and is freed without waiting for
the GPU:

```julia
h = CUDA.library_allocator(devs)   # before the library uses the devices `devs`
handler = cudssDeviceMemHandler_t(h.ctx, h.device_alloc, h.device_free, name)
cudssSetDeviceMemHandler(handle, Ref(handler))
```

Libraries whose callbacks take other arguments can call [`CUDA.library_alloc`](@ref) and
[`CUDA.library_free`](@ref) from their own C functions instead, after preparing the devices
with `library_allocator`.

These callbacks run inside another library's call, possibly on one of its threads, with the
context of the device that needs memory current, which may not be the calling task's.
`library_alloc` therefore takes the device from the stream it is passed, and `library_free`
from the memory. Neither makes another context current, runs finalizers, collects garbage,
allocates CPU memory, yields to other tasks or throws, and only `library_free` without a
pool waits for the GPU. An allocation that fails returns `nothing`, after which the library
typically fails its call; calling `CUDA.reclaim()` before calling it again may help.
CUDA.jl's wrappers of driver functions, also the `unchecked_` ones, make the calling task's
context current, so they can't be used in such callbacks.

These guarantees hold for `library_alloc` and `library_free` themselves, not for how Julia
enters a C function, or for other callbacks that run during them:

- A `@cfunction` sets up its entry point on its first call, compiling its function if
  needed. On Julia 1.12 and later, it also looks its function up again on its first call
  after the world age advanced, that is after code was loaded or a method or constant was
  defined, and compiles it again if those definitions invalidated its code. Either takes
  one of Julia's locks, whose release can run pending finalizers, and allocates.
  `library_allocator` calls its functions once, so call it again after loading code, e.g.
  whenever a library handle is created. Call callbacks of your own once before installing
  them, e.g. to allocate zero bytes, and again after loading code.
- The first call from a thread that Julia hasn't seen, like a worker thread of the library,
  adopts that thread, which allocates.
- With the driver's log forwarded (`CUDA.enable_logging`, which `JULIA_DEBUG=CUDA`
  enables), a driver call that fails, like an allocation that doesn't fit, queues the
  driver's message, which allocates.

While the stream they are passed is being captured into a graph, `library_alloc` and
`library_free` fail, so library calls that allocate memory through the handler can't be
captured. Memory allocated in stream order would become part of the graph, outside of
CUDA.jl's pool, limit and statistics, and without a pool the graph wouldn't keep it alive.
Memory that `library_free` doesn't free during a capture stays allocated, and can be freed
after it.

Without a memory pool (`JULIA_CUDA_MEMORY_POOL=none`), `library_alloc` uses `cuMemAlloc`,
which needs CUDA.jl's context of the device to be current, and `library_free` waits for the
work on the stream it is passed, then frees the memory with `cuMemFree`, which also waits
for all work in CUDA.jl's context of the device. With drivers older than CUDA 12.8, which
can't report a stream's device, the stream passed to `library_alloc` has to belong to
CUDA.jl's context of the device.
