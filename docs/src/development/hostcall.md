# Calling host functions from kernels

CUDA.jl kernels can call Julia functions on the host with [`@hostcall`](@ref). This is meant
for uncommon control paths, such as reporting progress or asking the host for a resource:
every call crosses the CPU–GPU interconnect and is handled by a single host thread, so it
is no way to transfer bulk data. `print`, `println` and `show` in kernels are asynchronous
host calls too (see [Standard output](@ref)).

```julia
const DATA = rand(Float32, 64)
load(i) = DATA[i]
progress(i) = println("thread ", i, " is done")

function kernel(out)
    i = threadIdx().x
    out[i] = @hostcall load(i)::Float32     # blocking call, returns a value
    @hostcall async=true progress(i)        # asynchronous call
    return
end

@cuda threads=64 kernel(out)
synchronize()       # the asynchronous calls have been handled
```

## Calls

`@hostcall f(args...)::R` calls `f` with `args` on the host, waits for it to return, and
converts its result to `R`. The return type is required, like with `@ccall`. Individual
arguments may be annotated (`a::T`) to convert them before they are shipped.

`@hostcall async=true f(args...)` returns as soon as the host has received the call. The
asynchronous calls of a thread are handled in the order it made them (but a later blocking
call may be handled before them), and all calls of a kernel have been handled by the time
`synchronize()`, or a synchronization of the device, returns. Other operations that wait for
the kernel, like copying an array to the host, only wait for its data: use
`CUDA.@sync @cuda ...` if the calls need to have been handled first.

`f` needs to be known statically: a named function, a callable struct, or a closure. All
values, i.e. `f` itself (including what a closure captures), the arguments and the result,
are shipped in their Julia layout, so they have to be `isbits` (or `Nothing`). Device
memory can be passed as a pointer (`pointer(arr)`), which arrives on the host as a
`CuPtr`.

Calls are warp-collective: the lanes that reach a call together share one slot in the
communication area, and each lane gets its own call. Lanes that reach a call separately,
for example in divergent code, make separate calls.

## Handlers

Blocking calls are handled on a dedicated host thread. It doesn't depend on Julia's thread
pools, so calls are handled even when every Julia thread is busy, for example when the one
that launched the kernel is waiting for it in a synchronization. The handler runs with the
kernel's context active. While the kernel waits for it, the handler:

- must not wait for the calling kernel, e.g. by synchronizing the device or its stream, or
  for other host calls, which the same thread has to handle;
- must not compile or load kernels, as loading a module synchronizes the device;
- must not wait for Julia tasks or conditions, or do I/O through libuv (printing, files,
  sockets), which can deadlock while the thread that launched the kernel is blocked in a
  CUDA call ([julia#55525](https://github.com/JuliaLang/julia/issues/55525)).

It may use CUDA, for example to copy device memory to the host, as long as that doesn't
involve waiting for other tasks.

Asynchronous calls are only queued by that thread, and handled by a Julia task as soon as a
Julia thread is available, or else by the next `synchronize()`. Those handlers don't have
the restrictions above: they may print, take locks or synchronize. As `synchronize()` waits
for them, don't call it while holding a lock that a handler needs. That includes the
handlers of other kernels, as all devices and streams share one queue. The queue isn't
bounded: a kernel that makes many asynchronous calls while no Julia thread is available
keeps them all in host memory.

When Julia exits, it still handles the calls that the host has received, giving up when none
finishes for a second. Kernels that are still running aren't waited for.

Handlers are called in the latest world, like `invokelatest`: redefining a function takes
effect for running kernels, and without recompiling them.

## Contexts

Each context gets its own communication area, which is released when the context is
destroyed. As with any other use of a context, its kernels must have finished by then, and
nothing, hostcall handlers included, may submit new work to it.

## Errors

When a handler throws, a later operation that waits for the GPU, like `synchronize()` or a
copy to the host, throws a [`HostcallException`](@ref CUDACore.HostcallException) with the
original error. For an asynchronous call, only `synchronize()` makes sure that its handler
has run. The threads that made a blocking call together (see above) are stopped; those that
made an asynchronous call carry on.

## Performance

Every call involves the device writing its arguments to pinned host memory, the host thread
noticing them, and, for blocking calls, the device reading back the result. Arguments and
results that are larger than 64 bytes take several such round trips. Each lane's
call is handled separately, so a warp-wide call involves 32 Julia calls. The host thread
polls for calls continuously after a kernel that calls host functions is launched, and as
long as it finds calls; when it doesn't, it backs off to short sleeps, and eventually checks
once a millisecond. A call from a kernel that has been running for a while, or that was
launched from a graph, can therefore take up to a millisecond to be noticed. Use
`perf/hostcall.jl` to measure the costs on a given system.

Kernels that don't call host functions are not affected: they don't involve the host thread,
which isn't even started until a kernel that calls host functions is compiled.

Each context gets one communication area, with a slot for every warp that can be resident on
the device, so that warps rarely have to wait for another one to release its slot. The area
takes about 2 KiB of pinned memory per slot, i.e. about 8 MiB on an RTX 5080 and 17 MiB on an
H100.

On devices with a display watchdog, a kernel waiting for a host call counts as running, so
slow handlers can make it exceed the watchdog's limit.
