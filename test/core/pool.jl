CUDACore.pool_alloc(0)

@test_throws OutOfGPUMemoryError CuArray{Int}(undef, 10^20)

try
    CuArray{Int}(undef, 10^20)
catch e
    @test startswith(sprint(showerror, e), "Out of GPU memory")
end


@testset "@allocated" begin
    @test (CUDA.@allocated CuArray{Int32}(undef,1)) == 4
end

@testset "@timed" begin
    out = CUDA.@timed CuArray{Int32}(undef, 1)
    @test isa(out.value, CuArray{Int32})
    @test out.gpu_bytes > 0
end

@testset "@time" begin
    ret, out = @grab_output CUDA.@time CuArray{Int32}(undef, 1)
    @test isa(ret, CuArray{Int32})
    @test occursin("1 GPU allocation: 4 bytes", out)

    x = CuArray{Int32}(undef, 6)
    ret, out = @grab_output CUDA.@time Base.unsafe_wrap(CuArray, pointer(x), (2, 3))
    @test isa(ret, CuArray{Int32})
    @test !occursin("GPU allocation", out)
end

@testset "reclaim" begin
    # every level should run without erroring, on any allocator
    for level in instances(CUDACore.ReclaimLevel)
        CUDA.reclaim(level)
    end
    CUDA.reclaim()

    # `retry_reclaim` returns the block's result, retrying while `retry_if` holds
    @test CUDACore.retry_reclaim(isequal(42)) do
            42
        end == 42
    @test CUDACore.retry_reclaim(isequal(42)) do
            41
        end == 41

    # `retry_reclaim` escalates: count how many calls it takes to stop retrying
    let n = Ref(0)
        ret = CUDACore.retry_reclaim(ret -> ret < 2) do
            n[] += 1
            n[]
        end
        @test ret == 2
        @test n[] == 2
    end
end

# CUPTI crashes in `cuMemFreeAsync` when tracing memory activity while not using the
# stream-ordered allocator
can_use_cupti() && CUDACore.stream_ordered(device()) &&
@testset "reclaiming doesn't create memory pools" begin
    # (in a fresh process, as this one may have used every pool already)
    script = """
        using CUDA, Test
        a = CuArray{Float32,1,CUDA.DeviceMemory}(undef, 1)
        # so that the profiler's warm-up allocation of default memory doesn't create a pool
        b = CuArray([1])
        CUDA.synchronize()
        results = CUDA.@profile trace=true CUDA.reclaim()
        @test !any(contains("cuMemPoolCreate"), results.host.name)
    """
    proc, out, err = julia_exec(`-e $script`)
    success(proc) || println(out, err)
    @test success(proc)
end

@testset "pool_status" begin
    CUDA.pool_status(devnull)
    CUDA.used_memory()
    CUDA.cached_memory()
end

@testset "parse_limit" begin
    @test CUDACore.parse_limit("8000kB") == UInt(8000*1000)
    @test CUDACore.parse_limit("8000MB") == UInt(8000*1000*1000)
    @test CUDACore.parse_limit("8GB")    == UInt(8*1000*1000*1000)

    @test CUDACore.parse_limit("8KiB")   == UInt(8*1024)
    @test CUDACore.parse_limit("8MiB")   == UInt(8*1024*1024)
    @test CUDACore.parse_limit("8GiB")   == UInt(8*1024*1024*1024)
end

@testset "one reclaim resolves PTDS releases" begin
    CUDA.reclaim()
    for M in (CUDA.DeviceMemory, CUDA.HostMemory, CUDA.UnifiedMemory)
        CUDA.stream!(CUDA.per_thread_stream()) do
            a = CuArray{UInt8,1,M}(undef, 513)
            CUDA.unsafe_free!(a)
        end
        CUDA.reclaim()
        @test (Base.@atomic CUDACore.host_cache.bytes) == 0
        @test (Base.@atomic CUDACore.unified_cache.bytes) == 0
    end
end

# memory that isn't allocated from a pool is freed in stream order, and is only returned to
# the driver after synchronizing. NVML reports how much this process uses, unlike
# `CUDA.free_memory()`, which other processes affect.
const unpooled_size = 512 * 2^20
function free_unpooled()
    mem = CUDACore.alloc(CUDACore.DeviceMemory, unpooled_size)
    a = unsafe_wrap(CuArray, convert(CuPtr{UInt8}, mem), unpooled_size; own=true)
    a .= 0x01
    CUDA.unsafe_free!(a)
end

@testset "reclaiming returns memory that isn't pooled" begin
    CUDA.reclaim()
    before = gpu_rss_nvml()
    if before !== missing
        free_unpooled()
        CUDA.reclaim()
        @test gpu_rss_nvml() < before + unpooled_size ÷ 2
    end
end

@testset "memory that isn't pooled is returned without reclaiming" begin
    # (without stream-ordered frees, it is only freed when reclaiming memory)
    before = gpu_rss_nvml()
    if before !== missing && CUDACore.async_free_supported(device())
        free_unpooled()
        t0 = time()
        while gpu_rss_nvml() >= before + unpooled_size ÷ 2 && time() - t0 < 10
            sleep(0.1)
        end
        @test gpu_rss_nvml() < before + unpooled_size ÷ 2
    end
end

@testset "early_gc!" begin
    # with a 64 MiB limit, keeping a 56 MiB array alive puts the pool above the pressure
    # at which allocations run the GC. only device memory counts towards that pressure, so
    # don't use the default memory type, which may be unified or host memory.
    script = """
        using CUDA, Test

        function alloc_collects()
            # a collection resets Julia's allocation counter, so that the few bytes the
            # loop allocates can't make Julia collect by itself
            GC.gc()
            before = Base.gc_num().pause
            for _ in 1:4
                CuArray{UInt8,1,CUDA.DeviceMemory}(undef, 1024)
            end
            Base.gc_num().pause > before
        end
        disabled() = CUDA.early_gc!(alloc_collects, false)
        disabled_task() = CUDA.early_gc!(false) do
            fetch(Threads.@spawn alloc_collects())
        end
        reenabled() = CUDA.early_gc!(false) do
            CUDA.early_gc!(alloc_collects, true)
        end

        # compile everything before there's pressure, so that the compiler doesn't run the GC
        @assert !disabled() && !disabled_task() && !reenabled()

        keep = CuArray{UInt8,1,CUDA.DeviceMemory}(undef, 56*2^20)
        @test !disabled()
        @test !disabled_task()
        @test reenabled()
        """
    proc, out, err = julia_exec(`-e $script`, "JULIA_CUDA_HARD_MEMORY_LIMIT" => "64MiB")
    if !success(proc)
        println(out)
        println(err)
    end
    @test success(proc)
end


## device memory for CUDA libraries

# call the C functions that `library_allocator` returns, as a library would
function handler_alloc(h, bytes, stream)
    ptr = Ref{CuPtr{Cvoid}}(CU_NULL)
    status = ccall(h.device_alloc, Cint,
                   (Ptr{Cvoid}, Ptr{CuPtr{Cvoid}}, Csize_t, CUDACore.CUstream),
                   h.ctx, ptr, bytes, stream)
    return status, ptr[]
end
handler_free(h, ptr, bytes, stream) =
    ccall(h.device_free, Cint, (Ptr{Cvoid}, CuPtr{Cvoid}, Csize_t, CUDACore.CUstream),
          h.ctx, ptr, bytes, stream)
# allocate and free memory, throwing if either fails
function handler_roundtrip(h, ptr, bytes, stream)
    ccall(h.device_alloc, Cint, (Ptr{Cvoid}, Ptr{CuPtr{Cvoid}}, Csize_t, CUDACore.CUstream),
          h.ctx, ptr, bytes, stream) == 0 || error("device_alloc failed")
    ccall(h.device_free, Cint, (Ptr{Cvoid}, CuPtr{Cvoid}, Csize_t, CUDACore.CUstream),
          h.ctx, ptr[], bytes, stream) == 0 || error("device_free failed")
    return
end
function library_roundtrip(bytes, stream)
    ptr = CUDA.library_alloc(bytes, stream)
    ptr === nothing && error("library_alloc failed")
    CUDA.library_free(ptr, bytes, stream) || error("library_free failed")
    return
end

function current_context_handle()
    ctx = Ref{CUDACore.CUcontext}()
    CUDACore.unchecked_cuCtxGetCurrent(ctx)
    return ctx[]
end
live_bytes(dev) = CUDACore.memory_stats(dev).live
function spin_kernel(cycles)
    t0 = clock(UInt64)
    while clock(UInt64) - t0 < cycles
    end
    return
end
# release memory that earlier tests left to finalizers, so that releasing it later, e.g. in
# the background, doesn't change the live bytes measured around a call
settle() = (GC.gc(true); CUDACore.drain_retired(); nothing)

@testset "library memory" begin
    MiB = 2^20
    dev = device()
    s = CuStream()
    pooled = CUDACore.stream_ordered(dev)

    h = CUDA.library_allocator()
    @test h.ctx == C_NULL
    @test h.device_alloc != C_NULL && h.device_free != C_NULL
    # preparing a device again changes nothing, and every call returns the same functions
    @test CUDA.library_allocator(dev) == CUDA.library_allocator([dev]) == h

    @testset "round trip" begin
        settle()
        before = live_bytes(dev)
        ptr = CUDA.library_alloc(MiB, s.handle)
        @test ptr isa CuPtr{Cvoid} && ptr != CU_NULL
        @test live_bytes(dev) == before + MiB
        @test CUDACore.device(ptr) == dev
        pooled && @test CUDA.used_memory() >= MiB

        # the memory is usable
        synchronize(s)
        a = unsafe_wrap(CuArray, convert(CuPtr{UInt8}, ptr), MiB)
        fill!(a, 0x2a)
        @test all(==(0x2a), Array(a))
        synchronize()

        settle()
        before = live_bytes(dev)
        @test CUDA.library_free(ptr, MiB, s.handle)
        @test live_bytes(dev) == before - MiB

        @test (CUDA.@allocated library_roundtrip(MiB, s.handle)) == MiB
        timed = CUDA.@timed library_roundtrip(MiB, s.handle)
        @test timed.gpu_memstats.alloc_count == timed.gpu_memstats.free_count == 1
        @test timed.gpu_memtime > 0
    end

    @testset "C functions" begin
        status, ptr = handler_alloc(h, MiB, s.handle)
        @test status == 0 && ptr != CU_NULL
        @test handler_free(h, ptr, MiB, s.handle) == 0

        # generated library wrappers call libraries in a GC-safe state
        out = Ref{CuPtr{Cvoid}}(CU_NULL)
        @test CUDACore.@gcsafe_ccall($(h.device_alloc)(h.ctx::Ptr{Cvoid},
                                                       out::Ptr{CuPtr{Cvoid}}, MiB::Csize_t,
                                                       s.handle::CUDACore.CUstream)::Cint) == 0
        @test CUDACore.@gcsafe_ccall($(h.device_free)(h.ctx::Ptr{Cvoid}, out[]::CuPtr{Cvoid},
                                                      MiB::Csize_t,
                                                      s.handle::CUDACore.CUstream)::Cint) == 0
    end

    @testset "failures" begin
        settle()
        before = live_bytes(dev)
        @test CUDA.library_alloc(0, s.handle) == CU_NULL
        @test CUDA.library_free(CU_NULL, 0, s.handle)
        @test CUDA.library_alloc(-1, s.handle) === nothing
        @test CUDA.library_alloc(typemax(Int), s.handle) === nothing
        @test handler_alloc(h, typemax(Csize_t), s.handle)[1] == 2
        @test ccall(h.device_alloc, Cint,
                    (Ptr{Cvoid}, Ptr{CuPtr{Cvoid}}, Csize_t, CUDACore.CUstream),
                    h.ctx, C_NULL, MiB, s.handle) == 2
        # memory that CUDA doesn't know of
        unknown = CuPtr{Cvoid}(UInt(0x1000))
        @test !CUDA.library_free(unknown, 1, s.handle)
        @test handler_free(h, unknown, 1, s.handle) == 1
        @test live_bytes(dev) == before

        # don't attribute these handled failures to a later error
        CUDACore.discard_driver_log()
    end

    @testset "default streams" begin
        # these are the streams of the current context
        CUDACore.unchecked_cuCtxSetCurrent(context())
        for stream in (CUDACore.CUstream(C_NULL), CUDACore.CU_STREAM_LEGACY,
                       CUDACore.CU_STREAM_PER_THREAD)
            ptr = CUDA.library_alloc(MiB, stream)
            @test ptr !== nothing
            @test CUDACore.device(ptr) == dev
            @test CUDA.library_free(ptr, MiB, stream)
        end
    end

    @testset "streams on older drivers" begin
        # drivers before CUDA 12.8 only report a stream's context
        CUDACore.unchecked_cuCtxSetCurrent(context())
        d = CUDACore.library_device(deviceid(dev))
        for stream in (s.handle, CUDACore.CUstream(C_NULL), CUDACore.CU_STREAM_LEGACY,
                       CUDACore.CU_STREAM_PER_THREAD)
            @test CUDACore.library_device_by_context(stream) === d
        end
    end

    @testset "no context made current" begin
        # as on a thread of a library that hasn't made a context current
        while current_context_handle() != C_NULL
            CUDACore.unchecked_cuCtxSetCurrent(C_NULL)
        end
        status, ptr = handler_alloc(h, MiB, s.handle)
        @test current_context_handle() == C_NULL
        if pooled
            @test status == 0
            @test handler_free(h, ptr, MiB, s.handle) == 0
            @test current_context_handle() == C_NULL
        else
            # `cuMemAlloc` allocates in the current context
            @test status != 0
        end
        CUDACore.unchecked_cuCtxSetCurrent(context())
    end

    @testset "no task state" begin
        ctx = context()
        results = fetch(Threads.@spawn begin
            # as on a library's worker thread, which makes the context current itself
            CUDACore.unchecked_cuCtxSetCurrent(ctx)
            status, ptr = handler_alloc(h, MiB, s.handle)
            (status, handler_free(h, ptr, MiB, s.handle), CUDACore.task_local_state())
        end)
        @test results == (0, 0, nothing)
    end

    @testset "graph capture" begin
        # memory allocated or freed in stream order while capturing would belong to the graph
        settle()
        live_before = live_bytes(dev)
        captured_ptr = Ref{Any}(:unset)
        graph = capture() do
            captured_ptr[] = CUDA.library_alloc(MiB, stream().handle)
        end
        @test captured_ptr[] === nothing
        @test isempty(CUDA.nodes(graph))
        @test live_bytes(dev) == live_before

        mem = CUDA.library_alloc(MiB, s.handle)
        freed = Ref{Any}(:unset)
        graph = capture() do
            freed[] = CUDA.library_free(mem, MiB, stream().handle)
        end
        @test freed[] === false
        @test isempty(CUDA.nodes(graph))
        @test CUDA.library_free(mem, MiB, s.handle)

        # the legacy stream counts as captured while a blocking stream of its context is;
        # that capture stays valid
        blocking = CuStream()
        CUDACore.cuStreamBeginCapture_v2(blocking, CUDA.STREAM_CAPTURE_MODE_RELAXED)
        legacy_ptr = CUDA.library_alloc(MiB, CUDACore.CU_STREAM_LEGACY)
        capture_state = capture_status(blocking).status
        handle = Ref{CUDACore.CUgraph}()
        ended = CUDACore.unchecked_cuStreamEndCapture(blocking, handle)
        ended == CUDACore.SUCCESS && CUDACore.cuGraphDestroy(handle[])
        # don't attribute the refused query to a later error
        CUDACore.discard_driver_log()
        @test legacy_ptr === nothing
        @test capture_state == CUDA.STREAM_CAPTURE_STATUS_ACTIVE
        @test ended == CUDACore.SUCCESS
        @test live_bytes(dev) == live_before
    end

    @testset "no host allocations" begin
        stream = s.handle
        out = Ref{CuPtr{Cvoid}}(CU_NULL)
        library_roundtrip(256, stream)
        handler_roundtrip(h, out, 256, stream)
        @test @allocated(library_roundtrip(256, stream)) == 0
        @test @allocated(handler_roundtrip(h, out, 256, stream)) == 0
    end

    pooled && @testset "doesn't wait for the GPU" begin
        library_roundtrip(MiB, s.handle)
        while_gpu_busy() do
            ptr = CUDA.library_alloc(MiB, s.handle)
            @test ptr !== nothing && CUDA.library_free(ptr, MiB, s.handle)
        end
    end

    !pooled &&
    attribute(dev, CUDA.DEVICE_ATTRIBUTE_COMPUTE_MODE) != CUDA.COMPUTEMODE_EXCLUSIVE_PROCESS &&
    @testset "free waits for its stream" begin
        # `cuMemFree` waits for the work of the memory's context, but not for a stream of
        # another context (or device), whose kernels may still use the memory
        mem = CUDA.library_alloc(MiB, s.handle)
        synchronize(s)
        idle = CuContext(dev) do other
            context!(other) do
                busy = CuStream()
                @cuda stream=busy spin_kernel(UInt64(10))     # compile and load first
                synchronize(busy)
                cycles = 200 * attribute(dev, CUDA.DEVICE_ATTRIBUTE_CLOCK_RATE)  # ~200 ms
                @cuda stream=busy spin_kernel(UInt64(cycles))
                freed = CUDA.library_free(mem, MiB, busy.handle)
                done = CUDACore.isdone(busy)
                synchronize(busy)
                freed && done
            end
        end
        @test idle
    end

    @testset "reserve!" begin
        stats = CUDACore.MemoryStats()
        @test CUDACore.reserve!(stats, 48, 64) && stats.live == 48
        @test !CUDACore.reserve!(stats, 48, 64) && stats.live == 48
        @test CUDACore.reserve!(stats, 16, 64) && stats.live == 64
        @test !CUDACore.reserve!(stats, 1, 64) && stats.live == 64
    end

    @testset "hard memory limit" begin
        # (in fresh processes, as the limit is read once)
        script = """
            using CUDA, CUDACore, Test
            MiB = 2^20
            dev = device()
            s = CuStream()
            live() = CUDACore.memory_stats(dev).live

            @test CUDA.library_alloc(MiB, s.handle) === nothing     # not prepared yet
            CUDA.library_allocator()
            base = live()
            a = CUDA.library_alloc(40MiB, s.handle)
            @test a !== nothing && live() == base + 40MiB
            @test CUDA.library_alloc(40MiB, s.handle) === nothing
            @test live() == base + 40MiB

            # the library's memory counts for CUDA.jl's own allocations
            @test_throws OutOfGPUMemoryError CuArray{UInt8,1,CUDA.DeviceMemory}(undef, 30MiB)
            @test CUDA.library_free(a, 40MiB, s.handle)
            synchronize(s)
            @test live() == base
            CUDA.unsafe_free!(CuArray{UInt8,1,CUDA.DeviceMemory}(undef, 30MiB))
            CUDA.reclaim()

            # an allocation that fails releases the bytes it reserved. without a pool, it
            # fails when no context is current
            if !CUDACore.stream_ordered(dev)
                base = live()
                current = Ref{CUDACore.CUcontext}()
                while CUDACore.unchecked_cuCtxGetCurrent(current) == CUDACore.SUCCESS &&
                      current[] != C_NULL
                    CUDACore.unchecked_cuCtxSetCurrent(C_NULL)
                end
                @test CUDA.library_alloc(MiB, s.handle) === nothing
                @test live() == base
                CUDACore.unchecked_cuCtxSetCurrent(context(dev))
            end

            # concurrent allocations, made like those of a library's worker threads, never
            # exceed the limit together. the tasks only overlap now and then, so try this a
            # few times
            ctx = context(dev)
            peak = Threads.Atomic{Int}(0)
            successes = Threads.Atomic{Int}(0)
            base = live()
            for _ in 1:10
                @sync for _ in 1:8
                    Threads.@spawn begin
                        CUDACore.unchecked_cuCtxSetCurrent(ctx)
                        for _ in 1:50
                            ptr = CUDA.library_alloc(24MiB, s.handle)
                            ptr === nothing && continue
                            Threads.atomic_add!(successes, 1)
                            Threads.atomic_max!(peak, live() - base)
                            CUDA.library_free(ptr, 24MiB, s.handle)
                        end
                    end
                end
            end
            @test successes[] > 0
            @test live() == base
            # (from CUDA 12.2, CUDA.jl's pool enforces the limit, and the bytes are counted
            #  after allocating and freeing, so concurrent frees and allocations can overlap)
            if !(CUDACore.stream_ordered(dev) && CUDACore.driver_version() >= v"12.2")
                @test peak[] <= 64MiB
            end
            """
        for pool in ("cuda", "none")
            proc, out, err = julia_exec(`--threads=4 -e $script`,
                                        "JULIA_CUDA_HARD_MEMORY_LIMIT" => "64MiB",
                                        "JULIA_CUDA_MEMORY_POOL" => pool)
            success(proc) || println(out, err)
            @test success(proc)
        end
    end

    length(devices()) > 1 && @testset "several devices" begin
        dev0 = dev
        dev1 = first(filter(!=(dev0), collect(devices())))
        s1 = device!(() -> CuStream(), dev1)
        if CUDACore.library_device(deviceid(dev1)) === nothing
            @test CUDA.library_alloc(MiB, s1.handle) === nothing     # not prepared yet
        end
        @test CUDA.library_allocator([dev0, dev1]) == h

        # as inside a library call that needs memory on dev1. CUDA.jl's driver wrappers make
        # the task's context current, so don't use them until done.
        ctx0, ctx1 = context(dev0), context(dev1)
        settle()
        CUDACore.unchecked_cuCtxSetCurrent(ctx1)
        live0, live1 = live_bytes(dev0), live_bytes(dev1)
        status1, ptr1 = handler_alloc(h, MiB, s1.handle)
        current1 = current_context_handle()
        status2, ptr2 = handler_alloc(h, MiB, CUDACore.CUstream(C_NULL))   # dev1's
        current2 = current_context_handle()
        delta0, delta1 = live_bytes(dev0) - live0, live_bytes(dev1) - live1
        @test current1 == current2 == ctx1.handle
        @test status1 == status2 == 0
        @test delta0 == 0 && delta1 == 2MiB

        # the stream decides the device, also with another context current
        CUDACore.unchecked_cuCtxSetCurrent(ctx0)
        status3, ptr3 = handler_alloc(h, MiB, s1.handle)
        if CUDACore.stream_ordered(dev1)
            @test status3 == 0
        else
            # `cuMemAlloc` allocates in the current context
            @test status3 != 0
        end
        @test current_context_handle() == ctx0.handle
        @test CUDACore.device(ptr1) == CUDACore.device(ptr2) == dev1
        status3 == 0 && @test CUDACore.device(ptr3) == dev1

        # the memory decides the device when freeing, also with another device's stream.
        # (as with `cuMemFreeAsync`, the free has to follow the allocation, which was made on
        #  dev1's default stream, which dev0's streams don't wait for)
        synchronize(ctx1)
        before0, before1 = live_bytes(dev0), live_bytes(dev1)
        @test handler_free(h, ptr2, MiB, s.handle) == 0
        @test live_bytes(dev0) == before0 && live_bytes(dev1) == before1 - MiB
        @test current_context_handle() == ctx0.handle

        CUDACore.unchecked_cuCtxSetCurrent(ctx1)
        for ptr in (ptr1, (status3 == 0 ? (ptr3,) : ())...)
            @test handler_free(h, ptr, MiB, s1.handle) == 0
        end
        @test live_bytes(dev1) == live1
        CUDACore.unchecked_cuCtxSetCurrent(context())
    end
end
