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

# a cache as packages can define, with idle resources, and one that a task holds on to
struct TestCache <: CUDA.Reclaimable
    idle::Vector{CuVector{UInt8}}
end
function CUDA.purge!(cache::TestCache)
    foreach(CUDA.unsafe_free!, splice!(cache.idle, eachindex(cache.idle)))
end
CUDA.drop!(cache::TestCache) = (delete!(task_local_storage(), :CUDA_test_cache); nothing)

@testset "caches registered by packages" begin
    cache = TestCache([])
    @test CUDA.register_reclaimable!(cache) === cache

    idle = CUDA.zeros(UInt8, 1024)
    push!(cache.idle, idle)
    task_local_storage(:CUDA_test_cache, CUDA.zeros(UInt8, 1024))

    # only the most aggressive level drops what tasks hold on to
    CUDA.reclaim(CUDA.RECLAIM_PURGE)
    @test isempty(cache.idle)
    @test idle.data.freed
    @test haskey(task_local_storage(), :CUDA_test_cache)
    CUDA.reclaim()
    @test !haskey(task_local_storage(), :CUDA_test_cache)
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

# C functions with the signature of cuDSS's, cuStateVec's and cuTensorNet's device memory
# handlers, built on `try_pool_alloc` and `try_pool_free` as the manual shows
function handler_alloc(ctx::Ptr{Cvoid}, ptr::Ptr{CuPtr{Cvoid}}, size::Csize_t,
                       stream::CUDACore.CUstream)::Cint
    ptr == C_NULL && return 1
    try
        mem = CUDA.try_pool_alloc(size, stream)
        mem === nothing && return 1
        unsafe_store!(ptr, mem)
        return 0
    catch
        return 1
    end
end
function handler_free(ctx::Ptr{Cvoid}, ptr::CuPtr{Cvoid}, size::Csize_t,
                      stream::CUDACore.CUstream)::Cint
    try
        CUDA.try_pool_free(ptr, size, stream) ? 0 : 1
    catch
        return 1
    end
end
const handler_alloc_ptr = Ref{Ptr{Cvoid}}(C_NULL)
const handler_free_ptr = Ref{Ptr{Cvoid}}(C_NULL)
# call them as a library would
function call_alloc(bytes, stream)
    ptr = Ref{CuPtr{Cvoid}}(CU_NULL)
    status = ccall(handler_alloc_ptr[], Cint,
                   (Ptr{Cvoid}, Ptr{CuPtr{Cvoid}}, Csize_t, CUDACore.CUstream),
                   C_NULL, ptr, bytes, stream)
    return status, ptr[]
end
call_free(ptr, bytes, stream) =
    ccall(handler_free_ptr[], Cint, (Ptr{Cvoid}, CuPtr{Cvoid}, Csize_t, CUDACore.CUstream),
          C_NULL, ptr, bytes, stream)
# allocate and free memory, throwing if either fails
function call_roundtrip(out, bytes, stream)
    ccall(handler_alloc_ptr[], Cint,
          (Ptr{Cvoid}, Ptr{CuPtr{Cvoid}}, Csize_t, CUDACore.CUstream),
          C_NULL, out, bytes, stream) == 0 || error("allocation failed")
    ccall(handler_free_ptr[], Cint, (Ptr{Cvoid}, CuPtr{Cvoid}, Csize_t, CUDACore.CUstream),
          C_NULL, out[], bytes, stream) == 0 || error("free failed")
    return
end
function try_roundtrip(bytes, stream)
    ptr = CUDA.try_pool_alloc(bytes, stream)
    ptr === nothing && error("try_pool_alloc failed")
    CUDA.try_pool_free(ptr, bytes, stream) || error("try_pool_free failed")
    return
end

function current_context_handle()
    ctx = Ref{CUDACore.CUcontext}()
    CUDACore.unchecked_cuCtxGetCurrent(ctx)
    return ctx[]
end
live_bytes(dev) = CUDACore.memory_stats(dev).live
# release memory that earlier tests left to finalizers, so that releasing it later, e.g. in
# the background, doesn't change the live bytes measured around a call
settle() = (GC.gc(true); CUDACore.drain_retired(); nothing)

CUDACore.stream_ordered(device()) || @testset "pool_create without a pool" begin
    @test CUDA.pool_create() === nothing
end

CUDACore.stream_ordered(device()) && @testset "single pool allocations" begin
    MiB = 2^20
    dev = device()
    s = CuStream()

    pool = CUDA.pool_create()
    @test pool === CUDA.pool_create(dev)
    @test memory_pool(dev).handle == pool.handle       # it's the device's current pool

    handler_alloc_ptr[] = @cfunction(handler_alloc, Cint,
                                     (Ptr{Cvoid}, Ptr{CuPtr{Cvoid}}, Csize_t,
                                      CUDACore.CUstream))
    handler_free_ptr[] = @cfunction(handler_free, Cint,
                                    (Ptr{Cvoid}, CuPtr{Cvoid}, Csize_t, CUDACore.CUstream))

    @testset "round trip" begin
        settle()
        before = live_bytes(dev)
        ptr = CUDA.try_pool_alloc(MiB, s.handle)
        @test ptr isa CuPtr{Cvoid} && ptr != CU_NULL
        @test live_bytes(dev) == before + MiB
        @test CUDACore.device(ptr) == dev
        @test CUDA.used_memory() >= MiB

        # the memory is usable
        synchronize(s)
        a = unsafe_wrap(CuArray, convert(CuPtr{UInt8}, ptr), MiB)
        fill!(a, 0x2a)
        @test all(==(0x2a), Array(a))
        synchronize()

        settle()
        before = live_bytes(dev)
        @test CUDA.try_pool_free(ptr, MiB, s.handle)
        @test live_bytes(dev) == before - MiB

        @test (CUDA.@allocated try_roundtrip(MiB, s.handle)) == MiB
        timed = CUDA.@timed try_roundtrip(MiB, s.handle)
        @test timed.gpu_memstats.alloc_count == timed.gpu_memstats.free_count == 1
        @test timed.gpu_memtime > 0
    end

    @testset "C functions" begin
        status, ptr = call_alloc(MiB, s.handle)
        @test status == 0 && ptr != CU_NULL
        @test call_free(ptr, MiB, s.handle) == 0

        # generated library wrappers call libraries in a GC-safe state
        out = Ref{CuPtr{Cvoid}}(CU_NULL)
        @test CUDACore.@gcsafe_ccall($(handler_alloc_ptr[])(C_NULL::Ptr{Cvoid},
                                                            out::Ptr{CuPtr{Cvoid}},
                                                            MiB::Csize_t,
                                                            s.handle::CUDACore.CUstream)::Cint) == 0
        @test CUDACore.@gcsafe_ccall($(handler_free_ptr[])(C_NULL::Ptr{Cvoid},
                                                           out[]::CuPtr{Cvoid}, MiB::Csize_t,
                                                           s.handle::CUDACore.CUstream)::Cint) == 0
    end

    @testset "failures" begin
        settle()
        before = live_bytes(dev)
        @test CUDA.try_pool_alloc(0, s.handle) == CU_NULL
        @test CUDA.try_pool_free(CU_NULL, 0, s.handle)
        @test CUDA.try_pool_alloc(-1, s.handle) === nothing
        @test CUDA.try_pool_alloc(typemax(Int), s.handle) === nothing
        @test call_alloc(typemax(Csize_t), s.handle)[1] == 1
        # memory that CUDA doesn't know of
        unknown = CuPtr{Cvoid}(UInt(0x1000))
        @test !CUDA.try_pool_free(unknown, 1, s.handle)
        @test live_bytes(dev) == before

        # don't attribute these handled failures to a later error
        CUDACore.discard_driver_log()
    end

    @testset "default streams" begin
        # these are the streams of the current context
        CUDACore.unchecked_cuCtxSetCurrent(context())
        for stream in (CUDACore.CUstream(C_NULL), CUDACore.CU_STREAM_LEGACY,
                       CUDACore.CU_STREAM_PER_THREAD)
            ptr = CUDA.try_pool_alloc(MiB, stream)
            @test ptr !== nothing
            @test CUDACore.device(ptr) == dev
            @test CUDA.try_pool_free(ptr, MiB, stream)
        end
    end

    @testset "streams on older drivers" begin
        # drivers before CUDA 12.8 only report a stream's context
        CUDACore.unchecked_cuCtxSetCurrent(context())
        d = CUDACore.device_pool(deviceid(dev))
        for stream in (s.handle, CUDACore.CUstream(C_NULL), CUDACore.CU_STREAM_LEGACY,
                       CUDACore.CU_STREAM_PER_THREAD)
            @test CUDACore.stream_pool_by_context(stream) === d
        end
    end

    @testset "no context made current" begin
        # as on a thread of a library that hasn't made a context current
        while current_context_handle() != C_NULL
            CUDACore.unchecked_cuCtxSetCurrent(C_NULL)
        end
        status, ptr = call_alloc(MiB, s.handle)
        @test current_context_handle() == C_NULL
        @test status == 0
        @test call_free(ptr, MiB, s.handle) == 0
        @test current_context_handle() == C_NULL
        CUDACore.unchecked_cuCtxSetCurrent(context())
    end

    @testset "no task state" begin
        ctx = context()
        results = fetch(Threads.@spawn begin
            # as on a library's worker thread, which makes the context current itself
            CUDACore.unchecked_cuCtxSetCurrent(ctx)
            status, ptr = call_alloc(MiB, s.handle)
            (status, call_free(ptr, MiB, s.handle), CUDACore.task_local_state())
        end)
        @test results == (0, 0, nothing)
    end

    @testset "graph capture" begin
        # memory allocated or freed in stream order while capturing would belong to the graph
        settle()
        live_before = live_bytes(dev)
        captured_ptr = Ref{Any}(:unset)
        graph = capture() do
            captured_ptr[] = CUDA.try_pool_alloc(MiB, stream().handle)
        end
        @test captured_ptr[] === nothing
        @test isempty(CUDA.nodes(graph))
        @test live_bytes(dev) == live_before

        mem = CUDA.try_pool_alloc(MiB, s.handle)
        freed = Ref{Any}(:unset)
        graph = capture() do
            freed[] = CUDA.try_pool_free(mem, MiB, stream().handle)
        end
        @test freed[] === false
        @test isempty(CUDA.nodes(graph))
        @test CUDA.try_pool_free(mem, MiB, s.handle)

        # the legacy stream counts as captured while a blocking stream of its context is;
        # that capture stays valid
        blocking = CuStream()
        CUDACore.cuStreamBeginCapture_v2(blocking, CUDA.STREAM_CAPTURE_MODE_RELAXED)
        legacy_ptr = CUDA.try_pool_alloc(MiB, CUDACore.CU_STREAM_LEGACY)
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
        try_roundtrip(256, stream)
        call_roundtrip(out, 256, stream)
        @test @allocated(try_roundtrip(256, stream)) == 0
        @test @allocated(call_roundtrip(out, 256, stream)) == 0
    end

    @testset "doesn't wait for the GPU" begin
        try_roundtrip(MiB, s.handle)
        while_gpu_busy() do
            ptr = CUDA.try_pool_alloc(MiB, s.handle)
            @test ptr !== nothing && CUDA.try_pool_free(ptr, MiB, s.handle)
        end
    end

    @testset "hard memory limit" begin
        # (in a fresh process, as the limit is read once)
        script = """
            using CUDA, CUDACore, Test
            MiB = 2^20
            dev = device()
            s = CuStream()
            live() = CUDACore.memory_stats(dev).live

            @test CUDA.try_pool_alloc(MiB, s.handle) === nothing     # no pool yet
            @test CUDA.pool_create() !== nothing
            base = live()
            a = CUDA.try_pool_alloc(40MiB, s.handle)
            @test a !== nothing && live() == base + 40MiB
            @test CUDA.try_pool_alloc(40MiB, s.handle) === nothing
            @test live() == base + 40MiB

            # the library's memory counts for CUDA.jl's own allocations
            @test_throws OutOfGPUMemoryError CuArray{UInt8,1,CUDA.DeviceMemory}(undef, 30MiB)
            @test CUDA.try_pool_free(a, 40MiB, s.handle)
            synchronize(s)
            @test live() == base
            CUDA.unsafe_free!(CuArray{UInt8,1,CUDA.DeviceMemory}(undef, 30MiB))
            """
        proc, out, err = julia_exec(`-e $script`, "JULIA_CUDA_HARD_MEMORY_LIMIT" => "64MiB")
        success(proc) || println(out, err)
        @test success(proc)
    end

    length(devices()) > 1 && all(CUDACore.stream_ordered, devices()) &&
    @testset "several devices" begin
        dev0 = dev
        dev1 = first(filter(!=(dev0), collect(devices())))
        s1 = device!(() -> CuStream(), dev1)
        if CUDACore.device_pool(deviceid(dev1)) === nothing
            @test CUDA.try_pool_alloc(MiB, s1.handle) === nothing     # no pool yet
        end
        @test CUDA.pool_create(dev1) !== nothing

        # as inside a library call that needs memory on dev1. CUDA.jl's driver wrappers make
        # the task's context current, so don't use them until done.
        ctx0, ctx1 = context(dev0), context(dev1)
        settle()
        CUDACore.unchecked_cuCtxSetCurrent(ctx1)
        live0, live1 = live_bytes(dev0), live_bytes(dev1)
        status1, ptr1 = call_alloc(MiB, s1.handle)
        current1 = current_context_handle()
        status2, ptr2 = call_alloc(MiB, CUDACore.CUstream(C_NULL))   # dev1's
        current2 = current_context_handle()
        delta0, delta1 = live_bytes(dev0) - live0, live_bytes(dev1) - live1
        @test current1 == current2 == ctx1.handle
        @test status1 == status2 == 0
        @test delta0 == 0 && delta1 == 2MiB

        # the stream decides the device, also with another context current
        CUDACore.unchecked_cuCtxSetCurrent(ctx0)
        status3, ptr3 = call_alloc(MiB, s1.handle)
        @test status3 == 0
        @test current_context_handle() == ctx0.handle
        @test CUDACore.device(ptr1) == CUDACore.device(ptr2) == CUDACore.device(ptr3) == dev1

        # the memory decides the device when freeing, also with another device's stream.
        # (as with `cuMemFreeAsync`, the free has to follow the allocation, which was made on
        #  dev1's default stream, which dev0's streams don't wait for)
        synchronize(ctx1)
        before0, before1 = live_bytes(dev0), live_bytes(dev1)
        @test call_free(ptr2, MiB, s.handle) == 0
        @test live_bytes(dev0) == before0 && live_bytes(dev1) == before1 - MiB
        @test current_context_handle() == ctx0.handle

        CUDACore.unchecked_cuCtxSetCurrent(ctx1)
        for ptr in (ptr1, ptr3)
            @test call_free(ptr, MiB, s1.handle) == 0
        end
        @test live_bytes(dev1) == live1
        CUDACore.unchecked_cuCtxSetCurrent(context())
    end
end
