using CUDA: HostcallException

hostcall_lookup(i::Int) = 10f0 * i
hostcall_increment(i::Int) = i + 1
hostcall_negate(i::Int) = -i
hostcall_big(t::NTuple{12,Float64}, i::Int) = ntuple(j -> Int(t[mod1(j, 12)]) + i + j, 20)
hostcall_sum_ptr(ptr::CuPtr{Int}, n::Int) = Int(sum(Array(unsafe_wrap(CuArray, ptr, n))))
hostcall_boom(i::Int) = i == 3 ? error("boom $i") : 2i
hostcall_double(x::Int) = 2.0 * x
hostcall_total(t::NTuple{16,Int}) = sum(t)

struct HostcallScale
    a::Float32
end
(s::HostcallScale)(x) = s.a * x

const hostcall_log = Int[]
const hostcall_log_lock = ReentrantLock()
hostcall_record(x::Int) = (@lock hostcall_log_lock push!(hostcall_log, x); nothing)
hostcall_record_big(t::NTuple{20,Int}) = hostcall_record(sum(t))
hostcall_async_boom(i::Int) = i == 2 ? error("async boom") : hostcall_record(i)
hostcall_deviceid(i::Int) = deviceid(device()) + i
hostcall_big_boom(i::Int) = (error("big boom"); ntuple(j -> i + j, 20))
hostcall_boom_big_args(t::NTuple{20,Int}) = error("boom with big arguments")
const hostcall_other_context = Ref{CuContext}()
const hostcall_contexts = CuContext[]
# the first lane switches contexts, the others record the context they are called in
hostcall_context(i::Int) =
    (i == 1 ? context!(hostcall_other_context[]) : push!(hostcall_contexts, context()); nothing)
const hostcall_gate = Base.Event()
hostcall_gated(i::Int) = (wait(hostcall_gate); hostcall_record(i))
const hostcall_compiling = Base.Event()
hostcall_fresh_kernel() = nothing
hostcall_other_fresh_kernel() = nothing
hostcall_compile(::Int) = (notify(hostcall_compiling); @cuda hostcall_fresh_kernel(); nothing)

@testset "blocking calls" begin
    function lookup(out)
        i = Int(threadIdx().x)
        out[i] = @hostcall(hostcall_lookup(i)::Float32) + 1f0
        return
    end
    out = CUDA.zeros(Float32, 64)
    @cuda threads=64 lookup(out)
    @test Array(out) == 10f0 .* (1:64) .+ 1

    # partial warps, several blocks
    function lookup_global(out)
        i = Int((blockIdx().x - 1) * blockDim().x + threadIdx().x)
        out[i] = @hostcall(hostcall_lookup(i)::Float32) + 1f0
        return
    end
    out = CUDA.zeros(Float32, 60)
    @cuda threads=20 blocks=3 lookup_global(out)
    @test Array(out) == 10f0 .* (1:60) .+ 1

    # the kernel keeps making progress while the thread that launched it is blocked in the
    # driver
    out = CUDA.zeros(Float32, 64)
    @cuda threads=64 lookup(out)
    synchronize(; blocking=true)
    @test Array(out) == 10f0 .* (1:64) .+ 1

    # many warps contending for ports
    function increment(out)
        i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
        out[i] = @hostcall hostcall_increment(Int(i))::Int
        return
    end
    out = CUDA.zeros(Int, 256 * 64)
    @cuda threads=256 blocks=64 increment(out)
    @test Array(out) == (1:256*64) .+ 1

    # divergent call sites within a warp
    function divergent(out)
        i = Int(threadIdx().x)
        out[i] = isodd(i) ? @hostcall(hostcall_increment(i)::Int) :
                            @hostcall(hostcall_negate(i)::Int)
        return
    end
    out = CUDA.zeros(Int, 32)
    @cuda threads=32 divergent(out)
    @test Array(out) == [isodd(i) ? i + 1 : -i for i in 1:32]

    # arguments and results larger than a packet
    function big(out)
        i = Int(threadIdx().x)
        t = ntuple(j -> Float64(i * j), Val(12))
        r = @hostcall hostcall_big(t, i)::NTuple{20,Int}
        s = 0
        for j in 1:20
            s += r[j]
        end
        out[i] = s
        return
    end
    out = CUDA.zeros(Int, 40)
    @cuda threads=40 big(out)
    @test Array(out) == [sum(ntuple(j -> i * mod1(j, 12) + i + j, 20)) for i in 1:40]

    # device pointers arrive as `CuPtr`, and the handler can use them
    function pointer_kernel(out, arr)
        out[1] = @hostcall hostcall_sum_ptr(pointer(arr), length(arr))::Int
        return
    end
    arr = CuArray(1:10)
    out = CUDA.zeros(Int, 1)
    @cuda pointer_kernel(out, arr)
    @test Array(out)[1] == 55
end

# wait for a flag, giving up after a while. returns whether it was set.
function hostcall_wait_flag(ptr, cycles)
    t0 = clock(UInt64)
    while unsafe_load(ptr, :monotonic) == 0
        clock(UInt64) - t0 >= cycles && return false
    end
    return true
end

@testset "slow transfers" begin
    # while a thread is sending a value that takes several packets, the calls of others are
    # serviced. the first warp only sends its second packet once the second warp, which
    # waits for the first packet to have been received, has made a call.
    function kernel(out, flags, cycles, slow)
        received, called = reinterpret.(Ptr{Int32}, (pointer(flags, 1), pointer(flags, 2)))
        if threadIdx().x == 1
            if !slow    # (also makes the target known)
                out[1] = @hostcall hostcall_total(ntuple(Returns(1), Val(16)))::Int
                return
            end
            K = CUDACore.hostcall_key(hostcall_total, Int, Tuple{NTuple{16,Int}})
            client = unsafe_load(CUDACore.kernel_state().hostcall)
            half(pkt) = unsafe_store!(reinterpret(Core.LLVMPtr{NTuple{8,Int},AS.Global}, pkt),
                                      ntuple(Returns(1), Val(8)))
            port = CUDACore.hostcall_open(client, CUDACore.hostcall_target_id(K))
            port, _ = CUDACore.hostcall_send!(half, port)
            port, _ = CUDACore.hostcall_recv!(Returns(nothing), port)
            unsafe_store!(received, Int32(1), :monotonic)
            out[2] = hostcall_wait_flag(called, cycles)
            port, _ = CUDACore.hostcall_send!(half, port)
            result = Ref{Int}()
            port, _ = CUDACore.hostcall_recv_value!(result, port)
            CUDACore.hostcall_close!(port)
            out[1] = result[]
        elseif threadIdx().x == 33 && slow
            out[3] = hostcall_wait_flag(received, cycles)
            @hostcall hostcall_increment(1)::Int
            unsafe_store!(called, Int32(1), :monotonic)
        end
        return
    end
    for slow in (false, true)
        out = CUDA.zeros(Int, 3)
        @cuda threads=64 kernel(out, CUDA.zeros(Int32, 2), gate_timeout() ÷ 60, slow)
        @test Array(out) == [16, slow, slow]
    end
end

@testset "asynchronous calls" begin
    # complete when synchronize() returns
    empty!(hostcall_log)
    function record()
        @hostcall async=true hostcall_record(Int(threadIdx().x))
        return
    end
    @cuda threads=32 blocks=4 record()
    synchronize()
    @test sort(hostcall_log) == sort(repeat(1:32, 4))

    # the calls of a thread are handled in the order it made them
    empty!(hostcall_log)
    function sequence()
        t = Int((blockIdx().x - 1) * blockDim().x + threadIdx().x)
        for j in 1:8
            @hostcall async=true hostcall_record(100t + j)
        end
        return
    end
    @cuda threads=256 blocks=8 sequence()
    synchronize()
    @test length(hostcall_log) == 256 * 8 * 8
    @test all(1:256*8) do t
        calls = filter(x -> x ÷ 100 == t, hostcall_log)
        calls == 100t .+ (1:8)
    end

    # arguments larger than a packet
    empty!(hostcall_log)
    function record_big()
        @hostcall async=true hostcall_record_big(ntuple(j -> j, Val(20)))
        return
    end
    @cuda threads=4 record_big()
    synchronize()
    @test hostcall_log == fill(sum(1:20), 4)

    # unlike blocking handlers, asynchronous ones may print and synchronize
    function printer()
        @hostcall async=true println(Int(threadIdx().x))
        @hostcall async=true synchronize()
        return
    end
    _, output = @grab_output begin
        @cuda threads=2 printer()
        synchronize()
    end
    @test sort(split(output)) == ["1", "2"]

    # every handler runs in the kernel's context, even if a previous one switched
    # (creating a context makes it the current one)
    hostcall_other_context[] = CuContext(device())
    CUDACore.activate(context())
    function switcher()
        # (both lanes call through one port, so the calls are handled together)
        @hostcall async=true hostcall_context(Int(threadIdx().x))
        return
    end
    @cuda threads=2 switcher()
    synchronize()
    @test hostcall_contexts == [context()]
    # the caller's context is restored, also after a handler that ran last switched it
    function switcher_last()
        @hostcall async=true hostcall_context(1)
        return
    end
    ctx = context()
    @cuda threads=1 switcher_last()
    synchronize()
    @test context() == ctx
    @test CUDACore.current_context() == ctx
    # ... as well as its stream
    s = CuStream()
    stream!(s) do
        @cuda threads=1 switcher_last()
        synchronize()
        @test stream() === s
    end
    # the same goes for blocking calls
    empty!(hostcall_contexts)
    function switcher_blocking()
        @hostcall hostcall_context(Int(threadIdx().x))::Nothing
        return
    end
    @cuda threads=2 switcher_blocking()
    synchronize()
    @test hostcall_contexts == [context()]
    CUDACore.unsafe_destroy!(hostcall_other_context[])

    # handlers may compile kernels, so linking one (loading a module synchronizes the
    # device) doesn't wait for them
    function compiling()
        @hostcall async=true hostcall_compile(1)
        return
    end
    @lock CUDACore.cufunction_lock begin
        @cuda compiling()
        wait(hostcall_compiling)
        @cuda hostcall_other_fresh_kernel()
    end
    synchronize()

    # neither do copies, which only wait for the data
    empty!(hostcall_log)
    function waiting(out)
        @hostcall async=true hostcall_gated(1)
        out[1] = 1
        return
    end
    out = CUDA.zeros(Int, 1)
    @cuda waiting(out)
    @test Array(out) == [1]
    @test isempty(hostcall_log)
    notify(hostcall_gate)
    synchronize()
    @test hostcall_log == [1]
end

# handler and kernel for the redefinition testset below: they must be globals, both for the
# redefinition to be a plain method replacement (redefining a local boxes the binding, which
# the kernel would then capture) and so the kernel need not be recompiled
hostcall_redef(x::Int) = x + 1
function hostcall_redef_kernel(out)
    out[1] = @hostcall hostcall_redef(1)::Int
    return
end

@testset "targets" begin
    # functors and closures are shipped along with the arguments
    function kernel(out)
        i = Int(threadIdx().x)
        a = @hostcall hostcall_double(i)::Float64
        b = @hostcall HostcallScale(3f0)(i)::Float32
        offset = 10
        c = @hostcall (x -> x + offset)(i)::Int
        out[i] = a + b + c
        return
    end
    out = CUDA.zeros(Float64, 32)
    @cuda threads=32 kernel(out)
    @test Array(out) == [2i + 3i + i + 10 for i in 1:32]

    # handlers are called in the latest world, like `invokelatest`: redefining one takes
    # effect without recompiling the kernel
    out = CUDA.zeros(Int, 1)
    @cuda hostcall_redef_kernel(out)
    @test Array(out)[1] == 2
    @eval hostcall_redef(x::Int) = x + 41
    @cuda hostcall_redef_kernel(out)
    @test Array(out)[1] == 42
end

@testset "errors" begin
    # an error in a blocking handler stops the threads that made the call together, and is
    # thrown when synchronizing
    function double(out)
        i = Int(threadIdx().x)
        out[i] = @hostcall hostcall_boom(i)::Int
        return
    end
    out = CUDA.zeros(Int, 8)
    @cuda threads=8 double(out)
    err = try
        synchronize()
        nothing
    catch err
        err
    end
    @test err isa HostcallException
    @test err.error isa ErrorException && err.error.msg == "boom 3"
    @test occursin("boom 3", sprint(showerror, err))
    @test err.device == device()
    @test all(iszero, Array(out))
    # the exception has been consumed
    synchronize()

    # also when values span several packets
    function big_boom(out)
        r = @hostcall hostcall_big_boom(1)::NTuple{20,Int}
        out[1] = r[1]
        return
    end
    out = CUDA.zeros(Int, 1)
    @cuda threads=1 big_boom(out)
    @test_throws HostcallException synchronize()
    @test Array(out) == [0]
    function boom_big_args()
        @hostcall hostcall_boom_big_args(ntuple(j -> j, Val(20)))::Nothing
        return
    end
    @cuda threads=1 boom_big_args()
    @test_throws HostcallException synchronize()

    # the caller of an asynchronous one carries on
    empty!(hostcall_log)
    function async_boom()
        @hostcall async=true hostcall_async_boom(Int(threadIdx().x))
        return
    end
    @cuda threads=3 async_boom()
    @test_throws HostcallException synchronize()
    @test sort(hostcall_log) == [1, 3]
    synchronize()

    # copies report the failure of a blocking call, as their data is likely incomplete
    out = CUDA.zeros(Int, 8)
    @cuda threads=8 double(out)
    @test_throws HostcallException Array(out)

    # when a kernel throws, the calls it made are handled before that is reported
    empty!(hostcall_log)
    function call_and_throw()
        @hostcall async=true hostcall_record(1)
        error()
        return
    end
    @cuda call_and_throw()
    @test_throws CUDACore.KernelException synchronize()
    @test hostcall_log == [1]
end

@testset "process layouts" begin
    # the server thread doesn't depend on Julia's thread pools: calls keep being serviced
    # while the main thread is blocked in the driver, even without other Julia threads
    script = """
        using CUDA, Test

        # when hostcalls are first used while capturing a graph, calls are still handled in
        # the background afterwards
        const handled = Ref(false)
        handle(::Int) = (handled[] = true; nothing)
        captured() = (@hostcall async=true handle(1); nothing)
        graph = CUDA.capture() do
            @cuda captured()
        end
        CUDA.launch(CUDA.instantiate(graph))
        @test timedwait(() -> handled[], 10) === :ok

        lookup_value(i::Int) = Float32(i)
        function lookup(out)
            i = Int(threadIdx().x)
            out[i] = @hostcall(lookup_value(i)::Float32) + 1f0
            return
        end
        out = CUDA.zeros(Float32, 64)
        @cuda threads=64 lookup(out)
        synchronize(; blocking=true)
        @test Array(out) == Float32.(2:65)

        # printing an array holds the lock of stdout, which this handler needs too, while
        # copying the array to the host
        progress(i) = println("progress ", i)
        function printer(out)
            for i in 1:20
                @hostcall async=true progress(i)
            end
            return
        end
        @cuda threads=64 printer(out)
        println("out = ", out)
        println("OK")

        # the output of a kernel isn't lost when exiting without synchronizing
        @cuda threads=64 printer(out)
        Array(out)
    """
    # (Julia 1.10 and 1.11 reject an explicit zero for the interactive pool, although `-t 1`
    # produces the same layout)
    for threads in (VERSION >= v"1.12" ? "1,0" : "1", "2,1")
        proc, out, err = julia_exec(`-t $threads -e $script`)
        success(proc) || @error "hostcall subprocess failed" threads stdout=out stderr=err
        @test success(proc)
        @test occursin("OK", out)
        @test count("progress", out) == 2 * 64 * 20
    end
end

# the server thread is gone by the time Julia suspends its threads at exit. on Windows, a
# thread that is still exiting then gets suspended while holding the loader lock, and the
# process never finishes exiting. (elsewhere, the other subprocesses cover exiting.)
Sys.iswindows() && @testset "process exit" begin
    # it is a race, which output to pipes makes harder to lose (exiting takes longer), so
    # the result is reported through the exit code
    script = """
        using CUDA
        identity_value(x::Int) = x
        kernel(out) = (out[1] = @hostcall(identity_value(42)::Int); nothing)
        out = CUDA.zeros(Int, 1)
        @cuda kernel(out)
        synchronize()
        exit(Array(out)[1] == 42 ? 0 : 1)
    """
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $script`
    for _ in 1:5
        proc = run(pipeline(cmd; stdin=devnull, stdout=devnull, stderr=devnull); wait=false)
        exited = timedwait(() -> process_exited(proc), 300) === :ok
        exited || kill(proc)
        wait(proc)
        @test exited
        @test success(proc)
        exited || break
    end
end

if length(devices()) > 1
@testset "multiple devices" begin
    # concurrent calls from kernels on every device: the server interleaves contexts, and
    # calls the handlers in the context of the calling kernel
    function tagged(out)
        i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
        out[i] = @hostcall hostcall_deviceid(Int(i))::Int
        return
    end
    outs = Dict(dev => device!(dev) do
                    out = CUDA.zeros(Int, 256 * 16)
                    @cuda threads=256 blocks=16 tagged(out)
                    out
                end for dev in devices())
    for dev in devices()
        device!(dev) do
            @test Array(outs[dev]) == (1:256*16) .+ deviceid(dev)
        end
    end
end
end

@testset "graph capture" begin
    # replayed graphs don't launch through CUDA.jl, so their calls are serviced by the
    # server's heartbeat
    function kernel(out)
        i = Int(threadIdx().x)
        out[i] = @hostcall hostcall_double(i)::Float64
        return
    end
    out = CUDA.zeros(Float64, 32)
    graph = CUDA.capture() do
        @cuda threads=32 kernel(out)
    end
    exec = CUDA.instantiate(graph)
    for i in 1:3
        out .= 0
        # give the server time to back off from polling
        sleep(0.5)
        CUDA.launch(exec)
        @test Array(out) == 2.0 .* (1:32)
    end
end

@testset "dynamic parallelism" begin
    # a kernel whose only call is in the kernel it launches
    function child(out)
        i = Int(threadIdx().x)
        out[i] = @hostcall hostcall_increment(i)::Int
        return
    end
    function parent(out)
        @cuda dynamic=true threads=32 child(out)
        return
    end
    out = CUDA.zeros(Int, 32)
    @cuda parent(out)
    @test Array(out) == (1:32) .+ 1
end

# drivers older than CUDA 12 have no context identifiers, so a new context can be mistaken
# for a destroyed one whose handle it reuses
CUDA.driver_version() >= v"12" && @testset "context destruction" begin
    # the area of a context is released with it, and created again for the next one
    script = """
        using CUDA, CUDACore, Test
        increment(x::Int) = x + 1
        function kernel(out)
            out[1] = @hostcall increment(41)::Int
            return
        end
        function run()
            out = CUDA.zeros(Int, 1)
            @cuda kernel(out)
            Array(out)[1]
        end
        # a context of our own
        for _ in 1:2
            ctx = CuContext(device())
            context!(ctx) do
                @test run() == 42
            end
            CUDACore.unsafe_destroy!(ctx)
        end
        # destroyed while a call is still being made
        slow(x::Int) = (Libc.systemsleep(0.5); x)
        function slow_kernel(out)
            out[1] = @hostcall slow(1)::Int
            return
        end
        ctx = CuContext(device())
        context!(ctx) do
            @cuda slow_kernel(CUDA.zeros(Int, 1))
        end
        CUDACore.unsafe_destroy!(ctx)
        context!(CuContext(device())) do
            @test run() == 42
        end
        # handlers can't destroy contexts whose kernels make hostcalls
        other = CuContext(device())
        context!(other) do
            @test run() == 42
        end
        destroy(::Int) = (CUDACore.unsafe_destroy!(other); nothing)
        function destroying_kernel()
            @hostcall async=true destroy(1)
            return
        end
        @cuda destroying_kernel()
        @test_throws CUDACore.HostcallException synchronize()
        CUDACore.unsafe_destroy!(other)
        println("OK")
    """
    proc, out, err = julia_exec(`-e $script`)
    success(proc) || @error "context destruction subprocess failed" stdout=out stderr=err
    @test success(proc)
    @test occursin("OK", out)
end

@testset "precompiled kernels" begin
    # a kernel compiled during package precompilation carries its hostcall targets along
    # with the cached image, so calling it in a fresh session works without recompilation
    mktempdir() do dir
        pkgdir = joinpath(dir, "HostcallPrecompTest")
        mkpath(joinpath(pkgdir, "src"))
        write(joinpath(pkgdir, "src", "HostcallPrecompTest.jl"), """
            module HostcallPrecompTest
            using CUDA
            triple(x::Int) = 3.0 * x
            const calls = Threads.Atomic{Int}(0)
            count(x::Int) = (Threads.atomic_add!(calls, x); nothing)
            function kernel(out)
                i = Int(threadIdx().x)
                out[i] = @hostcall triple(i)::Float64
                @hostcall async=true count(i)
                println($(VERSION >= v"1.11" ? "\"thread \"" : ":thread, ' '"), i)
                return
            end
            const TT = Tuple{CuDeviceVector{Float64,CUDA.AS.Global}}
            function run()
                out = CUDA.zeros(Float64, 4)
                @cuda threads=4 kernel(out)
                synchronize()
                return Array(out), calls[]
            end
            if ccall(:jl_generating_output, Cint, ()) != 0 && CUDA.functional()
                # compile (but don't launch) the kernel during precompilation
                cufunction(kernel, TT)
            end
            end
            """)
        # append to the load path: Julia only looks for preferences in the workspace root of the
        # first entry. without them, the subprocess would overwrite the CUDACore package image
        # that other test workers load
        script = """
            push!(LOAD_PATH, $(repr(dir)))
            using CUDA, HostcallPrecompTest
            using CUDACore: GPUCompiler, methodinstance, CompilerJob, compiler_config
            # the image, with its hostcall targets, must come from the package image
            job = CompilerJob(methodinstance(typeof(HostcallPrecompTest.kernel), HostcallPrecompTest.TT),
                              compiler_config(device()))
            res = GPUCompiler.cached_results(CUDACore.CUDACompilerResults, job)
            println("cached: ", res !== nothing && res.image !== nothing &&
                                length(res.hostcall_targets) == 3)
            println("result: ", HostcallPrecompTest.run())
        """
        # (loading the package precompiles it in another process, so the kernel comes from
        # the package image)
        proc, out, err = julia_exec(`-e $script`)
        success(proc) || @error "precompiled hostcall subprocess failed" stdout=out stderr=err
        @test success(proc)
        # GPUCompiler's package-image cache is only available on Julia 1.11+.
        VERSION >= v"1.11" && @test occursin("cached: true", out)
        @test occursin("result: ([3.0, 6.0, 9.0, 12.0], 10)", out)
        # String constants are known to the host again once the cached kernel is linked
        @test all(i -> occursin("thread $i\n", out), 1:4)
    end
end
