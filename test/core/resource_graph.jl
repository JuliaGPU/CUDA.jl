@testset "array finalizers and graph leases" begin
    for graph_first in (false, true)
        a = CUDA.ones(Int, 4)
        output = similar(a)
        work = (a, output) -> (a .+= 1; copyto!(output, a); nothing)
        work(a, output) # compile before capture
        data = a.data
        graph = capture(() -> work(a, output))
        exec = instantiate(graph)
        finalize(graph_first ? graph : a)
        CUDA.reclaim()
        exec()
        @test Array(output) == fill(3, 4)
        finalize(graph_first ? a : graph)
        CUDA.reclaim()
        @test data.freed
        exec()
        @test Array(output) == fill(4, 4)
        finalize(exec)
        CUDA.reclaim()
        CUDA.unsafe_free!(output)
    end

    a = CUDA.ones(Int, 4)
    output = similar(a)
    work = (a, output) -> (a .+= 1; copyto!(output, a); nothing)
    work(a, output)
    data = a.data
    graph = capture() do
        work(a, output)
        finalize(a)
        GC.gc(true)
        CUDACore.drain_retired()
        @test !data.freed
    end
    CUDA.reclaim()
    @test data.freed
    exec = instantiate(graph)
    finalize(graph)
    CUDA.reclaim()
    exec()
    @test Array(output) == fill(3, 4)
    finalize(exec)
    CUDA.reclaim()
    CUDA.unsafe_free!(output)
end

# (in a subprocess, as this needs multiple threads)
@testset "leases that end while memory is freed" begin
    # one thread destroys a graph, while another one captures a graph that uses the same
    # memory and frees it. the memory may only be released when that second graph is gone.
    script = """
        using CUDA
        using CUDACore: Managed, lease!, unlease!, release

        function check(mem, stream)
            managed = Managed(mem; stream)
            released = Threads.Atomic{Int}(0)
            ready = Threads.Atomic{Int}(0)
            function rendezvous()
                Threads.atomic_add!(ready, 1)
                while ready[] < 2
                    GC.safepoint()
                end
                for _ in 1:rand(0:20)
                    ccall(:jl_cpu_pause, Cvoid, ())
                end
            end

            lease!(managed)
            other = Threads.@spawn (rendezvous(); unlease!(managed))
            rendezvous()
            lease!(managed)
            release(_ -> Threads.atomic_add!(released, 1), managed)
            wait(other)
            early = released[]
            unlease!(managed)
            return early == 0 && released[] == 1
        end

        a = CuArray{Int}(undef, 1)
        failures = count(_ -> !check(a.data[].mem, stream()), 1:200_000)
        println("failures: ", failures)
    """
    proc, out, err = julia_exec(`-t 2 -e $script`)
    success(proc) || println(err)
    @test success(proc)
    @test out == "failures: 0\n"
end
