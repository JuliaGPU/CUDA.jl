# kernels compiled while `juliac --trim` builds a program, without building one: compile and
# load them like GPUCompiler does then
using CUDACore: GPUCompiler

function prebuilt_kernel(f, args...; kwargs...)
    tt = Tuple{map(x -> typeof(cudaconvert(x)), args)...}
    kw = values(kwargs)
    images = GPUCompiler.prebuild(CUDACore.KernelLinker{typeof(kw)}, typeof(f), tt,
                                  Tuple{CuContext,typeof(kw)})
    return images, function (; kwargs...)
        linked = GPUCompiler.load_prebuilt(images, (context(), values(kwargs)))
        CUDACore.HostKernel{typeof(f),tt}(f, linked.fun, linked.state, linked.param_spill)
    end
end

function increment(a)
    i = threadIdx().x
    i <= length(a) && @inbounds a[i] += 1f0
    return
end

@testset "launch" begin
    a = CUDA.zeros(Float32, 16)
    images, load = prebuilt_kernel(increment, a)
    @test length(images) == 1
    load()(a; threads=16)
    @test Array(a) == ones(Float32, 16)

    _, load = prebuilt_kernel(() -> nothing)
    load()()
end

@testset "options" begin
    a = CUDA.zeros(Float32, 16)
    images, load = prebuilt_kernel(increment, a; name=nothing, always_inline=false,
                                   fastmath=false, rdc=false, maxthreads=1)
    @test length(images) == 4

    # the values aren't known when compiling the kernel
    for maxthreads in (8, 16), fastmath in (false, true)
        kernel = load(; always_inline=true, fastmath, rdc=false, maxthreads)
        @test CUDA.maxthreads(kernel) == maxthreads
        kernel(a; threads=8)
        @test load(; always_inline=true, fastmath, rdc=false, maxthreads).fun === kernel.fun
    end
    @test Array(a) == [fill(4f0, 8); zeros(Float32, 8)]
    @test CUDA.maxthreads(load(; maxthreads=nothing)) > 16
    load(; minthreads=8, maxregs=32, blocks_per_sm=2)(a; threads=8)

    _, load = prebuilt_kernel(increment, a; maxthreads=(8, 4))
    @test CUDA.maxthreads(load(; maxthreads=(8, 4))) == 32

    @test_throws "relocatable device code" load(; rdc=true)
    @test_throws "`maxthreds::Nothing`" prebuilt_kernel(increment, a; maxthreds=nothing)
    @test_throws "`name::String`" prebuilt_kernel(increment, a; name="increment")
    @test_throws "`debug_level::Int64`" prebuilt_kernel(increment, a; debug_level=2)
end

@testset "spilled parameters" begin
    a = CUDA.zeros(Float64, 1)
    values = ntuple(Float64, 700)       # over 4 KiB
    _, load = prebuilt_kernel((a, values) -> (a[1] = values[end]; nothing), a, values)
    load()(a, values)
    @test Array(a) == [700]
end

if !sanitize
@testset "exceptions" begin
    a = CUDA.zeros(Float32, 1)
    _, load = prebuilt_kernel(a -> (a[2] = 1; nothing), a)
    load()(a)
    @test_throws "Out-of-bounds array access" synchronize()
end
end

@testset "unsupported kernels" begin
    @test_throws "host functions" prebuilt_kernel(() -> (@hostcall println()::Nothing; nothing))
end
