# kernels compiled while `juliac --trim` builds a program, without building one: compile and
# load them like GPUCompiler does then
using CUDACore: GPUCompiler

function prebuilt_kernel(f, args...; kwargs...)
    tt = Tuple{map(x -> typeof(cudaconvert(x)), args)...}
    kw = values(kwargs)
    variants = GPUCompiler.prebuild(CUDACore.KernelLinker{typeof(kw)}, typeof(f), tt,
                                    Tuple{CuContext,typeof(kw)})
    return variants, function (; kwargs...)
        linked = GPUCompiler.load_prebuilt(variants, (context(), values(kwargs)))
        CUDACore.HostKernel{typeof(f),tt}(f, linked.fun, linked.state, linked.param_spill)
    end
end

function increment(a)
    i = threadIdx().x
    i <= length(a) && @inbounds a[i] += 1f0
    return
end

if CUDACore.default_codegen !== :nvptx || !isempty(CUDACore.default_ptxas_flags)
    # Non-default `codegen` (e.g. the NVVM CI job) and `ptxas_flags` preferences aren't
    # supported when prebuilding trimmed kernels; verify the public `prebuild` rejects them.
    @testset "unsupported preferences" begin
        a = CUDA.zeros(Float32, 16)
        expected = CUDACore.default_codegen !== :nvptx ? "`codegen` preference" :
                                                         "`ptxas_flags` preference"
        @test_throws expected prebuilt_kernel(increment, a)
    end
else

@testset "launch" begin
    a = CUDA.zeros(Float32, 16)
    variants, load = prebuilt_kernel(increment, a)
    @test GPUCompiler.prebuilt_type(CUDACore.KernelLinker{typeof((;))}) == Vector{CUDACore.PrebuiltKernel}
    @test length(variants) == 1
    load()(a; threads=16)
    @test Array(a) == ones(Float32, 16)

    # no arguments
    _, load = prebuilt_kernel(() -> nothing)
    load()()
end

@testset "variants" begin
    # every value of these options is compiled
    a = CUDA.zeros(Float32, 16)
    variants, load = prebuilt_kernel(increment, a; name=nothing, always_inline=false,
                                     fastmath=false, rdc=false)
    options = [(; always_inline, fastmath) for always_inline in (false, true)
                                           for fastmath in (false, true)]
    @test [(; v.always_inline, v.fastmath) for v in variants] == options
    kernels = map(options) do kw
        kernel = load(; kw..., rdc=false)
        kernel(a; threads=16)
        @test load(; kw..., rdc=false).fun === kernel.fun
        kernel
    end
    @test Array(a) == fill(4f0, 16)

    # variants with the same code share it, but are loaded separately
    @test all(v.ptx === w.ptx for v in variants, w in variants if v.ptx == w.ptx)
    @test allunique(kernel.fun.mod for kernel in kernels)
end

@testset "directives" begin
    # the values aren't known when compiling the kernel
    a = CUDA.zeros(Float32, 16)
    variants, load = prebuilt_kernel(increment, a; maxthreads=1)
    @test length(variants) == 1
    kernels = map((8, 16)) do maxthreads
        kernel = load(; maxthreads)
        @test CUDA.maxthreads(kernel) == maxthreads
        @test load(; maxthreads).fun === kernel.fun
        kernel
    end
    @test kernels[1].fun.mod != kernels[2].fun.mod
    @test CUDA.maxthreads(load(; maxthreads=(8, Int32(4)))) == 32
    @test CUDA.maxthreads(load(; maxthreads=nothing)) > 32

    kernel = load(; minthreads=8, maxregs=32, blocks_per_sm=2)
    @test CUDA.registers(kernel) <= 32
    kernel(a; threads=8)
    @test Array(a) == [ones(Float32, 8); zeros(Float32, 8)]
    @test_throws CuError kernel(a; threads=4)
end

@testset "unsupported options" begin
    a = CUDA.zeros(Float32, 16)
    _, load = prebuilt_kernel(increment, a)
    @test_throws "relocatable device code" load(; rdc=true)
    @test_throws "`maxthreds::Nothing`" prebuilt_kernel(increment, a; maxthreds=nothing)
    @test_throws "`name::String`" prebuilt_kernel(increment, a; name="increment")
    @test_throws "`debug_level::Int64`" prebuilt_kernel(increment, a; debug_level=2)
    @test_throws "`maxthreads::NTuple{4, Int64}`" prebuilt_kernel(increment, a; maxthreads=(2,2,2,2))
    @test_throws "`maxthreads::Tuple{}`" prebuilt_kernel(increment, a; maxthreads=())
    @test_throws "`maxregs::Tuple{Int64}`" prebuilt_kernel(increment, a; maxregs=(1,))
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

# (prebuilding refuses the kernel before it would need the library's code)
struct PrebuiltLibrary <: CUDA.DeviceLibrary end

@testset "unsupported kernels" begin
    @test_throws "host functions" prebuilt_kernel(() -> (@hostcall println()::Nothing; nothing))
    a = CUDA.zeros(Float32, 1)
    @test_throws "`@devicecall`" prebuilt_kernel(a) do a
        @inbounds a[1] = CUDA.@devicecall PrebuiltLibrary().square(a[1]::Float32)::Float32
        return
    end
end

@testset "target and preferences" begin
    @test CUDACore.prebuilt_target() == (; arch=CUDACore.sm"75", ptx=v"8.0", codegen=:nvptx)
    @test CUDACore.check_prebuilt_preferences(:nvptx, ()) === nothing
    @test_throws "`codegen` preference" CUDACore.check_prebuilt_preferences(:nvvm, ())
    @test_throws "`ptxas_flags` preference" CUDACore.check_prebuilt_preferences(:nvptx, ("--fmad=false",))

    # real `LocalPreferences.toml` lookup through `GPUCompiler.prebuild`
    a = CUDA.zeros(Float32, 1)
    mktempdir() do dir
        write(joinpath(dir, "Project.toml"),
              "[deps]\nCUDACore = \"bd0ed864-bdfe-4181-a5ed-ce625a5fdea2\"\n")
        pushfirst!(LOAD_PATH, dir)
        try
            write(joinpath(dir, "LocalPreferences.toml"),
                  "[CUDACore]\nprebuilt_arch = \"sm_80\"\nprebuilt_ptx = \"8.1\"\n")
            variants, _ = prebuilt_kernel(increment, a)
            ptx = String(copy(only(variants).ptx))
            @test contains(ptx, ".version 8.1")
            @test contains(ptx, ".target sm_80")

            write(joinpath(dir, "LocalPreferences.toml"),
                  "[CUDACore]\nprebuilt_arch = 80\n")
            @test_throws ArgumentError prebuilt_kernel(increment, a)

            write(joinpath(dir, "LocalPreferences.toml"),
                  "[CUDACore]\nprebuilt_ptx = 8.0\n")
            @test_throws ArgumentError prebuilt_kernel(increment, a)
        finally
            popfirst!(LOAD_PATH)
        end
    end
end

end
