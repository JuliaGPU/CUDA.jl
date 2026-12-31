# linking device libraries needs nvJitLink, which isn't found in local toolkits
if isdefined(CUDACore.CUDA_Compiler, :libnvJitLink)

# GPUCompiler's NVVM back-end requires libNVVM from CUDA 13.5
codegens = CUDACore.compiler_version() >= v"13.5" ? (:nvptx, :nvvm) : (:nvptx,)

const library_ptx = """
    .version 8.0
    .target sm_75
    .address_size 64

    .visible .func (.param .b32 ret) square(.param .b32 x)
    {
        .reg .f32 %f<3>;
        ld.param.f32 %f1, [x];
        mul.f32 %f2, %f1, %f1;
        st.param.f32 [ret], %f2;
        ret;
    }

    // *p *= *f
    .visible .func scale(.param .b64 p, .param .b64 f)
    {
        .reg .b64 %rd<3>;
        .reg .f32 %f<4>;
        ld.param.u64 %rd1, [p];
        ld.param.u64 %rd2, [f];
        ld.f32 %f1, [%rd1];
        ld.f32 %f2, [%rd2];
        mul.f32 %f3, %f1, %f2;
        st.f32 [%rd1], %f3;
        ret;
    }
    """

struct PTXLibrary <: CUDA.DeviceLibrary end
CUDA.device_code(::PTXLibrary, arch) = CUDA.DeviceCode(:ptx, library_ptx)

@testset "PTX ($codegen)" for codegen in codegens
    function kernel(y, x)
        i = threadIdx().x
        @inbounds y[i] = CUDA.@devicecall PTXLibrary().square(x[i]::Float32)::Float32
        return
    end
    x = CUDA.rand(Float32, 32)
    y = similar(x)
    @cuda threads=32 codegen kernel(y, x)
    @test Array(y) ≈ Array(x).^2

    # arguments: pointers to shared memory, and a value by reference
    function scale_kernel(y, x, f)
        i = threadIdx().x
        shared = CuStaticSharedArray(Float32, 32)
        @inbounds shared[i] = x[i]
        CUDA.@devicecall PTXLibrary().scale(pointer(shared, i)::Ptr{Float32},
                                            f::Ref{Float32})::Cvoid
        @inbounds y[i] = shared[i]
        return
    end
    @cuda threads=32 codegen scale_kernel(y, x, 3f0)
    @test Array(y) ≈ 3 .* Array(x)

    # a device array, as a pointer to its first element
    function array_kernel(y, f)
        CUDA.@devicecall PTXLibrary().scale(y::Ptr{Float32}, f::Ref{Float32})::Cvoid
        return
    end
    y = CUDA.ones(Float32, 2)
    @cuda codegen array_kernel(y, 2f0)
    @test Array(y) == [2f0, 1f0]
end

if :nvvm in codegens
    # LTO-IR from libNVVM, compiled from a Julia function
    cube(x::Float32) = x * x * x
    const cube_ltoir = let
        (; GPUCompiler) = CUDACore
        config = CUDACore.compiler_config(device(); kernel=false, name="cube", codegen=:nvvm)
        job = GPUCompiler.CompilerJob(GPUCompiler.methodinstance(typeof(cube), Tuple{Float32}),
                                      config)
        GPUCompiler.compile((obj, meta) -> obj, :obj, job)
    end
    struct LTOLibrary <: CUDA.DeviceLibrary end
    CUDA.device_code(::LTOLibrary, arch) = CUDA.DeviceCode(:ltoir, cube_ltoir)

    @testset "LTO-IR ($codegen)" for codegen in codegens
        function kernel(y, x)
            i = threadIdx().x
            @inbounds y[i] = CUDA.@devicecall LTOLibrary().cube(x[i]::Float32)::Float32
            return
        end
        x = CUDA.rand(Float32, 32)
        y = similar(x)
        @cuda threads=32 codegen kernel(y, x)
        @test Array(y) ≈ Array(x).^3

        # libNVVM optimizes the kernel together with the library, inlining its function
        if can_use_cupti()
            sass = sprint(io -> CUDA.code_sass(io, kernel, Tuple{typeof(cudaconvert(y)),
                                                                 typeof(cudaconvert(x))};
                                               codegen))
            @test occursin(r"\bCALL\b.*\bcube\b", sass) == (codegen === :nvptx)
        end
    end

    # linking can remove the only use of a variable that is patched when loading the kernel
    ignore_second(x::Float32, ::Int32) = x
    const ignore_ltoir = let
        (; GPUCompiler) = CUDACore
        config = CUDACore.compiler_config(device(); kernel=false, name="ignore_second",
                                          codegen=:nvvm)
        job = GPUCompiler.CompilerJob(
            GPUCompiler.methodinstance(typeof(ignore_second), Tuple{Float32,Int32}), config)
        GPUCompiler.compile((obj, meta) -> obj, :obj, job)
    end
    struct IgnoringLibrary <: CUDA.DeviceLibrary end
    CUDA.device_code(::IgnoringLibrary, arch) = CUDA.DeviceCode(:ltoir, ignore_ltoir)

    @testset "unused relocations ($codegen)" for codegen in codegens
        function kernel(y, x, name)
            i = Int32(name === Symbol("some name"))
            @inbounds y[] = CUDA.@devicecall IgnoringLibrary().ignore_second(
                x::Float32, i::Int32)::Float32
            return
        end
        y = CUDA.zeros(Float32)
        @cuda codegen kernel(y, 2f0, Symbol("some name"))
        @test Array(y)[] == 2f0
    end

    # libraries in different formats, called from code that can throw
    @testset "PTX and LTO-IR ($codegen)" for codegen in codegens
        function kernel(y, x, i)
            j = threadIdx().x
            y[i+j-1] = CUDA.@devicecall(PTXLibrary().square(x[j]::Float32)::Float32) +
                       CUDA.@devicecall(LTOLibrary().cube(x[j]::Float32)::Float32)
            return
        end
        x = CUDA.rand(Float32, 32)
        y = similar(x)
        @cuda threads=32 codegen kernel(y, x, 1)
        @test Array(y) ≈ Array(x).^2 .+ Array(x).^3
        @test_throws CUDACore.KernelException begin
            @cuda threads=32 codegen kernel(y, x, 2)
            synchronize()
        end
    end
end

# code is generated when compiling kernels that call into a library, and not for every
# launch; libraries with another type parameter are other libraries
struct CountingLibrary{V} <: CUDA.DeviceLibrary end
const generated = Ref(0)
function CUDA.device_code(::CountingLibrary, arch)
    generated[] += 1
    CUDA.DeviceCode(:ptx, library_ptx)
end
@testset "generation" begin
    square(x, ::Val{V}) where {V} =
        CUDA.@devicecall CountingLibrary{V}().square(x::Float32)::Float32
    kernel(y, x, version) = (@inbounds y[1] = square(x, version); return)
    other(y, x, version) = (@inbounds y[1] = square(x, version) + 1f0; return)
    y = CUDA.zeros(Float32, 1)
    @cuda kernel(y, 2f0, Val(1))
    @cuda kernel(y, 3f0, Val(1))
    @test Array(y) == [9f0]
    @test generated[] == 1
    @cuda other(y, 3f0, Val(1))
    @test Array(y) == [10f0]
    @test generated[] == 2
    @cuda kernel(y, 3f0, Val(2))
    @test generated[] == 3
end

@testset "errors" begin
    struct BadLibrary <: CUDA.DeviceLibrary end
    CUDA.device_code(::BadLibrary, arch) = library_ptx
    kernel(y) = (@inbounds y[1] = CUDA.@devicecall BadLibrary().square(1f0::Float32)::Float32;
                 return)
    @test_throws "not a `DeviceCode`" @cuda kernel(CUDA.zeros(Float32, 1))

    # a function that libdevice defines too
    sine(y) = (@inbounds y[1] = CUDA.@devicecall PTXLibrary().__nv_sinf(1f0::Float32)::Float32;
               return)
    @test_throws "also defined by the code it is linked with" @cuda sine(CUDA.zeros(Float32, 1))

    @test_throws "unknown device code format" CUDA.DeviceCode(:elf, UInt8[])
    @test_throws "lacks a type annotation" macroexpand(@__MODULE__,
        :(CUDA.@devicecall PTXLibrary().square(1f0)::Float32))
    @test_throws "expected `@devicecall" macroexpand(@__MODULE__,
        :(CUDA.@devicecall square(1f0::Float32)::Float32))
end

end
