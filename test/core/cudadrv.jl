@testset "context" begin

# perform an API call to ensure everything is initialized
# (or the low-level driver calls below can fail)
synchronize()

ctx = current_context()
@test CUDACore.isvalid(ctx)
@test unique_id(ctx) > 0

dev = current_device()
exclusive = attribute(dev, CUDA.DEVICE_ATTRIBUTE_COMPUTE_MODE) == CUDA.COMPUTEMODE_EXCLUSIVE_PROCESS

synchronize(ctx)

@test startswith(sprint(show, MIME"text/plain"(), ctx), "CuContext")
@test CUDA.api_version(ctx) isa Cuint

# contexts created elsewhere can be wrapped, and are never destroyed implicitly
let ctx2 = unsafe_wrap(CuContext, ctx.handle)
    @test ctx2 == ctx
    @test CUDACore.isvalid(ctx2)
end
@test (@test_deprecated CuContext(ctx.handle)) == ctx

if !exclusive
    let ctx2 = CuContext(dev)
        @test ctx2 == current_context()    # ctor implicitly pushes
        activate(ctx)
        @test ctx == current_context()

        @test device(ctx2) == dev

        # synchronizing another context waits for its work, not for the task's context
        function spin(cycles)
            start = clock(UInt64)
            while clock(UInt64) - start < cycles end
            return
        end
        s2 = context!(ctx2) do
            @cuda spin(UInt64(100_000_000))
            stream()
        end
        synchronize(ctx2)
        @test context!(() -> CUDACore.isdone(s2), ctx2)
        @test ctx == current_context()

        CUDA.unsafe_destroy!(ctx2)
    end

    let global_ctx2 = nothing
        CuContext(dev) do ctx2
            @test ctx2 == current_context()
            @test ctx != ctx2
            @test context!(() -> Array(CUDA.fill(1, 1)), ctx2) == [1]
            global_ctx2 = ctx2
        end
        @test !CUDACore.isvalid(global_ctx2)
        @test ctx == current_context()

        # the handle of a destroyed context may be reused, or crash the driver when queried.
        # a new context with that handle must not see state of the old one (task streams,
        # compiled kernels), also when the driver doesn't provide context IDs.
        CuContext(dev) do ctx3
            @test CUDACore.isvalid(ctx3)
            @test unique_id(ctx3) != unique_id(global_ctx2)
            @test !CUDACore.isvalid(global_ctx2)
            @test context!(() -> Array(CUDA.fill(2, 1)), ctx3) == [2]
        end
        @test !CUDACore.isvalid(global_ctx2)

        @test device(ctx) == dev
        @test current_device() == dev
        device_synchronize()
    end

    @testset "task streams of other contexts" begin
        # a task's stream isn't used in, or kept after, another context on the same device
        inner, before, after = fetch(@async begin
            before = stream()
            inner = CuContext(dev) do ctx2
                context!(ctx2) do
                    synchronize()
                    stream().ctx == ctx2
                end
            end
            synchronize()
            inner, before, stream()
        end)
        @test inner
        @test after === before

        # (also when the task first needed a stream in the other context)
        after = fetch(@async begin
            device()    # initialize the task's state, but don't create a stream yet
            CuContext(dev) do ctx2
                context!(synchronize, ctx2)
            end
            synchronize()
            stream()
        end)
        @test after.ctx == ctx

        # (also with a stream of the user's)
        s = CuStream()
        after = fetch(@async begin
            stream!(s)
            CuContext(dev) do ctx2
                context!(synchronize, ctx2)
            end
            stream()
        end)
        @test after === s

        # (also when switching back without a do-block)
        after = fetch(@async begin
            device()
            ctx2 = CuContext(dev)
            context!(ctx2)
            synchronize()
            device!(dev)
            CUDA.unsafe_destroy!(ctx2)
            synchronize()
            stream()
        end)
        @test after.ctx == ctx
    end

    # a task that didn't use CUDA before doesn't stay in the other context
    after = fetch(@async begin
        CuContext(dev) do ctx2
            context!(synchronize, ctx2)
        end
        synchronize()
        context()
    end)
    @test after == ctx
end

end


# context-handle reuse detection (needed by the validity tests below) requires
# the unique context IDs introduced in CUDA 12
if CUDA.driver_version() >= v"12"
@testset "primary context" begin

script = """
    using CUDA, CUDACore, Test

    # we need to start from scratch for these tests
    @test_throws UndefRefError current_context()

    dev = CuDevice(0)
    pctx = CuPrimaryContext(dev)

    @test !isactive(pctx)
    unsafe_reset!(pctx)
    @test !isactive(pctx)

    @test flags(pctx) == 0
    setflags!(pctx, CUDA.CTX_SCHED_BLOCKING_SYNC)
    @test flags(pctx) == CUDA.CTX_SCHED_BLOCKING_SYNC

    let global_ctx = nothing
        CuContext(pctx) do ctx
            @test CUDACore.isvalid(ctx)
            @test isactive(pctx)
            global_ctx = ctx
        end
        @test !isactive(pctx)
        @test !CUDACore.isvalid(global_ctx)
    end

    let
        ctx = CuContext(pctx)
        @test CUDACore.isvalid(ctx)
        @test isactive(pctx)

        unsafe_reset!(pctx)

        @test !isactive(pctx)
        @test !CUDACore.isvalid(ctx)
    end

    let
        @test !isactive(pctx)

        ctx1 = CuContext(pctx)
        @test isactive(pctx)
        @test CUDACore.isvalid(ctx1)

        unsafe_reset!(pctx)
        @test !isactive(pctx)
        @test !CUDACore.isvalid(ctx1)

        ctx2 = CuContext(pctx)
        @test isactive(pctx)
        @test !CUDACore.isvalid(ctx1)
        @test CUDACore.isvalid(ctx2)

        unsafe_reset!(pctx)
    end
"""
proc, out, err = julia_exec(`-e $script`)
@test success(proc)

end
end


@testset "cache config" begin

config = cache_config()

cache_config!(CUDA.FUNC_CACHE_PREFER_L1)
@test cache_config() == CUDA.FUNC_CACHE_PREFER_L1

cache_config!(config)

end


@testset "shmem config" begin

config = shmem_config()

shmem_config!(CUDA.SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE)
@test shmem_config() == CUDA.SHARED_MEM_CONFIG_FOUR_BYTE_BANK_SIZE

shmem_config!(config)

end


capability(device()) >= v"9" || # JuliaGPU/CUDA.jl#1846
@testset "limits" begin

lim = limit(CUDA.LIMIT_DEV_RUNTIME_SYNC_DEPTH)

lim += 1
limit!(CUDA.LIMIT_DEV_RUNTIME_SYNC_DEPTH, lim)
@test lim == limit(CUDA.LIMIT_DEV_RUNTIME_SYNC_DEPTH)

limit!(CUDA.LIMIT_DEV_RUNTIME_SYNC_DEPTH, lim)

end


############################################################################################

@testset "devices" begin

dev = device()

@test name(dev) isa String
@test uuid(dev) isa Base.UUID
@test parent_uuid(dev) isa Base.UUID
totalmem(dev)
attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
@test warpsize(dev) == 32
capability(dev)
@grab_output show(stdout, "text/plain", dev)

@test eval(Meta.parse(repr(dev))) == dev

@test eltype(devices()) == CuDevice
@grab_output show(stdout, "text/plain", CUDA.DEVICE_CPU)
@grab_output show(stdout, "text/plain", CUDA.DEVICE_INVALID)

@test length(devices()) == ndevices()
@grab_output show(stdout, "text/plain", devices())

end

############################################################################################

@testset "errors" begin

let
    ex = CuError(CUDA.SUCCESS)
    @test CUDA.name(ex) == "SUCCESS"
    @test CUDA.description(ex) == "no error"
    @test eval(Meta.parse(repr(ex))) == ex

    io = IOBuffer()
    showerror(io, ex)
    str = String(take!(io))

    @test occursin("0", str)
    @test occursin("no error", str)
    @test !occursin("Driver log", str)

    # errors can be annotated with the driver's log
    ex = CuError(CUDA.ERROR_INVALID_VALUE, "explanation")
    @test ex == CuError(CUDA.ERROR_INVALID_VALUE)
    @test hash(ex) == hash(CuError(CUDA.ERROR_INVALID_VALUE))
    @test ex.log[] == "explanation"
    io = IOBuffer()
    showerror(io, ex)
    str = String(take!(io))
    @test occursin("invalid argument", str)
    @test occursin("Driver log:", str)
    @test occursin("explanation", str)
end

if CUDA.driver_version() >= v"12.9"
    # the driver explains failed API calls (CUDA 12.9+)
    let
        # exercise the initial full-buffer dump even if an earlier test initialized the cursor
        CUDACore.driver_log_initialized[] = false
        ex = try
            CUDACore.cuDeviceGet(Ref{CUDACore.CUdevice}(), typemax(Cint))
            nothing
        catch err
            err
        end
        @test ex isa CuError
        @test ex.code == CUDA.ERROR_INVALID_DEVICE
        @test ex.log[] !== nothing
        @test occursin("cuDeviceGet", ex.log[])

        # the log is dumped incrementally, so nothing should be left
        @test CUDACore.driver_log() === nothing

        # handled out-of-memory errors should not leak preceding log entries
        res = CUDACore.unchecked_cuDeviceGet(Ref{CUDACore.CUdevice}(), typemax(Cint))
        @test res == CUDA.ERROR_INVALID_DEVICE
        @test_throws OutOfGPUMemoryError CUDACore.throw_api_error(CUDA.ERROR_OUT_OF_MEMORY)
        @test CUDACore.driver_log() === nothing
    end
end

end

############################################################################################

@testset "events" begin

let
    start = CuEvent()
    stop = CuEvent()
    @test start != stop

    record(start)
    record(stop)
    synchronize(stop)

    @test elapsed(start, stop) > 0
end

@test (CUDA.@elapsed identity(nothing)) > 0
@test (CUDA.@elapsed blocking=true identity(nothing)) > 0

let
    empty_fun() = nothing

    # Check that the benchmarked code occurs as-is in the macro expansion.
    me = @macroexpand1 CUDA.@elapsed empty_fun()
    @test any(arg -> arg == :(empty_fun()), me.args)
end

CuEvent(CUDA.EVENT_BLOCKING_SYNC)
CuEvent(CUDA.EVENT_BLOCKING_SYNC | CUDA.EVENT_DISABLE_TIMING)

@testset "stream wait" begin
    event  = CuEvent()
    stream = CuStream()

    CUDA.record(event, stream)

    CUDA.wait(event)
    synchronize()
end

@testset "event query" begin
    event = CuEvent()
    @test CUDA.isdone(event)
end

@testset "wrapped events" begin
    handle = Ref{CUDACore.CUevent}()

    # an event that CUDA.jl doesn't own can be used, but isn't destroyed
    CUDACore.cuEventCreate(handle, CUDA.EVENT_DISABLE_TIMING)
    let event = unsafe_wrap(CuEvent, handle[]; ctx=context())
        record(event)
        synchronize(event)
        @test CUDA.isdone(event)
        @test_throws ArgumentError CUDA.unsafe_destroy!(event)
    end
    GC.gc(true)
    CUDA.reclaim()
    @test CUDACore.unchecked_cuEventQuery(handle[]) == CUDA.SUCCESS
    CUDACore.cuEventDestroy_v2(handle[])

    # ownership can be handed to CUDA.jl
    CUDACore.cuEventCreate(handle, CUDA.EVENT_DISABLE_TIMING)
    let event = unsafe_wrap(CuEvent, handle[]; ctx=context(), own=true)
        record(event)
        synchronize(event)
        finalize(event)
    end
    # (failing to destroy the event, e.g. destroying it twice, would be logged)
    @test_logs min_level=Base.CoreLogging.Warn CUDA.reclaim()
end

end

############################################################################################

@testset "execution" begin

let
    # test outer CuDim3 constructors
    @test CUDA.CuDim3((Cuint(4),Cuint(3),Cuint(2))) == CUDA.CuDim3(Cuint(4),Cuint(3),Cuint(2))
    @test CUDA.CuDim3((Cuint(3),Cuint(2)))          == CUDA.CuDim3(Cuint(3),Cuint(2),Cuint(1))
    @test CUDA.CuDim3((Cuint(2),))                  == CUDA.CuDim3(Cuint(2),Cuint(1),Cuint(1))
    @test CUDA.CuDim3(Cuint(2))                     == CUDA.CuDim3(Cuint(2),Cuint(1),Cuint(1))

    # outer constructor should type convert
    @test CUDA.CuDim3(2)       == CUDA.CuDim3(Cuint(2),Cuint(1),Cuint(1))
    @test_throws InexactError CUDA.CuDim3(typemax(Int64))

    @test string(CUDA.CuDim3((4, 3))) == "CuDim3(4, 3, 1)"

    # CuDim type alias should accept conveniently-typed dimensions
    @test isa(2,        CUDA.CuDim)
    @test isa((2,),     CUDA.CuDim)
    @test isa((2,2),    CUDA.CuDim)
    @test isa((2,2,2),  CUDA.CuDim)
    @test isa(Cuint(2), CUDA.CuDim)
end

@testset "device" begin

let
    md = CuModuleFile(joinpath(@__DIR__, "ptx/dummy.ptx"))
    dummy = CuFunction(md, "dummy")

    # different cudacall syntaxes
    cudacall(dummy, Tuple{})
    cudacall(dummy, Tuple{}; threads=1)
    cudacall(dummy, Tuple{}; threads=1, blocks=1)
    cudacall(dummy, Tuple{}; threads=1, blocks=1, clustersize=1)
    cudacall(dummy, Tuple{}; threads=1, blocks=1, clustersize=1, shmem=0)
    cudacall(dummy, Tuple{}; threads=1, blocks=1, clustersize=1, shmem=0, stream=stream())
    cudacall(dummy, Tuple{}; threads=1, blocks=1, clustersize=1, shmem=0, stream=stream(), cooperative=false)
    cudacall(dummy, ())
    cudacall(dummy, (); threads=1, blocks=1, clustersize=1, shmem=0, stream=stream(), cooperative=false)

    # different launch syntaxes
    CUDA.launch(dummy)
    CUDA.launch(dummy; threads=1)
    CUDA.launch(dummy; threads=1, blocks=1)
    CUDA.launch(dummy; threads=1, blocks=1, clustersize=1)
    CUDA.launch(dummy; threads=1, blocks=1, clustersize=1, shmem=0)
    CUDA.launch(dummy; threads=1, blocks=1, clustersize=1, shmem=0, stream=stream())
    CUDA.launch(dummy; threads=1, blocks=1, clustersize=1, shmem=0, stream=stream(), cooperative=false)
end

let
    md = CuModuleFile(joinpath(@__DIR__, "ptx/vectorops.ptx"))
    vadd = CuFunction(md, "vadd")
    vmul = CuFunction(md, "vmul")
    vsub = CuFunction(md, "vsub")
    vdiv = CuFunction(md, "vdiv")

    a = rand(Float32, 10)
    b = rand(Float32, 10)
    ad = CuArray(a)
    bd = CuArray(b)

    # Addition
    let
        c = zeros(Float32, 10)
        c_d = CuArray(c)
        cudacall(vadd,
                 (CuPtr{Cfloat},CuPtr{Cfloat},CuPtr{Cfloat}), ad, bd, c_d;
                 threads=10)
        c = Array(c_d)
        @test c ≈ a+b
    end

    # Subtraction
    let
        c = zeros(Float32, 10)
        c_d = CuArray(c)
        cudacall(vsub,
                 (CuPtr{Cfloat},CuPtr{Cfloat},CuPtr{Cfloat}), ad, bd, c_d;
                 threads=10)
        c = Array(c_d)
        @test c ≈ a-b
    end

    # Multiplication
    let
        c = zeros(Float32, 10)
        c_d = CuArray(c)
        cudacall(vmul,
                 (CuPtr{Cfloat},CuPtr{Cfloat},CuPtr{Cfloat}), ad, bd, c_d;
                 threads=10)
        c = Array(c_d)
        @test c ≈ a.*b
    end

    # Division
    let
        c = zeros(Float32, 10)
        c_d = CuArray(c)
        cudacall(vdiv,
                 (CuPtr{Cfloat},CuPtr{Cfloat},CuPtr{Cfloat}), ad, bd, c_d;
                 threads=10)
        c = Array(c_d)
        @test c ≈ a./b
    end

    # arrays are used on the stream the function is launched on
    let s = CuStream(), c_d = CUDA.zeros(Float32, 10)
        cudacall(vadd,
                 (CuPtr{Cfloat},CuPtr{Cfloat},CuPtr{Cfloat}), ad, bd, c_d;
                 threads=10, stream=s)
        @test Array(c_d) ≈ a+b
    end
    let handle = Ref{CUDACore.CUstream}(), c_d = CUDA.zeros(Float32, 10)
        CUDACore.cuStreamCreate(handle, CUDA.STREAM_NON_BLOCKING)
        s = unsafe_wrap(CuStream, handle[])
        @test_throws ArgumentError cudacall(vadd,
                 (CuPtr{Cfloat},CuPtr{Cfloat},CuPtr{Cfloat}), ad, bd, c_d;
                 threads=10, stream=s)
        synchronize()
        CUDACore.cuStreamDestroy_v2(handle[])
    end
end

end

@testset "host" begin
    c = Condition()
    CUDA.launch() do
        notify(c)
    end
    wait(c)
end

@testset "attributes" begin

md = CuModuleFile(joinpath(@__DIR__, "ptx/dummy.ptx"))
dummy = CuFunction(md, "dummy")

val = attributes(dummy)[CUDA.FUNC_ATTRIBUTE_SHARED_SIZE_BYTES]

if CUDA.driver_version() >= v"9.0"
    attributes(dummy)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = val
end

end

end

############################################################################################

@testset "memory" begin

let
    a,b = CUDA.memory_info()
    # NOTE: actually testing this is pretty fragile on CI
    #=@test a == =# CUDA.free_memory()
    #=@test b == =# CUDA.total_memory()
end

# dummy data
T = UInt32
N = 5
data = rand(T, N)
nb = sizeof(data)

# buffers are untyped, so we use a convenience function to get a typed pointer
# we prefer to return a device pointer (for managed buffers) to maximize CUDA coverage
typed_pointer(buf::Union{CUDA.DeviceMemory, CUDA.UnifiedMemory}, T) = convert(CuPtr{T}, buf)
typed_pointer(buf::CUDA.HostMemory, T)                              = convert(Ptr{T},   buf)

@testset "showing" begin
    for (Ty, str) in zip([CUDA.DeviceMemory, CUDA.HostMemory, CUDA.UnifiedMemory], ("DeviceMemory", "HostMemory", "UnifiedMemory"))
        dummy = CUDA.alloc(Ty, 0)
        @test startswith(sprint(show, dummy), str)
        CUDA.free(dummy)
    end
end

@testset "allocations and copies, src $srcTy dst $dstTy" for srcTy in [CUDA.DeviceMemory, CUDA.HostMemory, CUDA.UnifiedMemory],
    dstTy in [CUDA.DeviceMemory, CUDA.HostMemory, CUDA.UnifiedMemory]

    dummy = CUDA.alloc(srcTy, 0)
    CUDA.free(dummy)

    src = CUDA.alloc(srcTy, nb)
    unsafe_copyto!(typed_pointer(src, T), pointer(data), N)

    dst = CUDA.alloc(dstTy, nb)
    unsafe_copyto!(typed_pointer(dst, T), typed_pointer(src, T), N)

    ref = Array{T}(undef, N)
    unsafe_copyto!(pointer(ref), typed_pointer(dst, T), N)

    @test data == ref

    if isa(src, CUDA.DeviceMemory) || isa(src, CUDA.UnifiedMemory)
        CUDA.memset(typed_pointer(src, T), zero(T), N)
    end

    # test the memory-type attribute
    if isa(src, CUDA.DeviceMemory)
        @test CUDA.memory_type(typed_pointer(src, T)) == CUDA.MEMORYTYPE_DEVICE
    elseif isa(src, CUDA.HostMemory)
        @test CUDA.memory_type(convert(Ptr{T}, src)) == CUDA.MEMORYTYPE_HOST
    elseif isa(src, CUDA.UnifiedMemory)
        # unified memory can reside in either place
        # FIXME: does this depend on the current migration, or on the configuration?
        @test CUDA.memory_type(convert(CuPtr{T}, src)) == CUDA.MEMORYTYPE_HOST ||
              CUDA.memory_type(convert(CuPtr{T}, src)) == CUDA.MEMORYTYPE_DEVICE ||
        @test CUDA.memory_type(convert(CuPtr{T}, src)) == CUDA.memory_type(convert(Ptr{T}, src))
    end

    # test device with context in which pointer was allocated.
    @test device(typed_pointer(src, T)) == device()
    @test context(typed_pointer(src, T)) == context()
    if !memory_pools_supported(device())
        # NVIDIA bug #3319609
        @test context(typed_pointer(src, T)) == context()
    end

    # test the is-managed attribute
    if isa(src, CUDA.UnifiedMemory)
        @test CUDA.is_managed(convert(Ptr{T}, src))
        @test CUDA.is_managed(convert(CuPtr{T}, src))
    else
        @test !CUDA.is_managed(typed_pointer(src, T))
    end
    # Test conversion to Ptr throwing an error
    if isa(src, CUDA.DeviceMemory)
        @test_throws ArgumentError convert(Ptr, src)
    end

    @grab_output show(stdout, src)
    @grab_output show(stdout, dst)
    CUDA.free(src)
    CUDA.free(dst)
end

@testset "pointer attributes" begin
    src = CUDA.alloc(CUDA.DeviceMemory, nb)

    attribute!(typed_pointer(src, T), CUDA.POINTER_ATTRIBUTE_SYNC_MEMOPS, 0)

    CUDA.free(src)
end

@testset "asynchronous operations" begin
    src = CUDA.alloc(CUDA.DeviceMemory, nb)

    unsafe_copyto!(typed_pointer(src, T), pointer(data), N; async=true)

    CUDA.memset(typed_pointer(src, T), zero(T), N; stream=stream())

    CUDA.free(src)
end

@testset "pinned memory" begin
    # create a pinned and mapped buffer
    src = CUDA.alloc(CUDA.HostMemory, nb, CUDA.MEMHOSTALLOC_DEVICEMAP)

    # get the CPU address and copy some data to the buffer
    cpu_ptr = convert(Ptr{T}, src)
    @test CUDA.memory_type(cpu_ptr) == CUDA.MEMORYTYPE_HOST
    unsafe_copyto!(cpu_ptr, pointer(data), N)

    # get the GPU address and copy back the data
    gpu_ptr = convert(CuPtr{T}, src)
    ref = Array{T}(undef, N)
    unsafe_copyto!(pointer(ref), gpu_ptr, N)
    @test ref == data

    CUDA.free(src)
    # NOTE: don't free dst, it's just a mapped pointer
end

# pinned memory with existing memory
if attribute(device(), CUDA.DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED) != 0
    # register a pinned and mapped buffer
    src = CUDA.register(CUDA.HostMemory, pointer(data), nb, CUDA.MEMHOSTREGISTER_DEVICEMAP)

    # get the GPU address and copy back the data
    gpu_ptr = convert(CuPtr{T}, src)
    ref = Array{T}(undef, N)
    unsafe_copyto!(pointer(ref), gpu_ptr, N)
    @test ref == data

    CUDA.unregister(src)

    # with a RefValue
    src = Ref{T}(T(42))
    CUDA.pin(src)
    cpu_ptr = Base.unsafe_convert(Ptr{T}, src)
    ref = Array{T}(undef, 1)
    unsafe_copyto!(pointer(ref), cpu_ptr, 1)
    @test ref == [T(42)]
end

@testset "unified memory" begin
    src = CUDA.alloc(CUDA.UnifiedMemory, nb)

    @test_throws BoundsError CUDA.prefetch(src, 2*nb; device=CUDA.DEVICE_CPU)
    # FIXME: prefetch doesn't work on some CI devices, unsure why.
    @test_skip CUDA.prefetch(src, nb; device=CUDA.DEVICE_CPU)
    CUDA.advise(src, CUDA.MEM_ADVISE_SET_READ_MOSTLY)

    # get the CPU address and copy some data
    cpu_ptr = convert(Ptr{T}, src)
    unsafe_copyto!(cpu_ptr, pointer(data), N)

    # get the GPU address and copy back data
    gpu_ptr = convert(CuPtr{T}, src)
    ref = Array{T}(undef, N)
    unsafe_copyto!(pointer(ref), gpu_ptr, N)
    @test ref == data

    CUDA.free(src)
end

@testset "3d memcpy" begin
    # TODO: use cuMemAllocPitch (and put pitch in buffer?) to actually get benefit from this

    data = collect(reshape(1:27, 3, 3, 3))

    dst = CUDA.alloc(CUDA.DeviceMemory, sizeof(data))
    CUDA.unsafe_copy3d!(typed_pointer(dst, Int), CUDA.DeviceMemory,
                        pointer(data), CUDA.HostMemory, length(data))

    check = zeros(Int, size(data))
    CUDA.unsafe_copy3d!(pointer(check), CUDA.HostMemory,
                        typed_pointer(dst, Int), CUDA.DeviceMemory, length(data))

    @test check == data

    CUDA.free(dst)
end
let
    # copying an x-z plane of a 3-D array

    T = Int
    nx, ny, nz = 4, 4, 4
    data = collect(reshape(1:(nx*nz), nx, nz))
    dst = CUDA.alloc(CUDA.DeviceMemory, nx*ny*nz*sizeof(data))

    # host to device
    CUDA.unsafe_copy3d!(typed_pointer(dst, T), CUDA.DeviceMemory, pointer(data), CUDA.HostMemory,
                        nx, 1, nz;
                        dstPos=(1,2,1),
                        srcPitch=nx*sizeof(T), srcHeight=1,
                        dstPitch=nx*sizeof(T), dstHeight=ny)

    # copy back
    check = zeros(T, size(data))
    CUDA.unsafe_copy3d!(pointer(check), CUDA.HostMemory, typed_pointer(dst, T), CUDA.DeviceMemory,
                        nx, 1, nz;
                        srcPos=(1,2,1),
                        srcPitch=nx*sizeof(T), srcHeight=ny,
                        dstPitch=nx*sizeof(T), dstHeight=1)

    @test check == data

    # copy back into a 3-D array
    check2 = zeros(T, nx, ny, nz)
    CUDA.unsafe_copy3d!(pointer(check2), CUDA.HostMemory, typed_pointer(dst, T), CUDA.DeviceMemory,
                        nx, 1, nz;
                        srcPos=(1,2,1),
                        dstPos=(1,2,1),
                        srcPitch=nx*sizeof(T), srcHeight=ny,
                        dstPitch=nx*sizeof(T), dstHeight=ny)
    @test check2[:,2,:] == data
end
let
    # copying an y-z plane of a 3-D array

    T = Int
    nx, ny, nz = 4, 4, 4
    data = collect(reshape(1:(ny*nz), ny, nz))
    dst = CUDA.alloc(CUDA.DeviceMemory, nx*ny*nz*sizeof(data))

    # host to device
    CUDA.unsafe_copy3d!(typed_pointer(dst, T), CUDA.DeviceMemory, pointer(data), CUDA.HostMemory,
                        1, ny, nz;
                        dstPos=(2,1,1),
                        srcPitch=1*sizeof(T), srcHeight=ny,
                        dstPitch=nx*sizeof(T), dstHeight=ny)

    # copy back
    check = zeros(T, size(data))
    CUDA.unsafe_copy3d!(pointer(check), CUDA.HostMemory, typed_pointer(dst, T), CUDA.DeviceMemory,
                        1, ny, nz;
                        srcPos=(2,1,1),
                        srcPitch=nx*sizeof(T), srcHeight=ny,
                        dstPitch=1*sizeof(T), dstHeight=ny)

    @test check == data

    # copy back into a 3-D array
    check2 = zeros(T, nx, ny, nz)
    CUDA.unsafe_copy3d!(pointer(check2), CUDA.HostMemory, typed_pointer(dst, T), CUDA.DeviceMemory,
                        1, ny, nz;
                        srcPos=(2,1,1),
                        dstPos=(2,1,1),
                        srcPitch=nx*sizeof(T), srcHeight=ny,
                        dstPitch=nx*sizeof(T), dstHeight=ny)
    @test check2[2,:,:] == data
end
let
    # JuliaGPU/CUDA.jl#863: wrong offset calculation
    nx, ny, nz = 1, 2, 1

    A = zeros(Int, nx, nz)
    B = CuArray{Int,3,CUDA.DeviceMemory}(reshape([1:(nx*ny*nz)...], (nx, ny, nz)))
    CUDA.unsafe_copy3d!(pointer(A), CUDA.HostMemory, pointer(B), CUDA.DeviceMemory,
                        nx, 1, nz;
                        srcPos=(1,2,1),
                        srcPitch=nx*sizeof(A[1]), srcHeight=ny,
                        dstPitch=nx*sizeof(A[1]), dstHeight=1
    )

    @test A == Array(B)[:,2,:]
end

# pinned memory with existing memory
if attribute(device(), CUDA.DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED) != 0
    hA = rand(UInt8, 512)
    @test !CUDA.is_pinned(pointer(hA))
    CUDA.pin(hA)
    @test CUDA.is_pinned(pointer(hA))

    # make sure we can double-pin
    CUDA.pin(hA)

    # memory copies on pinned memory behave differently, so test that code path
    dA = CuArray(rand(UInt8, 512))
    copyto!(dA, hA)
    copyto!(hA, dA)

    # memory copies with resized pinned memory (used to fail with CUDA_ERROR_INVALID_VALUE)
    dA = rand(Float32, 100)
    hA = Array(dA)
    @test !CUDA.is_pinned(pointer(hA))
    for n ∈ 100:2000
        resize!(dA, n)
        resize!(hA, n)
        dA .= n
        CUDA.pin(hA)
        @test CUDA.is_pinned(pointer(hA))
        copyto!(hA, dA)
        copyto!(dA, hA)
    end

    # pinning memory that is registered already fails, without recording the pin
    hA = rand(UInt8, 512)
    mem = CUDA.register(CUDA.HostMemory, pointer(hA), sizeof(hA))
    @test_throws CUDA.CuError CUDA.pin(hA)
    CUDA.unregister(mem)
    CUDA.pin(hA)
    @test CUDA.is_pinned(pointer(hA))
end

end

############################################################################################

@testset "module" begin

let
    md = CuModuleFile(joinpath(@__DIR__, "ptx/vadd.ptx"))

    vadd = CuFunction(md, "vadd")
end

# comparisons
let
    md = CuModuleFile(joinpath(@__DIR__, "ptx/vectorops.ptx"))
    vadd = CuFunction(md, "vadd")
    @test vadd == vadd
    @test vadd != CuFunction(md, "vdiv")
end

let
    f = open(joinpath(@__DIR__, "ptx/vadd.ptx"))
    ptx = read(f, String)
    close(f)

    md = CuModule(ptx)
    vadd = CuFunction(md, "vadd")

    md2 = CuModuleFile(joinpath(@__DIR__, "ptx/vadd.ptx"))
    @test md != md2

    # with options, which aren't modified
    options = Dict{CUDACore.CUjit_option,Any}(CUDACore.JIT_LOG_VERBOSE => true)
    md3 = CuModule(ptx, options)
    @test CuFunction(md3, "vadd") isa CuFunction
    @test collect(keys(options)) == [CUDACore.JIT_LOG_VERBOSE]

    # when debugging, we set these options ourselves (not all drivers write a log, though)
    options[CUDACore.JIT_INFO_LOG_BUFFER] = zeros(UInt8, 1024)
    Base.CoreLogging.with_logger(Test.TestLogger(min_level=Base.CoreLogging.Debug)) do
        @test CUDACore.isdebug()
        @test CuFunction(CuModule(ptx, options), "vadd") isa CuFunction
    end
    @test length(options) == 2

    # errors contain the log of the PTX compiler
    @test_throws "instruction: 'foo'" CuModule(replace(ptx, "ret;" => "foo;"))
    # (also if the size of the buffer for that log is passed)
    options[CUDACore.JIT_ERROR_LOG_BUFFER_SIZE_BYTES] = Ptr{Cvoid}(1)
    @test_throws "instruction: 'foo'" CuModule(replace(ptx, "ret;" => "foo;"), options)

    # PTX is inspected for printing functions, while FATBINs are conservatively assumed to print
    @test !CUDACore.can_print(ptx)
    @test CUDACore.can_print(ptx * "\n// vprintf")
    @test CUDACore.can_print(ptx * "\n// __assertfail")
    @test CUDACore.can_print(UInt8[0x50, 0xed, 0x55, 0xba, codeunits(ptx)...])
end

@test_throws Exception CuModule("foobar")

# modules loaded elsewhere can be wrapped
let ptx = push!(read(joinpath(@__DIR__, "ptx/dummy.ptx")), 0x00),
    handle = Ref{CUDACore.CUmodule}(), fun = Ref{CUDACore.CUfunction}()
    CUDACore.cuModuleLoadData(handle, ptx)
    let md = unsafe_wrap(CuModule, handle[]; ctx=context())
        cudacall(CuFunction(md, "dummy"), Tuple{})
        synchronize()
        @test_throws ArgumentError CUDACore.unsafe_unload!(md)
    end
    GC.gc(true)
    CUDA.reclaim()
    CUDACore.cuModuleGetFunction(fun, handle[], "dummy")
    CUDACore.cuModuleUnload(handle[])

    # ownership can be handed to CUDA.jl
    CUDACore.cuModuleLoadData(handle, ptx)
    let md = unsafe_wrap(CuModule, handle[]; ctx=context(), own=true)
        cudacall(CuFunction(md, "dummy"), Tuple{})
        synchronize()
        finalize(md)
    end
    @test_logs min_level=Base.CoreLogging.Warn CUDA.reclaim()
end

# loading code doesn't give the task a stream, as creating one can wait for running kernels
# (whenever the driver grows its stream pool, which can't be arranged from a test)
let ptx = read(joinpath(@__DIR__, "ptx/dummy.ptx"), String)
    @test fetch(@async begin
        CuModule(ptx)
        all(isnothing, CUDACore.task_local_state!().streams)
    end)
end

@testset "globals" begin
    md = CuModuleFile(joinpath(@__DIR__, "ptx/global.ptx"))

    var = CuGlobal{Int32}(md, "foobar")
    @test eltype(var) == Int32
    @test eltype(typeof(var)) == Int32

    @test_throws ArgumentError CuGlobal{Int64}(md, "foobar")

    var[] = Int32(42)
    @test var[] == Int32(42)
end

@testset "linker" begin
    link = CuLink()
    @test link == link
    @test link != CuLink()

    # PTX code
    open(joinpath(@__DIR__, "ptx/empty.ptx")) do f
        add_data!(link, "vadd_parent", read(f, String))
    end
    @test_throws ArgumentError add_data!(link, "vadd_parent", "\0")
end

@testset "error log" begin
    invalid_code = """
        .version 3.1
        .target sm_999
        .address_size 64"""
    @test_throws "ptxas fatal" CuModule(invalid_code)

    link = CuLink()
    @test_throws "ptxas fatal" add_data!(link, "dummy", invalid_code)
end

let
    link = CuLink()
    add_file!(link, joinpath(@__DIR__, "ptx/vadd_child.ptx"), CUDA.JIT_INPUT_PTX)
    open(joinpath(@__DIR__, "ptx/vadd_parent.ptx")) do f
        add_data!(link, "vadd_parent", read(f, String))
    end

    obj = complete(link)
    md = CuModule(obj)

    vadd = CuFunction(md, "vadd")

    options = Dict{CUDACore.CUjit_option,Any}()
    options[CUDA.JIT_GENERATE_LINE_INFO] = true

    md = CuModule(obj, options)
    vadd = CuFunction(md, "vadd")
end

end

############################################################################################

@testset "occupancy" begin

let md = CuModuleFile(joinpath(@__DIR__, "ptx/dummy.ptx"))
    dummy = CuFunction(md, "dummy")

    active_blocks(dummy, 1)
    active_blocks(dummy, 1; shmem=64)

    occupancy(dummy, 1)
    occupancy(dummy, 1; shmem=64)

    launch_configuration(dummy)
    launch_configuration(dummy; shmem=64)
    launch_configuration(dummy; shmem=64, max_threads=64)
    launch_configuration(dummy; shmem=64, max_threads=typemax(Cint)+1)

    let cb_calls = 0
        launch_configuration(dummy; shmem=threads->(cb_calls += 1; 0))
        @test cb_calls > 0
    end
end

# with static shared memory, the launch configuration depends on the cache configuration and
# the shared memory carveout, so changing those must invalidate cached configurations
let md = CuModule("""
        .version 6.0
        .target sm_50
        .address_size 64

        .visible .entry shmem(.param .u64 out)
        {
            .shared .align 4 .b8 buf[20000];
            .reg .b32 %r<3>;
            .reg .b64 %rd<3>;
            mov.u32 %r1, %tid.x;
            st.shared.u32 [buf], %r1;
            bar.sync 0;
            ld.shared.u32 %r2, [buf+19996];
            ld.param.u64 %rd1, [out];
            cvta.to.global.u64 %rd2, %rd1;
            st.global.u32 [%rd2], %r2;
            ret;
        }
        """)
    fun = CuFunction(md, "shmem")

    # passing `shmem` as a function bypasses the cache
    function check()
        for max_threads in (0, 1, 32, 100, 256, 1000, 1024, typemax(Cint))
            @test launch_configuration(fun; max_threads) ==
                  launch_configuration(fun; shmem=Returns(0), max_threads)
        end
    end
    check()

    config = cache_config()
    try
        cache_config!(CUDA.FUNC_CACHE_PREFER_L1)
        check()
    finally
        cache_config!(config)
    end
    check()

    # set through another object for the same function
    other = CuFunction(md, "shmem")
    for carveout in (0, 100, -1)
        attributes(other)[CUDA.FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT] = carveout
        check()
    end
end

end

############################################################################################

@testset "pool" begin

dev = device()
if CUDA.driver_version() >= v"11.2" && attribute(dev, CUDA.DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED) == 1

pool = memory_pool(dev)

pool2 = CuMemoryPool(dev)
@test pool2 != pool
memory_pool!(dev, pool2)
@test pool2 == memory_pool(dev)
@test pool2 != default_memory_pool(dev)

memory_pool!(dev, pool)
@test pool == memory_pool(dev)

@test attribute(UInt64, pool2, CUDA.MEMPOOL_ATTR_RELEASE_THRESHOLD) == 0
attribute!(pool2, CUDA.MEMPOOL_ATTR_RELEASE_THRESHOLD, UInt64(2^30))
@test attribute(UInt64, pool2, CUDA.MEMPOOL_ATTR_RELEASE_THRESHOLD) == 2^30

@test unsafe_wrap(CuMemoryPool, pool2.handle; ctx=context()) == pool2
@test_throws ArgumentError CUDA.unsafe_destroy!(unsafe_wrap(CuMemoryPool, pool2.handle;
                                                            ctx=context()))
CUDA.unsafe_destroy!(pool2)

# the pools that the driver returns aren't owned by CUDA.jl
@test_throws ArgumentError CUDA.unsafe_destroy!(default_memory_pool(dev))
@test_throws ArgumentError CUDA.unsafe_destroy!(memory_pool(dev))

end

end

############################################################################################

@testset "stream" begin

# streams created elsewhere can be handed to CUDA.jl
let handle = Ref{CUDACore.CUstream}(), a = CUDA.zeros(Int, 1)
    CUDACore.cuStreamCreate(handle, CUDA.STREAM_NON_BLOCKING)
    s = unsafe_wrap(CuStream, handle[]; own=true)
    stream!(s) do
        a .+= 1
    end
    @test Array(a) == [1]
    finalize(s)
    @test_logs min_level=Base.CoreLogging.Warn CUDA.reclaim()
end
@test_throws ArgumentError unsafe_wrap(CuStream, CUDACore.CU_STREAM_LEGACY; own=true)
@test_throws ArgumentError unsafe_wrap(CuStream, CUDACore.CU_STREAM_LEGACY)

# streams that CUDA.jl doesn't own can only be used for work that doesn't involve its memory
borrowed_noop() = return
borrowed_store(a) = (a[1] = 1; return)
let handle = Ref{CUDACore.CUstream}(), a = CUDA.zeros(Int, 1)
    CUDACore.cuStreamCreate(handle, CUDA.STREAM_NON_BLOCKING)
    let s = unsafe_wrap(CuStream, handle[]), e = CuEvent()
        record(e, s)
        CUDA.wait(e, s)
        @cuda stream=s borrowed_noop()
        synchronize(s)
        @test CUDA.isdone(s)

        @test_throws ArgumentError @cuda stream=s borrowed_store(a)
        @test_throws ArgumentError stream!(s)
        @test_throws ArgumentError stream!(() -> nothing, s)
        @test_throws ArgumentError CUDA.unsafe_destroy!(s)
    end
    @test Array(a) == [0]
    GC.gc(true)
    CUDA.reclaim()
    @test CUDACore.unchecked_cuStreamQuery(handle[]) == CUDA.SUCCESS
    CUDACore.cuStreamDestroy_v2(handle[])
end
let handle = Ref{CUDACore.CUstream}(), graph = Ref{CUDACore.CUgraph}()
    CUDACore.cuStreamCreate(handle, CUDA.STREAM_NON_BLOCKING)
    CUDACore.cuStreamBeginCapture_v2(handle[], CUDACore.CU_STREAM_CAPTURE_MODE_RELAXED)
    @test_throws ArgumentError unsafe_wrap(CuStream, handle[]; own=true)
    CUDACore.cuStreamEndCapture(handle[], graph)
    CUDACore.cuGraphDestroy(graph[])
    CUDACore.cuStreamDestroy_v2(handle[])
end

s = CuStream()
synchronize(s)
@test CUDA.isdone(s)
if CUDA.driver_version() >= v"12"
    @test unique_id(s) > 0
end

let s2 = CuStream()
    @test s != s2
    @test !(s == s2)
end

let s3 = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    @test s != s3
    @test !(s == s3)
end

prio = priority_range()
let s = CuStream(; priority=first(prio))
    @test priority(s) == first(prio)
end
let s = CuStream(; priority=last(prio))
    @test priority(s) == last(prio)
end

synchronize()
synchronize(stream())

@grab_output show(stdout, stream())

end

############################################################################################

@testset "synchronization statistics" begin

# every synchronization counts once, however it waits
for blocking in (false, true)
    for s in (stream(), legacy_stream(), per_thread_stream())
        @test (CUDA.@timed synchronize(s; blocking)).gpu_syncstats.sync_count == 1
    end
    @test (CUDA.@timed device_synchronize(; blocking)).gpu_syncstats.sync_count == 1
end
let e = CuEvent()
    record(e)
    @test (CUDA.@timed synchronize(e)).gpu_syncstats.sync_count == 1
end
@test (CUDA.@timed synchronize(context())).gpu_syncstats.sync_count == 1

# the synchronizations that `CUDA.@timed` makes itself don't count
@test (CUDA.@timed nothing).gpu_syncstats.sync_count == 0

end

############################################################################################

# compute-sanitizer serializes kernels, which the tests below rely on not happening
sanitize || @testset "cooperative synchronization" begin

# keep the GPU busy with a `gate_kernel` (see helpers.jl). this keeps the tests below
# independent of timing: a synchronization can only return after the task that opens the
# gate has run. the arrays are allocated in device memory, because only that memory is
# handed off between streams on the GPU: unified and host memory synchronize on the host.
gate = zeros(UInt32, 3)     # (is open, timed out, started)
gpu_gate = unsafe_wrap(CuArray, gate)
gate_ptr = reinterpret(Ptr{UInt32}, pointer(gpu_gate))
timeout = gate_timeout()
open_gate() = unsafe_store!(pointer(gate), UInt32(1), :release)
gate_is_open() = unsafe_load(pointer(gate), :acquire) != 0

# run `f` while a kernel on `stream` keeps the GPU busy until the gate is opened, returning
# whether `f` succeeded and the gate was opened in time.
function gated(f, stream)
    ret = GC.@preserve gpu_gate with_watchdog() do
        try
            gate .= 0
            @cuda stream=stream gate_kernel(gate_ptr, timeout)
            f()
        finally
            open_gate()
            # also when `f` failed, as the gate is reused
            synchronize(stream)
        end
    end
    return ret && gate[2] == 0
end

# compile the kernels beforehand, because loading code waits for the GPU to become idle
noop_kernel() = return
@cuda noop_kernel()
open_gate()
@cuda gate_kernel(gate_ptr, timeout)
synchronize()

# run `f` while another task on the same thread opens the gate, but only after it got to run
# many more times than the polling at the start of a synchronization yields. returns whether
# `f` only returned after the gate had been opened.
function open_gate_during(f)
    t = @async begin
        for _ in 1:10_000
            yield()
        end
        open_gate()
    end
    try
        f()
        gate_is_open()
    finally
        wait(t)
    end
end

let s = CuStream()
    @test gated(s) do
        open_gate_during(() -> synchronize(s))
    end
end

let s = CuStream(), e = CuEvent()
    @test gated(s) do
        record(e, s)
        open_gate_during(() -> synchronize(e))
    end
end

# an event that CUDA.jl doesn't own may be recorded again by its owner, so synchronizing it
# doesn't tell anything about the work it was recorded after by CUDA.jl
let s = CuStream(), other = CuStream(), handle = Ref{CUDACore.CUevent}()
    CUDACore.cuEventCreate(handle, CUDA.EVENT_DISABLE_TIMING)
    e = unsafe_wrap(CuEvent, handle[]; ctx=context())
    a = cu([0]; device=true)
    b = cu([0]; device=true)
    a .= 0
    b .= a
    synchronize()
    @test gated(s) do
        stream!(s) do
            a .= 1
            record(e)
        end
        CUDACore.cuEventRecord(handle[], other)
        synchronize(e)
        stream!(other) do
            b .= a
            open_gate_during(() -> synchronize(other))
        end
    end
    @test Array(b) == [1]
    CUDACore.cuEventDestroy_v2(handle[])
end

# the entire context, including streams that do not synchronize with the legacy stream
let s = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    for spin in (true, false)
        @test gated(s) do
            open_gate_during(() -> device_synchronize(; spin))
        end
    end
end

# streams that are not associated with a context, or are specific to the calling thread
# (which the `@async` task sticks to)
for s in (default_stream(), legacy_stream(), per_thread_stream())
    @test fetch(@async gated(s) do
        open_gate_during(() -> synchronize(s; spin=false))
    end)
end

# finalizers do not wait for the GPU, which they could when freeing memory, so collecting
# garbage while the GPU is busy doesn't block the thread
@noinline function make_garbage!(garbage)
    # (in a function, as top-level code may keep temporaries alive)
    garbage[] = vcat(
        # memory allocated by CUDA.jl
        [CuArray{Float32,1,M}(undef, 1024)
         for M in (CUDA.DeviceMemory, CUDA.HostMemory, CUDA.UnifiedMemory) for _ in 1:10],
        # registered host memory
        [CUDA.pin(zeros(UInt8, 1 << 20)) for _ in 1:10],
        [unsafe_wrap(CuArray{Float32,1,CUDA.HostMemory}, zeros(Float32, 1024)) for _ in 1:10],
        # objects whose destruction waits for running kernels
        [CuTextureArray{Float32,2}(undef, (64, 64)) for _ in 1:10],
        [CuModule(".version 6.0\n.target sm_50\n.address_size 64\n.visible .entry k() { ret; }\n")
         for _ in 1:10])
    return map(WeakRef, garbage[])
end
let s = CuStream(), garbage = Ref{Any}()
    weak = make_garbage!(garbage)
    @test gated(s) do
        garbage[] = nothing
        GC.gc()
        open_gate_during(() -> synchronize(s))
    end
    @test all(ref -> ref.value === nothing, weak)
end

# objects whose destruction doesn't wait for the GPU are destroyed right away
# (constructed before closing the gate, as creating them may wait for the GPU)
let s = CuStream(), link = CuLink(), texture = CuTexture(CuTextureArray(zeros(Float32, 16)))
    add_file!(link, joinpath(@__DIR__, "ptx/vadd_child.ptx"), CUDA.JIT_INPUT_PTX)
    add_data!(link, "vadd_parent", read(joinpath(@__DIR__, "ptx/vadd_parent.ptx"), String))
    complete(link)
    @test gated(s) do
        finalize(link)
        finalize(texture)
        CUDA.pool_status(devnull)
        !gate_is_open()
    end
    CUDA.reclaim()
end

# a capture that starts while reclaiming memory waits for the GPU fails instead of waiting
let s = CuStream()
    @test gated(s) do
        reclaimer = @async CUDA.reclaim()
        # (the task only yields once it waits for the GPU)
        yield()
        @test !istaskdone(reclaimer)
        @test_throws ErrorException capture(() -> nothing)
        open_gate()
        wait(reclaimer)
        istaskdone(reclaimer)
    end
end

# memory last used on a stream that was destroyed explicitly is freed on a non-blocking
# stream, as the legacy default stream would wait for unrelated work
let old = CuStream(), blocked = CuStream(), opener = CuStream(),
    a = CuArray{UInt8}(undef, 4096)
    CUDA.stream!(() -> fill!(a, 0), old)
    synchronize(old)
    CUDA.unsafe_destroy!(old)
    @test gated(blocked) do
        unsafe_free!(a)
        @cuda stream=opener noop_kernel()
        synchronize(opener)
        !gate_is_open()
    end
end

# the work on a stream that was destroyed explicitly has finished, so reading memory that
# was last used on it doesn't need to wait for the stream (or to query it)
let s = CuStream(), a = CuArray{UInt8}(undef, 4096)
    CUDA.stream!(() -> fill!(a, 0x2a), s)
    synchronize(s)
    CUDA.unsafe_destroy!(s)
    @test Array(a) == fill(0x2a, 4096)
end

# reading memory that was last used on a stream that has been destroyed when collected waits
# for the work that was submitted to the stream
let s = CuStream(), a = CuArray{UInt8}(undef, 4096)
    gate .= 0
    @test with_watchdog() do
        @cuda stream=s gate_kernel(gate_ptr, timeout)
        try
            CUDA.stream!(() -> fill!(a, 0x2a), s)
            # finalizing the stream retires it, and querying the pool status releases it
            finalize(s)
            CUDA.pool_status(devnull)
            open_gate_during(() -> synchronize(a))
        finally
            open_gate()
            device_synchronize()
        end
    end
    @test gate[2] == 0
    @test Array(a) == fill(0x2a, 4096)
end

# the driver commonly gives the handle of a destroyed stream to the next stream it creates.
# that's another stream: memory last used on the destroyed one that is then used on the new
# one belongs to the new one, so that consumers and frees wait for the new one's work.
# calls `f` with such memory, its address, and the new stream.
function with_reused_handle(f, destroy)
    for _ in 1:64
        old = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
        a = CuArray{UInt8,1,CUDA.DeviceMemory}(undef, 4096)
        ptr = UInt(pointer(a))
        CUDA.stream!(() -> fill!(a, 0x01), old)
        synchronize(old)
        destroy(old)
        new = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
        if new.handle == old.handle
            @test new != old
            return f(a, ptr, new)
        end
        unsafe_free!(a)
    end
    @warn "The driver did not reuse the handle of a destroyed stream, skipping the test"
end
for destroy in (CUDA.unsafe_destroy!, s -> (finalize(s); CUDA.pool_status(devnull)))
    # a consumer on another stream waits for the use on the new stream
    with_reused_handle(destroy) do a, _, s
        other = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
        b = CuArray{UInt8,1,CUDA.DeviceMemory}(undef, 4096)
        @test gated(s) do
            CUDA.stream!(() -> fill!(a, 0x02), s)
            CUDA.stream!(() -> copyto!(b, a), other)
            open_gate_during(() -> synchronize(other))
        end
        @test Array(b) == fill(0x02, 4096)
    end

    # freed memory isn't reused before the use on the new stream has finished
    with_reused_handle(destroy) do a, ptr, s
        @test gated(s) do
            CUDA.stream!(() -> fill!(a, 0x02), s)
            unsafe_free!(a)
            b = CuArray{UInt8,1,CUDA.DeviceMemory}(undef, 4096)
            UInt(pointer(b)) != ptr || !CUDA.isdone(stream())
        end
    end
end

# run `f` while another task owns `s`, the stream of a task that has finished
function while_reused(f, s)
    release = Base.Event()
    owners = Task[]
    try
        for _ in 1:64
            claimed = Channel{CuStream}(1)
            push!(owners, Threads.@spawn begin
                put!(claimed, stream())
                wait(release)
            end)
            bind(claimed, owners[end])
            take!(claimed) == s && return f()
        end
        error("the stream of a finished task was not reused")
    finally
        notify(release)
        foreach(wait, owners)
    end
end

# memory last used on a stream that has been handed to another task doesn't wait for the
# work of the new owner, neither when it's used nor when it's freed
for M in (CUDA.DeviceMemory, CUDA.HostMemory, CUDA.UnifiedMemory)
    a, s = fetch(Threads.@spawn begin
        a = CuArray{UInt8,1,M}(undef, 4096)
        fill!(a, 0x2a)
        synchronize()
        a, stream()
    end)
    while_reused(s) do
        @test gated(s) do
            Array(a) == fill(0x2a, 4096) || return false
            unsafe_free!(a)
            !gate_is_open()
        end
    end
    CUDA.reclaim()
end

# memory released after the stream it was last used on has been destroyed (as happens when
# both are collected) is not reused before the work on that stream has finished, without
# making work on other streams wait as well
touch_kernel(a) = (@inbounds a[1] = 1; return)
# (launched beforehand, as with --check-bounds=yes it can throw, and the first launch in a
#  context of a kernel that prints waits for the GPU to become idle)
let a = CuArray{UInt8,1,CUDA.HostMemory}(undef, 1)
    @cuda touch_kernel(a)
    synchronize()
end
for M in (CUDA.DeviceMemory, CUDA.HostMemory, CUDA.UnifiedMemory), stream_first in (true, false)
    GC.gc(true)
    s = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    other = CuStream()
    a = CuArray{UInt8,1,M}(undef, 4096)
    ptr = UInt(pointer(a))
    gate .= 0
    with_watchdog() do
        @cuda stream=s gate_kernel(gate_ptr, timeout)
        @cuda stream=s touch_kernel(a)
        try
            # finalizing the stream retires it, and querying the pool status releases it
            if stream_first
                finalize(s)
                CUDA.pool_status(devnull)
                CUDA.unsafe_free!(a)
            else
                CUDA.unsafe_free!(a)
                finalize(s)
                CUDA.pool_status(devnull)
            end

            # if the memory is reused, using it waits for the pending work
            b = CuArray{UInt8,1,M}(undef, 4096)
            @test UInt(pointer(b)) != ptr || !CUDA.isdone(stream())

            # unrelated work doesn't
            @cuda stream=other noop_kernel()
            synchronize(other)
        finally
            open_gate()
            device_synchronize()
        end
    end
    @test gate[2] == 0
end

# a long wait does not delay other ones
let long = CuStream()
    # set up the other tasks before closing the gate, as creating a stream (including a
    # task's default one) waits for the GPU to become idle when the driver needs more.
    go = Base.Event()
    ready = Channel{Nothing}(8)
    tasks = map(1:8) do _
        Threads.@spawn begin
            s = CuStream()
            @cuda stream=s noop_kernel()
            synchronize(s)
            put!(ready, nothing)

            # without polling, every synchronization needs a worker thread
            wait(go)
            for _ in 1:10
                @cuda stream=s noop_kernel()
                synchronize(s; spin=false)
            end
        end
    end
    foreach(_ -> take!(ready), 1:8)

    @test gated(long) do
        # without polling, the waiter normally submits its request to a worker before
        # yielding, so it should occupy one while the other tasks synchronize
        waiter = @async synchronize(long; spin=false)
        yield()

        notify(go)
        foreach(wait, tasks)
        waiting = !CUDA.isdone(long) && !istaskdone(waiter)
        open_gate()
        wait(waiter)
        waiting
    end
end

# memory used by CUDA.jl operations on another stream is handed off on the device: the new
# stream waits for the old one, without blocking the host
let a = cu([0]; device=true), b = cu([0]; device=true), u = cu([0]; unified=true),
    s = stream(), other = CuStream(), third = CuStream()
    # warm up, as compiling kernels waits for the GPU to become idle
    for x in (a, u)
        x .+= 1
        fetch(Threads.@spawn (stream!(other); x .*= 2; copyto!(b, a)))
        fetch(Threads.@spawn (stream!(third); x .-= 1))
        synchronize(third)
        x .= 1
    end

    # kernels and copies don't block, and still execute in order
    @test gated(s) do
        a .+= 1
        fetch(Threads.@spawn begin
            stream!(other)
            a .*= 2
            fetch(Threads.@spawn (stream!(third); a .-= 1; copyto!(b, a)))
            !CUDA.isdone(s)
        end)
    end
    synchronize(third)
    @test Array(a) == [3]
    @test Array(b) == [3]

    # synchronizing the memory also waits for the stream it was handed off from
    @test gated(s) do
        a .+= 1
        fetch(Threads.@spawn (stream!(other); a .*= 2))
        open_gate_during(() -> synchronize(a))
    end
    @test Array(a) == [8]

    # other consumers of a pointer, like a library, get the memory ready on the host, also
    # when the stream that hands it to them already waits for the previous use
    for hops in (1, 2)
        @test gated(s) do
            a .+= 1
            fetch(Threads.@spawn begin
                stream!(other)
                a .*= 2
                if hops == 2
                    fetch(Threads.@spawn (stream!(third); a .-= 1))
                end
                open_gate_during(() -> Base.unsafe_convert(CuPtr{Int}, a))
            end)
        end
    end
    @test Array(a) == [37]

    # capturing doesn't wait for memory that was handed off, but launching the graph takes
    # ownership of it, so a launch on yet another stream waits for it on the device
    @test gated(s) do
        a .+= 1
        fetch(Threads.@spawn begin
            stream!(other)
            a .*= 2
            graph = capture(() -> (a .-= 1))
            launch(instantiate(graph), third)
            !CUDA.isdone(s) && !CUDA.isdone(third)
        end)
    end
    synchronize(third)
    @test Array(a) == [75]

    # memory that isn't device memory is still synchronized on the host
    @test gated(s) do
        u .+= 1
        open_gate_during() do
            fetch(Threads.@spawn (stream!(other); u .*= 2))
        end
    end
    synchronize(other)
    @test Array(u) == [4]
end

# work can be ordered with streams that CUDA.jl doesn't own, e.g., of another library
let a = cu([0]; device=true), b = cu([0]; device=true), s = stream(), other = CuStream(),
    e1 = CuEvent(CUDA.EVENT_DISABLE_TIMING), e2 = CuEvent(CUDA.EVENT_DISABLE_TIMING)
    handle = Ref{CUDACore.CUstream}()
    CUDACore.cuStreamCreate(handle, CUDA.STREAM_NON_BLOCKING)
    borrowed = unsafe_wrap(CuStream, handle[])
    # warm up, as compiling kernels waits for the GPU to become idle
    a .+= 1
    fetch(Threads.@spawn (stream!(other); a .*= 2))
    synchronize(other)
    a .= 0
    src, dst = pointer(a), pointer(b)
    synchronize()

    # the borrowed stream waits for the task's stream, and another stream for it
    @test gated(s) do
        a .+= 1
        record(e1)
        CUDA.wait(e1, borrowed)
        CUDACore.cuMemcpyDtoDAsync_v2(dst, src, sizeof(Int), borrowed)
        record(e2, borrowed)
        CUDA.wait(e2, other)
        !CUDA.isdone(e2)
    end
    synchronize(other)
    @test Array(b) == [1]

    # recording an event on a borrowed stream replaces what it covered, so waiting for it
    # doesn't imply that the work on the task's stream has finished
    # (memory without escaped pointers, whose last use could otherwise be known to be done)
    c = cu([0]; device=true)
    c .+= 1
    fetch(Threads.@spawn (stream!(other); c .*= 2))
    synchronize(other)
    c .= 0
    @test gated(s) do
        c .+= 1
        record(e1)
        record(e1, borrowed)
        synchronize(e1)
        fetch(Threads.@spawn (stream!(other); c .*= 2))
        true
    end
    synchronize(other)
    @test Array(c) == [2]

    CUDACore.cuStreamDestroy_v2(handle[])
end

# memory whose last use is known to have completed doesn't need to be waited for. as the
# kernels above don't block anyway, check that with the pointer conversion of a library.
unsafe_use(a) = (Base.unsafe_convert(CuPtr{Int}, a); nothing)
let a = cu([0]; device=true), s = stream(), other = CuStream(), third = CuStream()
    a .+= 1
    fetch(Threads.@spawn (stream!(other); unsafe_use(a)))
    synchronize()

    # the host waited for an event recorded after the last use
    a .+= 1
    e = CuEvent()
    record(e)
    @test gated(s) do
        fetch(Threads.@spawn begin
            stream!(other)
            synchronize(e)
            unsafe_use(a)
            !CUDA.isdone(s)
        end)
    end

    # but not for a use after that event
    e = CuEvent()
    record(e)
    @test gated(s) do
        a .+= 1
        open_gate_during() do
            fetch(Threads.@spawn (stream!(other); synchronize(e); unsafe_use(a)))
        end
    end

    # an event recorded by another task doesn't count, as it may have been recorded before
    # the work that used the memory was submitted
    a .+= 1
    e = fetch(Threads.@spawn (e = CuEvent(); record(e, s); e))
    @test gated(s) do
        open_gate_during() do
            fetch(Threads.@spawn (stream!(other); synchronize(e); unsafe_use(a)))
        end
    end

    # re-recording an event replaces the work it covers
    a .+= 1
    e = CuEvent()
    record(e)
    record(e, third)
    @test gated(s) do
        open_gate_during() do
            fetch(Threads.@spawn (stream!(other); synchronize(e); unsafe_use(a)))
        end
    end

    # a stream can be used by another task once the previous one has finished
    s2 = CuStream()
    wait(Threads.@spawn (stream!(s2); synchronize(s2)))
    e = fetch(Threads.@spawn begin
        stream!(s2)
        a .+= 1
        e = CuEvent()
        record(e)
        e
    end)
    @test gated(s2) do
        fetch(Threads.@spawn begin
            stream!(other)
            synchronize(e)
            unsafe_use(a)
            !CUDA.isdone(s2)
        end)
    end
    synchronize(s2)
    @test Array(a) == [6]
end

# work submitted through a pointer that was taken before synchronizing the stream isn't
# covered by that synchronization, so other tasks using the memory still need to wait for it
store_kernel(x) = (@inbounds x[1] = 42; return)
raw_array(p::CuPtr{Int}) =
    CuDeviceArray{Int,1,CUDA.AS.Global}(reinterpret(Core.LLVMPtr{Int,CUDA.AS.Global}, p), (1,))
let a = cu([0]; device=true), s = stream(), other = CuStream()
    # warm up, as compiling kernels waits for the GPU to become idle
    @cuda stream=s store_kernel(raw_array(pointer(a)))
    fetch(Threads.@spawn (stream!(other); a .+= 1; unsafe_use(a)))
    synchronize(other)

    # library pointer conversions on another task wait for the launch
    p = pointer(a)
    synchronize(s)
    @test gated(s) do
        @cuda stream=s store_kernel(raw_array(p))
        open_gate_during() do
            fetch(Threads.@spawn (stream!(other); unsafe_use(a)))
        end
    end

    # and so do kernels on another task's stream
    p = pointer(a)
    synchronize(s)
    @test gated(s) do
        @cuda stream=s store_kernel(raw_array(p))
        fetch(Threads.@spawn begin
            stream!(other)
            a .+= 1
            !CUDA.isdone(other)
        end)
    end
    synchronize(other)
    @test Array(a) == [43]
end

# an event can be recorded again while another task waits for it, which then doesn't tell
# anything about the work covered by the earlier recording
let a = cu([0]; device=true), s = stream(), other = CuStream(), e = CuEvent()
    @test gated(s) do
        a .+= 1
        record(e)
        waiter = Threads.@spawn synchronize(e)
        for _ in 1:100
            yield()
        end
        record(e, other)
        wait(waiter)
        open_gate_during() do
            fetch(Threads.@spawn (stream!(other); unsafe_use(a)))
        end
    end
end

# memory whose last use is known to come before the work on a stream, because that stream
# waited for an event recorded after it, doesn't need to be handed off. this is the pattern
# `KernelAbstractions.@spawn` uses.
let a = cu([0]; device=true), s = stream(), other = CuStream()
    a .+= 1
    fetch(Threads.@spawn (stream!(other); a .+= 1; unsafe_use(a)))
    synchronize()

    # kernels on the waiting stream don't wait for work queued after the event
    a .+= 1
    e = CuEvent()
    record(e)
    @test gated(s) do
        fetch(Threads.@spawn begin
            stream!(other)
            CUDA.wait(e)
            a .+= 1
            synchronize(other)
            !CUDA.isdone(s)
        end)
    end

    # library pointer conversions only wait for the waiting stream
    a .+= 1
    e = CuEvent()
    record(e)
    @test gated(s) do
        fetch(Threads.@spawn begin
            stream!(other)
            CUDA.wait(e)
            unsafe_use(a)
            !CUDA.isdone(s)
        end)
    end

    # memory used after the event still needs to be waited for
    e = CuEvent()
    record(e)
    @test gated(s) do
        a .+= 1
        fetch(Threads.@spawn begin
            stream!(other)
            CUDA.wait(e)
            a .+= 1
            open_gate_during(() -> synchronize(other))
        end)
    end

    # and so is work submitted through a pointer that was taken before the event
    p = pointer(a)
    e = CuEvent()
    record(e)
    @test gated(s) do
        @cuda stream=s store_kernel(raw_array(p))
        fetch(Threads.@spawn begin
            stream!(other)
            CUDA.wait(e)
            a .+= 1
            open_gate_during(() -> synchronize(other))
        end)
    end
    synchronize(other)
    @test Array(a) == [43]
end

# `CUDA.@timed` counts the synchronizations that CUDA.jl makes while memory moves between
# streams. it synchronizes the GPU first, so the gate kernel is launched in the expression.
function timed_gated(f, stream)
    gate .= 0
    GC.@preserve gpu_gate with_watchdog() do
        CUDA.@timed begin
            @cuda stream=stream gate_kernel(gate_ptr, timeout)
            try
                f()
            finally
                open_gate()
            end
        end
    end
end
let s = CuStream(), a = cu([0]; device=true), b = cu([0]; device=true)
    stream!(() -> a .+= 1, s)
    b .= a
    synchronize()

    # memory that is in use on another stream is handed off on the GPU, without waiting
    stats = timed_gated(s) do
        stream!(() -> a .+= 1, s)
        b .= a
        !gate_is_open()
    end
    @test stats.value
    @test stats.gpu_syncstats.sync_count == 0
    @test gate[2] == 0

    # unless it's used through its pointer, e.g. by a library, which waits once
    stats = timed_gated(s) do
        stream!(() -> a .+= 1, s)
        open_gate_during(() -> pointer(a))
    end
    @test stats.value
    @test stats.gpu_syncstats.sync_count == 1
    @test gate[2] == 0

    @test Array(b) == [2]
    @test Array(a) == [3]
end

end

############################################################################################

@testset "version" begin

@test isa(CUDA.driver_version(), VersionNumber)

@test isa(CUDA.runtime_version(), VersionNumber)

@test isa(CUDA.compiler_version(), VersionNumber)

end
