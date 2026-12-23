import KernelInterface
import KernelInterface as KI
using CUDACore

include(joinpath(dirname(pathof(KernelInterface)), "..", "test", "testsuite.jl"))

Testsuite.testsuite(CUDABackend(), CuArray)

function ki_subgroup_kernel(num, sizes, id, lane)
    l = KI.get_local_id()
    s = KI.get_local_size()
    i = l.x + (l.y - 1) * s.x
    @inbounds begin
        num[i] = KI.get_num_sub_groups()
        sizes[i] = KI.get_sub_group_size()
        id[i] = KI.get_sub_group_id()
        lane[i] = KI.get_sub_group_local_id()
    end
    return
end

# KernelInterface leaves the formation of sub-groups unspecified; CUDA forms warps from
# consecutive linear thread indices
@testset "partial sub-groups" begin
    # a 33x2 workgroup is made up of 3 warps, the last one only partially filled
    workgroupsize = (33, 2)
    n = prod(workgroupsize)
    num = CuArray{UInt32}(undef, n)
    sizes = CuArray{UInt32}(undef, n)
    id = CuArray{UInt32}(undef, n)
    lane = CuArray{UInt32}(undef, n)
    KI.@launch CUDABackend() workgroupsize=workgroupsize ki_subgroup_kernel(num, sizes, id, lane)
    @test all(==(3), Array(num))
    @test Array(sizes) == [i < 64 ? 32 : 2 for i in 0:n-1]
    @test Array(id) == [div(i, 32) + 1 for i in 0:n-1]
    @test Array(lane) == [rem(i, 32) + 1 for i in 0:n-1]
end

function ki_max_sub_group_size_kernel(out)
    @inbounds out[KI.get_global_id().x] = KI.get_max_sub_group_size()
    return
end

@testset "sub-group size requests" begin
    backend = CUDABackend()
    @test KI.sub_group_sizes(backend) == (32,)

    out = CuArray{Int}(undef, 64)
    KI.@launch backend workgroupsize=64 sub_group_size=32 ki_max_sub_group_size_kernel(out)
    @test all(==(32), Array(out))

    # requesting the warp width compiles the same kernel as not requesting one
    tt = Tuple{CuDeviceVector{Int, CUDACore.AS.Global}}
    unrequested = KI.kernel_function(backend, ki_max_sub_group_size_kernel, tt)
    @test KI.kernel_function(backend, ki_max_sub_group_size_kernel, tt;
                             sub_group_size=32).kern.kernel === unrequested.kern.kernel
    @test KI.kernel_function(backend, ki_max_sub_group_size_kernel, tt;
                             sub_group_size=nothing).kern.kernel === unrequested.kern.kernel

    for W in (16, 64)
        @test_throws ArgumentError KI.kernel_function(backend, ki_max_sub_group_size_kernel, tt;
                                                      sub_group_size=W)
    end
end

# `shfl.sync` only uses the low 5 bits of the offset; wider offsets have to be compared before
# they are narrowed, so that they give the thread's own value
function ki_wide_offset_kernel(down, up, offset)
    i = KI.get_local_id().x
    @inbounds down[i] = KI.shfl_down(Int32(i), offset)
    @inbounds up[i] = KI.shfl_up(Int32(i), offset, 8)
    return
end

@testset "wide shuffle offsets" begin
    down, up = CuArray{Int32}(undef, 32), CuArray{Int32}(undef, 32)
    for offset in (Int64(2)^32 + 1, (UInt128(1) << 64) + 1)
        KI.@launch CUDABackend() workgroupsize=32 ki_wide_offset_kernel(down, up, offset)
        @test Array(down) == 1:32
        @test Array(up) == 1:32
    end
end

@testset "copyto!" begin
    backend = CUDABackend()

    # bits unions store their type tags separately
    host = Union{Missing, Int32}[1, missing, 3]
    dev = CuArray{Union{Missing, Int32}}(undef, 3)
    @test KI.copyto!(backend, dev, host) === dev
    back = Vector{Union{Missing, Int32}}(undef, 3)
    KI.copyto!(backend, back, dev)
    KI.synchronize(backend)
    @test isequal(back, host)

    # host to host
    a = zeros(Float32, 4)
    @test KI.copyto!(backend, a, ones(Float32, 4)) === a
    @test a == ones(Float32, 4)

    # contiguous views of host arrays (those of a `CuArray` are `CuArray`s)
    dev = CUDA.zeros(Float32, 4)
    host = Float32[1, 2, 3, 4, 5, 6]
    @test KI.copyto!(backend, dev, view(host, 2:5)) === dev
    KI.synchronize(backend)
    @test Array(dev) == [2, 3, 4, 5]
    KI.copyto!(backend, view(host, 1:4), CUDA.ones(Float32, 4))
    KI.synchronize(backend)
    @test host == [1, 1, 1, 1, 5, 6]

    # only contiguous arrays
    @test_throws ArgumentError KI.copyto!(backend, view(CUDA.zeros(Float32, 8), 1:2:8), CUDA.ones(Float32, 4))
end

function ki_fill!(A)
    i = KI.get_global_id().x
    if i <= length(A)
        @inbounds A[i] = i
    end
    return
end

@testset "launch keywords" begin
    A = CUDA.zeros(Int, 4)
    kernel = KI.@launch CUDABackend() launch=false ki_fill!(A)

    # CUDA's launch options are passed on
    kernel(A; ndrange=4, stream=stream())
    @test Array(A) == 1:4

    # but not ones that would override the launch geometry
    @test_throws ArgumentError kernel(A; ndrange=4, threads=8)
    @test_throws ArgumentError kernel(A; ndrange=4, blocks=2)
end

@testset "relocatable device code" begin
    @test !CUDABackend().rdc
    @test !CUDABackend(false, false, false).rdc
    A = CUDA.zeros(Int, 4)
    kernel = @test_logs (:debug, r"PTX linker info log") min_level=Base.CoreLogging.Debug match_mode=:any begin
        KI.@launch CUDABackend(; rdc=true) launch=false ki_fill!(A)
    end
    kernel(A; ndrange=4)
    @test Array(A) == 1:4
end

# unlike `device!`, `KI.device!` leaves the device that new tasks start on alone
@testset "task-local device!" begin
    backend = CUDABackend()
    # on a task that hasn't used CUDA yet
    @test fetch(Threads.@spawn (KI.device!(backend, 1); KI.device(backend))) == 1

    if length(devices()) > 1
        fresh = fetch(Threads.@spawn KI.device(backend))
        switched = mod1(fresh + 1, KI.ndevices(backend))
        @test fetch(Threads.@spawn (KI.device!(backend, switched); KI.device(backend))) == switched
        @test fetch(Threads.@spawn KI.device(backend)) == fresh
    end
end

@testset "versioninfo" begin
    @test occursin("CUDA toolchain", sprint(KI.versioninfo, CUDABackend()))
end
