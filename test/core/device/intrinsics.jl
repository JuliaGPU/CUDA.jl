@testset "indexing" begin
    @on_device threadIdx().x
    @on_device blockDim().x
    @on_device blockIdx().x
    @on_device gridDim().x

    @on_device threadIdx().y
    @on_device blockDim().y
    @on_device blockIdx().y
    @on_device gridDim().y

    @on_device threadIdx().z
    @on_device blockDim().z
    @on_device blockIdx().z
    @on_device gridDim().z

    if capability(device()) >= v"9.0" && VERSION >= v"1.11-"
        @on_device clusterIdx().x
        @on_device clusterIdx().y
        @on_device clusterIdx().z
        @on_device clusterDim().x
        @on_device clusterDim().y
        @on_device clusterDim().z
        @on_device blockIdxInCluster().x
        @on_device blockIdxInCluster().y
        @on_device blockIdxInCluster().z
    end

    @on_device warpsize()
    @on_device laneid()
    @on_device active_mask()

    @testset "range metadata" begin
        @test @filecheck CUDA.code_llvm(Tuple{}; raw=true) do
            @check "{{call .+ @llvm.nvvm.read.ptx.sreg.tid.x.+ !range}}"
            threadIdx().x
        end
    end

    @testset "active mask" begin
        # identical calls in both arms of a branch have different results
        function kernel(out)
            i = laneid()
            if i <= 8
                @inbounds out[i] = active_mask()
            else
                @inbounds out[i] = ~active_mask()
            end
            return
        end

        out = CUDA.zeros(UInt32, 32)
        @cuda threads=32 kernel(out)
        @test Array(out) == fill(0x000000ff, 32)
    end
end


############################################################################################


@testset "assertion" begin
    function kernel(i)
        @cuassert i > 0
        @cuassert i > 0 "test"
        return
    end

    @cuda kernel(1)
end

@testset "target requirements" begin
    # Compile and validate without loading a cubin: targets need not match the test GPU.
    # PTX reflection disables validation, including the static assertions tested here.
    function compile_kernel(f, tt; kwargs...)
        source = CUDACore.methodinstance(typeof(f), tt)
        config = CUDACore.compiler_config(device(); kwargs...)
        CUDACore.compile(CUDACore.CompilerJob(source, config))
    end

    out = CUDA.zeros(UInt32, 1)

    function dp4a_kernel(out)
        @inbounds out[] = CUDA.dp4a(Int32(1), Int32(2), Int32(3))
        return
    end
    @test_throws "requires compute capability 6.1" compile_kernel(
        dp4a_kernel, Tuple{typeof(CUDA.cudaconvert(out))};
        arch=sm"60")

    nanosleep_kernel() = nanosleep(UInt32(1))
    @test_throws "requires compute capability 7.0" compile_kernel(
        nanosleep_kernel, Tuple{};
        arch=sm"61")

    @test @filecheck CUDA.code_ptx((Core.LLVMPtr{UInt16,AS.Global},); arch=sm"61", codegen=:nvptx) do ptr
        @check "atom.gpu.global.cas.b32"
        @check_not "cas.b16"
        CUDA.atomic_cas!(ptr, UInt16(0), UInt16(1))
        return
    end
    @test @filecheck CUDA.code_ptx((Core.LLVMPtr{UInt16,AS.Global},); arch=sm"70", codegen=:nvptx) do ptr
        @check "atom.relaxed.gpu.global.cas.b16"
        CUDA.atomic_cas!(ptr, UInt16(0), UInt16(1))
        return
    end

    outf16 = CUDA.zeros(Float16, 16 * 16)
    function wmma_kernel(out)
        CUDA.WMMA.llvm_wmma_load_a_col_m16n16k16_global_stride_f16(
            pointer(out), Int32(16))
        return
    end
    @test_throws "requires compute capability 7.0" compile_kernel(
        wmma_kernel, Tuple{typeof(CUDA.cudaconvert(outf16))};
        arch=sm"61")

    outi8 = CUDA.zeros(Int8, 16 * 16)
    function wmma_int_kernel(out)
        CUDA.WMMA.llvm_wmma_load_a_col_m16n16k16_global_stride_s8(
            pointer(out), Int32(16))
        return
    end
    @test_throws "requires compute capability 7.2" compile_kernel(
        wmma_int_kernel, Tuple{typeof(CUDA.cudaconvert(outi8))};
        arch=sm"70")

    outbf16 = CUDA.zeros(CUDACore.BFloat16, 16 * 16)
    function wmma_bf16_kernel(out)
        CUDA.WMMA.llvm_wmma_load_a_col_m16n16k16_global_stride_bf16(
            pointer(out), Int32(16))
        return
    end
    @test_throws "requires compute capability 8.0" compile_kernel(
        wmma_bf16_kernel, Tuple{typeof(CUDA.cudaconvert(outbf16))};
        arch=sm"72")

    outf64 = CUDA.zeros(Float64, 8 * 8)
    function wmma_f64_kernel(out)
        CUDA.WMMA.llvm_wmma_load_a_col_m8n8k4_global_stride_f64(
            pointer(out), Int32(8))
        return
    end
    @test_throws "requires compute capability 8.0" compile_kernel(
        wmma_f64_kernel, Tuple{typeof(CUDA.cudaconvert(outf64))};
        arch=sm"75")

    outf32 = CUDA.zeros(Float32, 16 * 8)
    function wmma_tf32_kernel(out)
        CUDA.WMMA.llvm_wmma_load_a_col_m16n16k8_global_stride_tf32(
            pointer(out), Int32(16))
        return
    end
    @test_throws "requires compute capability 8.0" compile_kernel(
        wmma_tf32_kernel, Tuple{typeof(CUDA.cudaconvert(outf32))};
        arch=sm"75")

    # the remaining checks compile for sm_80, which requires a toolchain that can target
    # it (CUDA 11.0+); older toolkits reject the architecture before the check fires.
    if v"8.0" in CUDACore.ptxas_compat().cap
        cluster_kernel() = cluster_arrive()
        @test_throws "requires compute capability 9.0" compile_kernel(
            cluster_kernel, Tuple{};
            arch=sm"80")

        dependent_launch_kernel() = trigger_programmatic_launch_completion()
        @test_throws "requires compute capability 9.0" begin
            compile_kernel(dependent_launch_kernel, Tuple{}; arch=sm"80")
        end

        function distributed_shared_kernel()
            CuDistributedSharedArray(CuStaticSharedArray(UInt32, 1), 1)
            return
        end
        @test_throws "requires compute capability 9.0" compile_kernel(
            distributed_shared_kernel, Tuple{};
            arch=sm"80")

        # `cp.async.wait_group` takes an immediate operand, so the number of stages needs
        # to be materialized as a constant, capping it at 8 like `__pipeline_wait_prior`
        @test @filecheck CUDA.code_ptx(Tuple{}; arch=sm"80", kernel=true) do
            @check "cp.async.wait_group {{0;}}"
            CG.wait_prior(CG.this_thread_block(), 0)
            return
        end
        @test @filecheck CUDA.code_ptx(Tuple{}; arch=sm"80", kernel=true) do
            @check "cp.async.wait_group {{8;}}"
            CG.wait_prior(CG.this_thread_block(), 20)
            return
        end
        # a run-time number of stages is dispatched to those constants
        @test @filecheck CUDA.code_ptx((Int32,); arch=sm"80", kernel=true) do stage
            @check "cp.async.wait_group"
            CG.wait_prior(CG.this_thread_block(), stage)
            return
        end

        function invalid_memcpy_alignment_kernel(dst, src)
            CG.memcpy_async(CG.this_thread_block(), dst, src, 4)
            return
        end
        dst_t = CUDACore.Aligned{Core.LLVMPtr{UInt32,AS.Shared},3}
        src_t = CUDACore.Aligned{Core.LLVMPtr{UInt32,AS.Global},3}
        @test_throws "memcpy_async alignment must be a power of 2" begin
            compile_kernel(invalid_memcpy_alignment_kernel, Tuple{dst_t,src_t};
                           arch=sm"80")
        end
    end
end


############################################################################################

@testset "data movement and conversion" begin

if capability(device()) >= v"3.0"

@testset "shuffle idx" begin
    function kernel(d)
        i = threadIdx().x
        j = 32 - i + 1

        d[i] = shfl_sync(FULL_MASK, d[i], j)

        return
    end

    warpsize = CUDA.warpsize(device())

    @testset for T in [UInt8, UInt16, UInt32, UInt64, UInt128,
                       Int8, Int16, Int32, Int64, Int128,
                       Float16, Float32, Float64,
                       ComplexF32, ComplexF64, Bool]
        a = rand(T, warpsize)
        d_a = CuArray(a)
        @cuda threads=warpsize kernel(d_a)
        @test Array(d_a) == reverse(a)
    end
end

@testset "shuffle down" begin
    n = 14

    function kernel(d::CuDeviceArray, n)
        t = threadIdx().x
        if t <= n
            d[t] += shfl_down_sync(FULL_MASK, d[t], n÷2, 32)
        end
        return
    end

    @testset for T in [Int32, Float32]
        a = T[T(i) for i in 1:n]
        d_a = CuArray(a)

        threads = nextwarp(device(), n)
        @cuda threads kernel(d_a, n)

        a[1:n÷2] += a[n÷2+1:end]
        @test a == Array(d_a)
    end
end

end

end



############################################################################################

@testset "exit" begin
    # the instruction is not visible to the optimizer, so the call must have side effects
    @test @filecheck CUDA.code_llvm(Tuple{}) do
        @check "call void asm sideeffect \"exit;\""
        CUDA.exit()
    end
end

@testset "clock and nanosleep" begin

@on_device clock(UInt32)
@on_device clock(UInt64)

if capability(device()) >= v"7.0"
@on_device nanosleep(UInt32(16))
end

end

@testset "prof_trigger" begin

@on_device prof_trigger(0)

# a constant counter needs no branches
@test @filecheck CUDA.code_ptx(Tuple{}) do
    @check "pmevent.mask 0x4U;"
    @check_not "bra"
    prof_trigger(2)
    return
end

# calls on divergent paths are counted separately, so they must not be merged
@test @filecheck CUDA.code_ptx(Tuple{Bool, Core.LLVMPtr{Int32,AS.Global}}) do cond, ptr
    @check "pmevent.mask 0x2U;"
    @check "pmevent.mask 0x2U;"
    if cond
        unsafe_store!(ptr, 1)
        prof_trigger(1)
    else
        unsafe_store!(ptr, 2)
        prof_trigger(1)
    end
    return
end

function prof_trigger_kernel(counter)
    prof_trigger(counter)
    return
end
@cuda prof_trigger_kernel(7)
synchronize()
@test_throws CUDACore.KernelException begin
    @cuda prof_trigger_kernel(8)
    synchronize()
end

end

@testset "parallel synchronization and communication" begin

# compiling for sm_90 requires a toolchain that supports it (CUDA 11.8+)
if v"9.0" in CUDACore.ptxas_compat().cap
    @test @filecheck CUDA.code_llvm(Tuple{}; arch=sm"90", raw=true) do
        @check "asm sideeffect \"griddepcontrol.launch_dependents;\", \"\""
        @check "asm sideeffect \"griddepcontrol.wait;\", \"~{memory}\""
        trigger_programmatic_launch_completion()
        grid_dependency_synchronize()
    end
end

@on_device sync_threads()
@on_device sync_threads_count(Int32(1))
@on_device sync_threads_count(true)
@on_device sync_threads_and(Int32(1))
@on_device sync_threads_and(true)
@on_device sync_threads_or(Int32(1))
@on_device sync_threads_or(true)

@testset "llvm ir barrier int" begin
    function kernel_barrier_count(an_array_of_1)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        if sync_threads_count(an_array_of_1[i]) == 3
            an_array_of_1[i] += Int32(1)
        end
        return nothing
    end

    b_in = Int32[1, 1, 1, 0, 0]  # 3 true
    d_b = CuArray(b_in)
    @cuda threads=5 kernel_barrier_count(d_b)
    b_out = Array(d_b)

    @test b_out == b_in .+ 1

    function kernel_barrier_and(an_array_of_1)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        if sync_threads_and(an_array_of_1[i]) > 0
            an_array_of_1[i] += Int32(1)
        end
        return nothing
    end

    a_in = Int32[1, 1, 1, 1, 1]  # all true
    d_a = CuArray(a_in)
    @cuda threads=5 kernel_barrier_and(d_a)
    a_out = Array(d_a)

    @test a_out == a_in .+ 1

    function kernel_barrier_or(an_array_of_1)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        if sync_threads_or(an_array_of_1[i]) > 0
            an_array_of_1[i] += Int32(1)
        end
        return nothing
    end

    c_in = Int32[1, 0, 0, 0, 0]  # 1 true
    d_c = CuArray(c_in)
    @cuda threads=5 kernel_barrier_or(d_c)
    c_out = Array(d_c)

    @test c_out == c_in .+ 1
end

@testset "llvm ir barrier bool" begin
    function kernel_barrier_count(an_array_of_1)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        if sync_threads_count(an_array_of_1[i] > 0) == 3
            an_array_of_1[i] += Int32(1)
        end
        return nothing
    end

    b_in = Int32[1, 1, 1, 0, 0]  # 3 true
    d_b = CuArray(b_in)
    @cuda threads=5 kernel_barrier_count(d_b)
    b_out = Array(d_b)

    @test b_out == b_in .+ 1

    function kernel_barrier_and(an_array_of_1)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        if sync_threads_and(an_array_of_1[i] > 0)
            an_array_of_1[i] += Int32(1)
        end
        return nothing
    end

    a_in = Int32[1, 1, 1, 1, 1]  # all true
    d_a = CuArray(a_in)
    @cuda threads=5 kernel_barrier_and(d_a)
    a_out = Array(d_a)

    @test a_out == a_in .+ 1

    function kernel_barrier_or(an_array_of_1)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        if sync_threads_or(an_array_of_1[i] > 0)
            an_array_of_1[i] += Int32(1)
        end
        return nothing
    end

    c_in = Int32[1, 0, 0, 0, 0]  # 1 true
    d_c = CuArray(c_in)
    @cuda threads=5 kernel_barrier_or(d_c)
    c_out = Array(d_c)

    @test c_out == c_in .+ 1
end

@on_device sync_warp()
@on_device sync_warp(0xffffffff)
@on_device threadfence_block()
@on_device threadfence()
@on_device threadfence_system()

@testset "voting" begin

@testset "any" begin
    d_a = CuArray([false])

    function kernel(a, i)
        vote = vote_any_sync(FULL_MASK, threadIdx().x >= i)
        if threadIdx().x == 1
            a[1] = vote
        end
        return
    end

    @cuda threads=2 kernel(d_a, 1)
    @test Array(d_a)[]

    @cuda threads=2 kernel(d_a, 2)
    @test Array(d_a)[]

    @cuda threads=2 kernel(d_a, 3)
    @test !Array(d_a)[]
end

@testset "all" begin
    d_a = CuArray([false])

    function kernel(a, i)
        vote = vote_all_sync(FULL_MASK, threadIdx().x >= i)
        if threadIdx().x == 1
            a[1] = vote
        end
        return
    end

    @cuda threads=2 kernel(d_a, 1)
    @test Array(d_a)[]

    @cuda threads=2 kernel(d_a, 2)
    @test !Array(d_a)[]

    @cuda threads=2 kernel(d_a, 3)
    @test !Array(d_a)[]
end

@testset "uni" begin
    d_a = CuArray([false])

    function kernel1(a, i)
        vote = vote_uni_sync(FULL_MASK, threadIdx().x >= i)
        if threadIdx().x == 1
            a[1] = vote
        end
        return
    end

    @cuda threads=2 kernel1(d_a, 1)
    @test Array(d_a)[]

    @cuda threads=2 kernel1(d_a, 2)
    @test !Array(d_a)[]

    function kernel2(a, i)
        vote = vote_uni_sync(FULL_MASK, blockDim().x >= i)
        if threadIdx().x == 1
            a[1] = vote
        end
        return
    end

    @cuda threads=2 kernel2(d_a, 3)
    @test Array(d_a)[]
end

@testset "ballot" begin
    d_a = CuArray(UInt32[0])

    function kernel(a, i)
        vote = vote_ballot_sync(FULL_MASK, threadIdx().x == i)
        if threadIdx().x == 1
            a[1] = vote
        end
        return
    end

    len = 4
    for i in 1:len
        @cuda threads=len kernel(d_a, i)
        @test Array(d_a) == [2^(i-1)]
    end
end

end

end

############################################################################################

capability(device()) >= v"9" || # JuliaGPU/CUDA.jl#1846
@testset "libcudadevrt" begin
    kernel() = (CUDA.device_synchronize(); nothing)
    @cuda kernel()
end

############################################################################################
