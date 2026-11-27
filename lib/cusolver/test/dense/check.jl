using cuSOLVER
using LinearAlgebra

n = 16

@testset "check=false, elty = $elty" for elty in [Float32, Float64, ComplexF32, ComplexF64]
    A = rand(elty, n, n)
    H = A + A' + n*I
    B = rand(elty, n, 3)

    # failures are reported by default, and skipped without the check
    A_nan = copy(A)
    A_nan[3, 4] = NaN
    @test_throws LAPACKException cuSOLVER.gesvd!('S', 'S', CuMatrix(A_nan))
    @test cuSOLVER.gesvd!('S', 'S', CuMatrix(A_nan); check=false) isa Tuple
    A_big = CuArray(randn(elty, 64, 64))
    @test_throws LAPACKException cuSOLVER.gesvdj!('V', true, copy(A_big); max_sweeps=2)
    @test cuSOLVER.gesvdj!('V', true, copy(A_big); max_sweeps=2, check=false) isa Tuple

    # successful calls give the same results
    results = map((true, false)) do check
        d_QR, tau = cuSOLVER.geqrf!(CuMatrix(A); check)
        C = cuSOLVER.ormqr!('L', 'N', d_QR, tau, CuMatrix(B); check)
        Q = cuSOLVER.orgqr!(copy(d_QR), tau; check)
        d_LU, ipiv, _ = cuSOLVER.getrf!(CuMatrix(A), CuVector{Int64}(undef, n))
        X_lu = cuSOLVER.getrs!('N', d_LU, ipiv, CuMatrix(B); check)
        d_C, _ = cuSOLVER.potrf!('U', CuMatrix(H))
        X_chol = cuSOLVER.potrs!('U', d_C, CuMatrix(B); check)
        W = cuSOLVER.syevd!('N', 'U', CuMatrix(H); check)
        Uinv = cuSOLVER.version() >= v"11.2" ?
            cuSOLVER.trtri!('U', 'N', CuMatrix(triu(H)); check) : CuMatrix(H)
        map(collect, (d_QR, tau, C, Q, X_lu, X_chol, W, Uinv))
    end
    @test results[1] == results[2]
    @test results[1][5] ≈ A \ B
    @test results[1][6] ≈ H \ B
end

# without the check, a wrapper returns while earlier work on the stream is still running.
# a kernel keeps the GPU busy until the host opens a gate in pinned memory, or a timeout
# passes; it records whether it timed out, i.e., whether the host waited for it.
function gate_kernel(gate::Ptr{UInt32}, cycles)
    t0 = clock(UInt64)
    while unsafe_load(gate, :monotonic) == 0
        if clock(UInt64) - t0 >= cycles
            unsafe_store!(gate, UInt32(1), 2)
            break
        end
    end
    return
end

# with the legacy allocator, the allocations in the calls below can wait for the GPU
CUDACore.stream_ordered(device()) && @testset "check=false doesn't wait" begin
    gpu_gate = CuArray{UInt32,1,CUDACore.HostMemory}(undef, 2)
    gate = unsafe_wrap(Array, gpu_gate)
    gate_ptr = reinterpret(Ptr{UInt32}, pointer(gpu_gate))
    cycles = UInt64(2_000 * attribute(device(), CUDACore.DEVICE_ATTRIBUTE_CLOCK_RATE))  # 2 s

    A = CuMatrix(rand(Float32, n, n))
    b = CuVector(rand(Float32, n))
    function waits(f)
        f(); synchronize()  # compile and allocate first
        gate .= 0
        @cuda gate_kernel(gate_ptr, cycles)
        f()
        unsafe_store!(pointer(gate, 1), UInt32(1), :release)
        synchronize()
        gate[2] == 1
    end

    GC.@preserve gpu_gate begin
        @test waits(() -> cuSOLVER.geqrf!(copy(A); check=true))
        @test !waits(() -> cuSOLVER.geqrf!(copy(A); check=false))
        @test !waits(() -> cuSOLVER.check_info!(() -> qr(A) \ b, false))
    end
end

@testset "check_info!" begin
    A_nan = rand(Float32, n, n)
    A_nan[3, 4] = NaN
    gesvd_nan() = cuSOLVER.gesvd!('S', 'S', CuMatrix(A_nan))

    # a task started outside of the scope isn't affected by it
    start, done = Channel{Nothing}(1), Channel{Nothing}(1)
    outside = Threads.@spawn begin
        take!(start)
        try
            gesvd_nan()
            false
        catch err
            err isa LAPACKException
        finally
            put!(done, nothing)
        end
    end

    cuSOLVER.check_info!(false) do
        @test gesvd_nan() isa Tuple
        @test_throws LAPACKException cuSOLVER.gesvd!('S', 'S', CuMatrix(A_nan); check=true)

        # covers LinearAlgebra functions and spawned tasks
        @test svd(CuMatrix(A_nan)) isa SVD
        @test fetch(Threads.@spawn gesvd_nan()) isa Tuple

        put!(start, nothing)
        take!(done)
        @test fetch(outside)

        cuSOLVER.check_info!(true) do
            @test_throws LAPACKException gesvd_nan()
        end
        @test gesvd_nan() isa Tuple
    end
    @test_throws LAPACKException gesvd_nan()
    @test_throws LAPACKException svd(CuMatrix(A_nan))
end
