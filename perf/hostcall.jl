# hostcall: calling host functions from kernels

group = addgroup!(SUITE, "hostcall")

hostcall_identity(x::Int) = x

# launch overhead of a kernel that can call host functions (but doesn't)
function hostcall_launch_kernel(out, flag)
    if flag
        out[1] = @hostcall hostcall_identity(1)::Int
    end
    return
end
out = CUDA.zeros(Int, 1)
group["launch"] = @benchmarkable @cuda hostcall_launch_kernel($out, false)

# one collective request per warp, invoking the handler for every participating lane
function hostcall_blocking_kernel(out)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    out[i] = @hostcall hostcall_identity(Int(i))::Int
    return
end
out1 = CUDA.zeros(Int, 32)
group["blocking_1warp"] = @async_benchmarkable @cuda threads=32 hostcall_blocking_kernel($out1)
out512 = CUDA.zeros(Int, 32 * 512)
group["blocking_512warps"] = @async_benchmarkable @cuda threads=256 blocks=64 hostcall_blocking_kernel($out512)

# asynchronous calls, handled by synchronize()
function hostcall_async_kernel(out)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    @hostcall async=true hostcall_identity(Int(i))
    return
end
group["async_1warp"] = @async_benchmarkable @cuda threads=32 hostcall_async_kernel($out1)
group["async_512warps"] = @async_benchmarkable @cuda threads=256 blocks=64 hostcall_async_kernel($out512)

# `println` in kernels: one line per thread, formatted on the host (output discarded)
function hostcall_print_kernel()
    println("thread ", threadIdx().x, " of ", blockDim().x)
    return
end
group["print_1warp"] = @benchmarkable redirect_stdout(devnull) do
    CUDA.@sync blocking=true @cuda threads=32 hostcall_print_kernel()
end
