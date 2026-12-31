# an application that launches kernels and copies arrays, compiled into a trimmed executable
# (`juliac --trim=safe`), which compiles its kernels while building it. without a GPU, it
# only checks that it starts.
module TrimTest

using CUDACore
using KernelAbstractions

function increment!(a)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(a)
        @inbounds a[i] += 1f0
    end
    return
end

function scale!(a, x)
    i = threadIdx().x
    if i <= length(a)
        @inbounds a[i] *= x
    end
    return
end

function kernels()
    host = Float32.(1:1000)
    a = CuArray(host)
    @cuda threads=256 blocks=cld(length(a), 256) increment!(a)
    ok = true
    # options that aren't constant, at a single launch site
    for maxthreads in (128, 64, 128)
        kernel = @cuda launch=false maxthreads=maxthreads always_inline=true scale!(a, 2f0)
        ok &= CUDACore.maxthreads(kernel) == maxthreads
        kernel(a, 2f0; threads=maxthreads)
    end
    expected = host .+ 1f0
    expected[1:128] .*= 4f0
    expected[1:64] .*= 2f0
    return ok && Array(a) == expected
end

@kernel function add!(a, @Const(b))
    i = @index(Global)
    @inbounds a[i] += b[i]
end

function ka_kernels()
    backend = CUDABackend()
    a = CuArray(Float32.(1:1000))
    b = CuArray(fill(2f0, 1000))
    add!(backend)(a, b; ndrange=length(a))
    add!(backend, 64)(a, b; ndrange=length(a))
    KernelAbstractions.synchronize(backend)
    return Array(a) == Float32.(1:1000) .+ 4f0
end

function broadcasts()
    a = CuArray(Float32.(1:1000))
    b = CuArray(fill(3f0, 1000))
    a .+= 1f0
    return Array(a .* 2f0 .+ b) == (Float32.(1:1000) .+ 1f0) .* 2f0 .+ 3f0
end

function copies()
    host = collect(1:1000)
    a = CuArray(host)
    b = similar(a)
    copyto!(b, a)
    c = copy(b)
    partial = zeros(Int, 10)
    copyto!(partial, 1, c, 991, 10)
    ok = Array(c) == host && partial == host[991:1000]
    CUDACore.unsafe_free!(a)
    CUDACore.unsafe_free!(b)
    c = nothing
    GC.gc(true)
    return ok
end

function check(name::String, ok::Bool)
    println(Core.stdout, name, ok ? ": passed" : ": failed")
    return ok
end

function (@main)(args::Vector{String})
    if !CUDACore.functional()
        println(Core.stdout, "no CUDA device")
        return 0
    end
    ok = check("kernels", kernels())
    ok &= check("KernelAbstractions", ka_kernels())
    ok &= check("broadcasts", broadcasts())
    ok &= check("copies", copies())
    return ok ? 0 : 1
end

end
