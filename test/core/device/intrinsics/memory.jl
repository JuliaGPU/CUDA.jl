

# a composite type to test for more complex element types
@eval struct RGB{T}
    r::T
    g::T
    b::T
end

n = 256

@testset "constructors" begin
    # static
    @on_device CuStaticSharedArray(Float32, 1)
    @on_device CuStaticSharedArray(Float32, (1,2))
    @on_device CuStaticSharedArray(Tuple{Float32, Float32}, 1)
    @on_device CuStaticSharedArray(Tuple{Float32, Float32}, (1,2))
    @on_device CuStaticSharedArray(Tuple{RGB{Float32}, UInt32}, 1)
    @on_device CuStaticSharedArray(Tuple{RGB{Float32}, UInt32}, (1,2))

    # dynamic
    @on_device shmem=sizeof(Float32) CuDynamicSharedArray(Float32, 1)
    @on_device shmem=sizeof(Float32)*2 CuDynamicSharedArray(Float32, (1, 2))
    @on_device shmem=sizeof(Tuple{Float32, Float32}) CuDynamicSharedArray(Tuple{Float32, Float32}, 1)
    @on_device shmem=sizeof(Tuple{Float32, Float32})*2 CuDynamicSharedArray(Tuple{Float32, Float32}, (1,2))
    @on_device shmem=sizeof(Tuple{RGB{Float32}, UInt32}) CuDynamicSharedArray(Tuple{RGB{Float32}, UInt32}, 1)
    @on_device shmem=sizeof(Tuple{RGB{Float32}, UInt32})*2 CuDynamicSharedArray(Tuple{RGB{Float32}, UInt32}, (1,2))

    # dynamic with offset
    @on_device shmem=sizeof(Float32)+8 CuDynamicSharedArray(Float32, 1, 8)
    @on_device shmem=sizeof(Float32)*2+8 CuDynamicSharedArray(Float32, (1,2), 8)
    @on_device shmem=sizeof(Tuple{Float32, Float32})+8 CuDynamicSharedArray(Tuple{Float32, Float32}, 1, 8)
    @on_device shmem=sizeof(Tuple{Float32, Float32})*2+8 CuDynamicSharedArray(Tuple{Float32, Float32}, (1,2), 8)
    @on_device shmem=sizeof(Tuple{RGB{Float32}, UInt32})+8 CuDynamicSharedArray(Tuple{RGB{Float32}, UInt32}, 1, 8)
    @on_device shmem=sizeof(Tuple{RGB{Float32}, UInt32})*2+8 CuDynamicSharedArray(Tuple{RGB{Float32}, UInt32}, (1,2), 8)

    # isbits union arrays
    @on_device CuStaticSharedArray(Union{Missing,Int}, 1)
    @on_device shmem=sizeof(Int)+1 CuDynamicSharedArray(Union{Missing,Int}, 1)

    # non-Int dimensions
    @on_device CuStaticSharedArray(Float32, 0x1)
    @on_device CuStaticSharedArray(Float32, (Int32(1), 0x2))
    @on_device shmem=sizeof(Float32) CuDynamicSharedArray(Float32, 0x1)
    @on_device shmem=sizeof(Float32)*2 CuDynamicSharedArray(Float32, (Int32(1), 0x2))
end

@testset "construction on the host" begin
    # shared memory only exists while a kernel is executing (#1047)
    @test_throws ErrorException CuStaticSharedArray(Float32, 1)
    @test_throws ErrorException CuStaticSharedArray(Float32, (1,2))
    @test_throws ErrorException CuDynamicSharedArray(Float32, 1)
    @test_throws ErrorException @inbounds CuDynamicSharedArray(Float32, (1,2))
end


@testset "dynamic shmem" begin

@testset "statically typed" begin
    function kernel(d, n)
        t = threadIdx().x
        tr = n-t+1

        s = CuDynamicSharedArray(Float32, n)
        s[t] = d[t]
        sync_threads()
        d[t] = s[tr]

        return
    end

    a = rand(Float32, n)
    d_a = CuArray(a)

    @cuda threads=n shmem=n*sizeof(Float32) kernel(d_a, n)
    @test reverse(a) == Array(d_a)
end

@testset "parametrically typed" begin
    @testset for T in [Int32, Int64, Float16, Float32, Float64]
        function kernel(d::CuDeviceArray{T}, n) where {T}
            t = threadIdx().x
            tr = n-t+1

            s = CuDynamicSharedArray(T, n)
            s[t] = d[t]
            sync_threads()
            d[t] = s[tr]

            return
        end

        a = rand(T, n)
        d_a = CuArray(a)

        @cuda threads=n shmem=n*sizeof(T) kernel(d_a, n)
        @test reverse(a) == Array(d_a)
    end
end

@testset "alignment" begin
    # bug: used to generate align=12, which is invalid (non pow2)
    function kernel(v0::T, n) where {T}
        shared = CuDynamicSharedArray(T, n)
        @inbounds shared[Cuint(1)] = v0
        return
    end

    n = 32
    typ = typeof((0f0, 0f0, 0f0))
    @cuda shmem=n*sizeof(typ) kernel((0f0, 0f0, 0f0), n)
end

end


@testset "static shmem" begin

@testset "statically typed" begin
    function kernel(d, n)
        t = threadIdx().x
        tr = n-t+1

        s = CuStaticSharedArray(Float32, 1024)
        s2 = CuStaticSharedArray(Float32, 1024)  # catch aliasing

        s[t] = d[t]
        s2[t] = 2*d[t]
        sync_threads()
        d[t] = s[tr]

        return
    end

    a = rand(Float32, n)
    d_a = CuArray(a)

    @cuda threads=n kernel(d_a, n)
    @test reverse(a) == Array(d_a)
end

@testset "parametrically typed" begin
    @testset for typ in [Int32, Int64, Float16, Float32, Float64]
        function kernel(d::CuDeviceArray{T}, n) where {T}
            t = threadIdx().x
            tr = n-t+1

            s = CuStaticSharedArray(T, 1024)
            s2 = CuStaticSharedArray(T, 1024)  # catch aliasing

            s[t] = d[t]
            s2[t] = d[t]
            sync_threads()
            d[t] = s[tr]

            return
        end

        a = rand(typ, n)
        d_a = CuArray(a)

        @cuda threads=n kernel(d_a, n)
        @test reverse(a) == Array(d_a)
    end
end

@testset "alignment" begin
    # bug: used to generate align=12, which is invalid (non pow2)
    function kernel(v0::T) where {T}
        shared = CUDA.CuStaticSharedArray(T, 32)
        @inbounds shared[Cuint(1)] = v0
        return
    end

    @cuda kernel((0f0, 0f0, 0f0))
end

@testset "isbits unions" begin
    # the elements of this union are padded from 12 to 16 bytes
    function kernel(a, b)
        i = threadIdx().x
        s = CuStaticSharedArray(Union{Int64,NTuple{3,Int32}}, 4)
        t = CuStaticSharedArray(Int32, 4)
        t[i] = -1
        sync_threads()
        s[i] = isodd(i) ? Int64(i) : (Int32(i), Int32(i), Int32(i))
        sync_threads()
        a[i] = s[i]
        b[i] = t[i]
        return
    end

    a = CuArray{Union{Int64,NTuple{3,Int32}}}(undef, 4)
    b = CuArray{Int32}(undef, 4)
    @cuda threads=4 kernel(a, b)
    @test Array(a) == [1, (2, 2, 2), 3, (4, 4, 4)]
    @test all(==(-1), Array(b))

    # where the arrays end up is up to the compiler, so also check the allocation:
    # 4 elements of 16 bytes and 4 selector bytes
    ptx = sprint(io -> CUDA.@device_code_ptx io=io @cuda launch=false kernel(a, b))
    @test occursin(r"\.shared .*\[68\];", ptx)
end

end


@testset "dynamic shmem consisting of multiple arrays" begin

# common use case 1: dynamic shmem consists of multiple homogeneous arrays
#                    -> split using `view`
@testset "homogeneous" begin
    function kernel(a, b, n)
        t = threadIdx().x
        tr = n-t+1

        s = CuDynamicSharedArray(eltype(a), 2*n)

        sa = view(s, 1:n)
        sa[t] = a[t]
        sync_threads()
        a[t] = sa[tr]

        sb = view(s, n+1:2*n)
        sb[t] = b[t]
        sync_threads()
        b[t] = sb[tr]

        return
    end

    a = rand(Float32, n)
    d_a = CuArray(a)

    b = rand(Float32, n)
    d_b = CuArray(b)

    @cuda threads=n shmem=2*n*sizeof(Float32) kernel(d_a, d_b, n)
    @test reverse(a) == Array(d_a)
    @test reverse(b) == Array(d_b)
end

# common use case 2: dynamic shmem consists of multiple heterogeneous arrays
#                    -> construct using pointer offset
@testset "heterogeneous" begin
    function kernel(a, b, n)
        t = threadIdx().x
        tr = n-t+1

        sa = CuDynamicSharedArray(eltype(a), n)
        sa[t] = a[t]
        sync_threads()
        a[t] = sa[tr]

        sb = CuDynamicSharedArray(eltype(b), n, n*sizeof(eltype(a)))
        sb[t] = b[t]
        sync_threads()
        b[t] = sb[tr]

        return
    end

    a = rand(Float32, n)
    d_a = CuArray(a)

    b = rand(Int64, n)
    d_b = CuArray(b)

    @cuda threads=n shmem=(n*sizeof(Float32) + n*sizeof(Int64)) kernel(d_a, d_b, n)
    @test reverse(a) == Array(d_a)
    @test reverse(b) == Array(d_b)
end

# the selector bytes of an array of isbits unions follow its data
@testset "isbits unions" begin
    function kernel(a, b)
        i = threadIdx().x
        sa = CuDynamicSharedArray(Union{Int64,NTuple{3,Int32}}, 4)
        sb = CuDynamicSharedArray(Int32, 4, sizeof(sa) + length(sa))
        sb[i] = -1
        sync_threads()
        sa[i] = isodd(i) ? Int64(i) : (Int32(i), Int32(i), Int32(i))
        sync_threads()
        a[i] = sa[i]
        b[i] = sb[i]
        return
    end

    a = CuArray{Union{Int64,NTuple{3,Int32}}}(undef, 4)
    b = CuArray{Int32}(undef, 4)
    @cuda threads=4 shmem=4*16+4+4*sizeof(Int32) kernel(a, b)
    @test Array(a) == [1, (2, 2, 2), 3, (4, 4, 4)]
    @test all(==(-1), Array(b))

    # the bounds check accounts for the padding of the elements and their selector bytes
    # (exceptions occasionally hang under compute-sanitizer)
    if !sanitize
        function bounds_kernel()
            CuDynamicSharedArray(Union{Int64,NTuple{3,Int32}}, 4)
            return
        end
        @test_throws CUDACore.KernelException begin
            @cuda shmem=4*12+4 bounds_kernel()
            synchronize()
        end
    end
end

end

@testset "malloc" begin
    function kernel(a)
        ptr = reinterpret(Ptr{Int32}, CUDA.malloc(Csize_t(sizeof(Int32))))
        unsafe_store!(ptr, a[1] + Int32(1))
        a[1] = unsafe_load(ptr)
        return
    end

    a = CuArray(Int32[41])
    @cuda kernel(a)
    @test Array(a) == [42]

    # on the host, this would call the C library's `malloc`
    @test_throws ErrorException CUDA.malloc(Csize_t(4))
end
