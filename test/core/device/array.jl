@testset "constructors" begin
    T = Float32
    for (I1,I2) in [(Int, Int), (Int32, Int32), (Int32, Int64), (UInt8, UInt8), (UInt32, Int16)]
        a = I1(1)
        b = I2(2)

        dp = reinterpret(Core.LLVMPtr{T,AS.Generic}, C_NULL)

        CuDeviceArray{T,1,AS.Generic}(dp, (b,))
        @test_throws MethodError CuDeviceArray{T,1,AS.Generic}(dp, (a,b))
        @test_throws MethodError CuDeviceArray{T,2,AS.Shared}(dp, (a,b))
        @test_throws MethodError CuDeviceArray{T,2,AS.Generic}(dp, (b,))
        A = CuDeviceArray{T,2,AS.Generic}(dp, (a,b))
        @test size(A) === (1, 2)
        @test length(A) === 2
        A = CuDeviceArray{T,2,AS.Generic}(dp, (a,b), I1(64))
        @test size(A) === (1, 2)
        @test A.maxsize === 64

        # type aliases
        CuDeviceVector{T,AS.Generic}(dp, (b,))
        CuDeviceMatrix{T,AS.Generic}(dp, (a,b))
    end
end

@testset "basics" begin     # argument passing, get and setindex, length
    dims = (16, 16)
    len = prod(dims)

    function kernel(input::CuDeviceArray{Float32}, output::CuDeviceArray{Float32})
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x

        if i <= length(input)
            output[i] = Float64(input[i])   # force conversion upon setindex!
        end

        return
    end

    input = round.(rand(Float32, dims) * 100)

    input_dev = CuArray(input)
    output_dev = CuArray(input)

    @test cudaconvert(input_dev) isa CuDeviceArray
    @test_throws ErrorException cudaconvert(input_dev)[1]
    @test_throws ErrorException cudaconvert(input_dev)[1, 1]

    @cuda threads=len kernel(input_dev, output_dev)
    output = Array(output_dev)
    @test input ≈ output
end

@testset "iteration" begin     # argument passing, get and setindex, length
    dims = (16, 16)
    function kernel(input::CuDeviceArray{T}, output::CuDeviceArray{T}) where {T}
        acc = zero(T)
        for elem in input
            acc += elem
        end
        output[1] = acc
        return
    end

    input = round.(rand(Float32, dims) * 100)

    input_dev = CuArray(input)
    output_dev = CuArray(Float32[0])

    @cuda kernel(input_dev, output_dev)
    output = Array(output_dev)
    @test sum(input) ≈ output[1]
end

@testset "bounds checking" begin
    @testset "multidimensional indices" begin
        # every index is checked against its dimension, not only the linearized index.
        # these checks happen before the (device-only) memory access, so work on the host.
        A = cudaconvert(CuArray{Float32}(undef, 2, 3))
        @test_throws BoundsError A[3, 1]    # linearizes to 3, which is in bounds
        @test_throws BoundsError A[0, 2]    # linearizes to 2
        @test_throws BoundsError A[CartesianIndex(3, 1)]
        @test_throws BoundsError A[1, 0x4]
        @test_throws BoundsError A[1, 1, 2]
        @test_throws BoundsError (A[3, 1] = 1)
        @test_throws ErrorException A[2, 3]
        @test_throws ErrorException A[2, 3, 1]
        @test_throws ErrorException A[CartesianIndex(2, 3)]
    end

    @testset "#313" begin
        kernel = dest -> (dest[1] = 1; nothing)
        tt = Tuple{SubArray{Float64,2,CuDeviceArray{Float64,2,AS.Global},
                            Tuple{UnitRange{Int64},UnitRange{Int64}},false}}
        @test @filecheck CUDA.code_llvm(tt) do dest
            @check_not "jl_invoke"
            dest[1] = 1
            nothing
        end
        # also smoke-test that PTX codegen succeeds for this signature.
        CUDA.code_ptx(devnull, kernel, tt)
    end

    # test that we don't do needless bounds checking when the kernel already does it
    # (enabled by the fact that we store `len` next to `dims`)
    for N in 1:3
        @test @filecheck CUDA.code_llvm(Tuple{CuDeviceArray{Int,N,AS.Global}}) do A
            @check_not "boundserror"
            idx = threadIdx().x
            if idx <= length(A)
                # we did our own bounds checking, so no check should be left!
                A[idx] = 1
            end
            return
        end
    end
    @test @filecheck CUDA.code_llvm(Tuple{CuDeviceArray{Int,2,AS.Global}}) do A
        @check_not "boundserror"
        i = threadIdx().x
        j = blockIdx().x
        if i <= size(A, 1) && j <= size(A, 2)
            A[i, j] = 1
        end
        return
    end
end

@testset "views" begin
    function kernel(array)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x

        _sub = view(array, 2:length(array)-1)
        if i <= length(_sub)
            _sub[i] = i
        end

        return
    end

    array = zeros(Int64, 100)
    array_dev = CuArray(array)

    sub = view(array, 2:length(array)-1)
    for i in 1:length(sub)
        sub[i] = i
    end

    @cuda threads=100 kernel(array_dev)
    @test array == Array(array_dev)
end

@testset "reshape" begin
    function kernel(array)
        i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
        j = (blockIdx().y-1i32) * blockDim().y + threadIdx().y

        _array2d = reshape(array, 10, 10)
        _array2d[i,j] = i + (j-1)*size(_array2d,1)

        return
    end

    array = zeros(Int64, 100)
    array_dev = CuArray(array)

    array2d = reshape(array, 10, 10)
    for i in 1:size(array2d,1), j in 1:size(array2d,2)
        array2d[i,j] = i + (j-1)*size(array2d,1)
    end

    @cuda threads=(10, 10) kernel(array_dev)
    @test array == Array(array_dev)
end

@testset "reshape of view" begin
    function kernel(out, data, n)
        i = threadIdx().x
        if i <= n * n
            mat = reshape(@view(data[1:n*n]), (n, n))
            out[i] = mat[i]
        end
        return
    end

    n = 4
    data = CuArray(Float32.(1:n*n))
    out = CUDA.zeros(Float32, n * n)

    @cuda threads=n*n kernel(out, data, n)
    @test Array(out) == Float32.(1:n*n)
end

@testset "non-Int index to unsafe_load" begin
    function kernel(a)
        a[UInt64(1)] = 1
        return
    end

    array = CUDA.zeros(1)
    @cuda kernel(array)
    @test Array(array) == [1]
end


function kernel_shmem_reinterpet_equal_size!(y)
  a = CuDynamicSharedArray(Float32, (blockDim().x,))
  b = reinterpret(UInt32, a)
  a[threadIdx().x] = threadIdx().x
  b[threadIdx().x] += 1
  y[threadIdx().x] = a[threadIdx().x]
  return
end

function shmem_reinterpet_equal_size()
  threads = 4
  y = CUDA.zeros(threads)
  shmem = sizeof(Float32) * threads
  @cuda(
    threads = threads,
    blocks = 1,
    shmem = shmem,
    kernel_shmem_reinterpet_equal_size!(y)
  )
  return y
end

@testset "vectorized element accesses" begin
  function kernel(y, x)
    i = threadIdx().x
    @inbounds y[i] = x[i]
    return
  end
  for (T, insts) in ((ComplexF32, r"ld\.global\.b64|ld\.global\.v2\.b32"),
                     (NTuple{4,Float32}, r"ld\.global\.v2\.b64|ld\.global\.v4\.b32"))
    ptx = sprint(io -> CUDA.code_ptx(io, kernel, Tuple{CuDeviceVector{T,AS.Global},
                                                       CuDeviceVector{T,AS.Global}}))
    @test occursin(insts, ptx)
  end

  # a global array reinterpreted on the device may not be aligned for the new type
  function kernel_reinterpret(y, x)
    @inbounds y[] = reinterpret(ComplexF32, x)[1]
    return
  end
  x = CuArray(Float32[1, 2, 3])
  y = CUDA.zeros(ComplexF32)
  @cuda kernel_reinterpret(y, view(x, 1:2))
  @test Array(y)[] == 1 + 2im
  @test_throws CUDACore.KernelException begin
    @cuda kernel_reinterpret(y, view(x, 2:3))
    synchronize()
  end
end

@testset "reinterpret to a stronger alignment" begin
  function kernel(y, offset)
    a = CuDynamicSharedArray(Float32, 2, offset)
    b = reinterpret(Float64, a)
    @inbounds b[1] = 42
    @inbounds y[] = b[1]
    return
  end
  y = CUDA.zeros(Float64)
  @cuda shmem=16 kernel(y, 8)
  @test Array(y)[] == 42
  @test_throws CUDACore.KernelException begin
    @cuda shmem=16 kernel(y, 4)
    synchronize()
  end
end

@testset "reinterpret shmem: equal size" begin
  gpu = shmem_reinterpet_equal_size()
  a = zeros(Float32, length(gpu))
  b = reinterpret(UInt32, a)
  a .= 1:length(b)
  b .+= 1
  @test collect(gpu) == a
end

function kernel_shmem_reinterpet_smaller_size!(y)
  a = CuDynamicSharedArray(UInt128, (blockDim().x,))
  i = threadIdx().x
  p = i + i * im
  q = i - i * im
  b = reinterpret(typeof(p), a)
  b[1 + 2 * (threadIdx().x - 1i32)] = p
  b[2 + 2 * (threadIdx().x - 1i32)] = q
  y[threadIdx().x] = a[threadIdx().x]
  return
end

function shmem_reinterpet_smaller_size()
  threads = 4
  y = CUDA.zeros(UInt128, threads)
  shmem = sizeof(UInt128) * threads
  @cuda(
    threads = threads,
    blocks = 1,
    shmem = shmem,
    kernel_shmem_reinterpet_smaller_size!(y)
  )
  return y
end

@testset "reinterpret shmem: smaller size" begin
  gpu = shmem_reinterpet_smaller_size()
  n = length(gpu)
  a = zeros(UInt128, n)
  p(i) = Int32(i) + Int32(i) * im
  q(i) = Int32(i) - Int32(i) * im
  b = reinterpret(typeof(p(0)), a)
  b[1:2:end] .= p.(1:n)
  b[2:2:end] .= q.(1:n)
  @test collect(gpu) == a
end

function kernel_shmem_reinterpet_larger_size!(y)
  a = CuDynamicSharedArray(Float32, (4 * blockDim().x,))
  b = reinterpret(UInt128, a)
  a[1 + 4 * (threadIdx().x - 1i32)] = threadIdx().x
  a[2 + 4 * (threadIdx().x - 1i32)] = threadIdx().x * 2
  a[3 + 4 * (threadIdx().x - 1i32)] = threadIdx().x * 3
  a[4 + 4 * (threadIdx().x - 1i32)] = threadIdx().x * 4
  y[threadIdx().x] = b[threadIdx().x]
  return
end

function shmem_reinterpet_larger_size()
  threads = 4
  y = CUDA.zeros(UInt128, threads)
  shmem = sizeof(UInt128) * threads
  @cuda(
    threads = threads,
    blocks = 1,
    shmem = shmem,
    kernel_shmem_reinterpet_larger_size!(y)
  )
  return y
end

@testset "reinterpret shmem: larger size" begin
  gpu = shmem_reinterpet_larger_size()
  n = length(gpu)
  b = zeros(UInt128, n)
  a = reinterpret(Float32, b)
  a[1:4:end] .= 1:n
  a[2:4:end] .= (1:n) .* 2
  a[3:4:end] .= (1:n) .* 3
  a[4:4:end] .= (1:n) .* 4
  @test collect(gpu) == b
end
