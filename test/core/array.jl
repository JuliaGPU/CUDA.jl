using LinearAlgebra
using ChainRulesCore: add!!, is_inplaceable_destination

@testset "constructors" begin
  let xs = CuArray{Int}(undef, 2, 3)
    # basic properties
    @test device(xs) == device()
    @test context(xs) == context()
    @test collect(CuArray([1 2; 3 4])) == [1 2; 3 4]
    @test collect(cu[1, 2, 3]) == [1, 2, 3]
    @test collect(cu([1, 2, 3])) == [1, 2, 3]
    @test testf(vec, rand(5,3))
    @test cu(1:3) === 1:3
    @test Base.elsize(xs) == sizeof(Int)
    @test pointer(CuArray{Int, 2}(xs)) != pointer(xs)

    # test aggressive conversion to Float32, but only for floats, and only with `cu`
    @test cu([1]) isa CuArray{Int}
    @test cu(Float64[1]) isa CuArray{Float32}
    @test cu(ComplexF64[1+1im]) isa CuArray{ComplexF32}
    @test Adapt.adapt(CuArray, Float64[1]) isa CuArray{Float64}
    @test Adapt.adapt(CuArray, ComplexF64[1]) isa CuArray{ComplexF64}
    @test Adapt.adapt(CuArray{Float16}, Float64[1]) isa CuArray{Float16}
  end

  # test pointer conversions
  let xs = CuVector{Int,CUDA.DeviceMemory}(undef, 1)
    @test_throws ArgumentError Base.unsafe_convert(Ptr{Int}, xs)
    @test_throws ArgumentError Base.unsafe_convert(Ptr{Float32}, xs)
  end

  @test collect(CUDA.zeros(2, 2)) == zeros(Float32, 2, 2)
  @test collect(CUDA.ones(2, 2)) == ones(Float32, 2, 2)

  @test collect(CUDA.fill(0, 2, 2)) == zeros(Float32, 2, 2)
  @test collect(CUDA.fill(1, 2, 2)) == ones(Float32, 2, 2)

  # undef with various forms of dims
  let xs = CuArray{Int, 1, CUDA.DeviceMemory}(undef, (64,))
    @test size(xs) == (64,)
  end
  let xs = CuArray{Int, 1, CUDA.DeviceMemory}()
    @test size(xs) == (0,)
  end
  # cu with too many memory types
  @test_throws ArgumentError("Can only specify one of `device`, `unified`, or `host`") cu([1]; device=true, host=true)
  let
    @gensym typnam
    typ = @eval begin
      struct $typnam
        content::Int
      end
      Base.zero(::Type{$typnam}) = $typnam(1)
      Base.one(::Type{$typnam}) = $typnam(2)
      $typnam
    end
    @test collect(CUDA.zeros(typ, 2, 2)) == zeros(typ, 2, 2)
    @test collect(CUDA.ones(typ, 2, 2)) == ones(typ, 2, 2)
  end

  # converting the eltype of a device array
  let a = rand(Float32, 4, 5), xs = CuArray(a)
    for T in (Float64, Float16, ComplexF32, Union{Nothing,Float32})
      @test CuArray{T}(xs) isa CuMatrix{T}
      @test Array(CuArray{T}(xs)) == convert(Array{T}, a)
      @test Array(convert(CuArray{T}, xs)) == convert(Array{T}, a)
    end
    @test Array(CuArray{Float64}(transpose(xs))) == Float64.(transpose(a))
    @test Array(CuArray{Float64}(view(xs, 1:2:4, 2:3))) == Float64.(a[1:2:4, 2:3])
    @test Array(CuVector{Int32}(CuArray(Float32[1, 2, 3]))) == Int32[1, 2, 3]
    @test is_unified(CuArray{Float64}(cu(a; unified=true)))
    let m = a[1:4, 1:4], xm = CuArray(m)
      for W in (Symmetric, Hermitian, UpperTriangular, LowerTriangular,
                UnitUpperTriangular, UnitLowerTriangular), T in (Float32, Float64, ComplexF32)
        @test Array(CuArray{T}(W(xm))) == convert(Array{T}, W(m))
        @test Array(convert(CuArray{T}, W(xm))) == convert(Array{T}, W(m))
      end
    end

    # without staging through the host. `@allocated` counts the whole process,
    # including other threads and finalizers run by a GC during the conversion,
    # so take the best of a few runs.
    big = CUDA.rand(Float32, 2^20)
    convert_allocs(x) = @allocated CuArray{Float64}(x)
    convert_allocs(big)
    @test minimum(_ -> convert_allocs(big), 1:5) < sizeof(big)
  end
end

mutable struct MyBadType
    a::Any
end
const MyBadType2 = Union{BigFloat, Float32}
struct MyBadType3
    a::MyBadType2
end
@testset "Bad CuArray eltype" begin
    @test_throws ErrorException CuArray{MyBadType, 1}(undef, 64)
    @test_throws ErrorException CuArray{MyBadType2, 1}(undef, 64)
    @test_throws ErrorException CuArray{MyBadType3, 1}(undef, 64)
    @test_throws ErrorException CuArray{BigFloat, 1}(undef, 64)
end

eltype_check(::Type{T}) where {T} = CUDACore.check_eltype("CuArray", T)
@testset "CuArray eltype check at compile time" begin
    # the compiler evaluates the check of a known element type, also for a struct,
    # whose field types are checked as well
    for T in (ComplexF64, NTuple{2,ComplexF32}, Tuple{Symbol,Symbol})
        ci, _ = only(code_typed(eltype_check, Tuple{Type{T}}))
        # coverage runs, as on CI, keep a marker statement per covered line
        code = filter(st -> !Meta.isexpr(st, :code_coverage_effect), ci.code)
        @test code == Any[Core.ReturnNode(nothing)]
    end
end

@testset "synchronization" begin
  a = CUDA.zeros(2, 2)
  synchronize(a)
  CUDA.enable_synchronization!(a, false)
  CUDA.enable_synchronization!(a)
end

function slow_sum(out, a, cycles)
    t0 = clock(UInt64)
    while clock(UInt64) - t0 < cycles end
    acc = 0
    for x in a
        acc += x
    end
    out[] = acc
    return
end

@testset "unaligned arrays" begin
    a = CuArray{Float32}(undef, 2)
    GC.@preserve a begin
        b = unsafe_wrap(CuArray, pointer(a) + 2, 1)
        @test_throws ["at address 0x", "requires 4-byte alignment"] cudaconvert(b)
    end
end

@testset "unsafe_wrap" begin
    # isbits unions keep selector bytes past the wrapped memory
    let a = CuArray(Union{Int,Nothing}[1, nothing])
        @test_throws ArgumentError unsafe_wrap(CuArray, pointer(a), 2)
    end
    let a = cu(Union{Int,Nothing}[1, nothing]; unified=true)
        @test_throws ArgumentError unsafe_wrap(Array, a)
    end

    # managed memory -> CuArray
    for a in [cu([1]; device=true), cu([1]; unified=true)]
        p = pointer(a)
        for AT in [CuArray, CuArray{Int}, CuArray{Int,1}, typeof(a)],
            b in [unsafe_wrap(AT, p, 1), unsafe_wrap(AT, p, (1,))]
            @test typeof(b) == typeof(a)
            @test pointer(b) == p
            @test size(b) == (1,)
        end
    end

    # managed memory -> Array
    let a = cu([1]; unified=true)
        p = pointer(a)
        for AT in [Array, Array{Int}, Array{Int,1}],
            b in [unsafe_wrap(AT, p, 1), unsafe_wrap(AT, p, (1,)), unsafe_wrap(AT, a)]
            @test typeof(b) == Array{Int,1}
            @test pointer(b) == reinterpret(Ptr{Int}, p)
            @test size(b) == (1,)
        end
    end
    let a = cu([1]; device=true)
        p = pointer(a)
        @test_throws ArgumentError("Can only create a CPU array object from a unified or host CUDA array") unsafe_wrap(Array, p, 1)
    end

    # unmanaged memory -> CuArray
    # note that the device-side pointer may differ from the host one (i.e., on Tegra)
    let
        # wrapping system memory as host memory registers it with the driver, which
        # not every device supports (e.g. the Jetson Nano)
        can_register = attribute(device(), CUDA.DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED) != 0

        # automatic memory selection
        if CUDA.supports_hmm(device()) || can_register
            for AT in [CuArray, CuArray{Int}, CuArray{Int,1}],
                f in [a->unsafe_wrap(AT, pointer(a), 1),
                      a->unsafe_wrap(AT, pointer(a), (1,)),
                      a->unsafe_wrap(AT, a)]
                a = [1]
                b = f(a)

                @test typeof(b) <: CuArray{Int,1}
                @test size(b) == (1,)
                @test Array(b) == a
            end
        end

        # host memory
        if can_register
            for AT in [CuArray{Int,1,CUDA.HostMemory}],
                f in [a->unsafe_wrap(AT, pointer(a), 1),
                      a->unsafe_wrap(AT, pointer(a), (1,)),
                      a->unsafe_wrap(AT, a)]
                a = [1]
                b = f(a)

                @test typeof(b) <: CuArray{Int,1,CUDA.HostMemory}
                @test size(b) == (1,)
                @test Array(b) == a
            end
        end

        # unified memory (requires HMM)
        if CUDA.supports_hmm(device())
          for AT in [CuArray{Int,1,CUDA.UnifiedMemory}],
              f in [a->unsafe_wrap(AT, pointer(a), 1),
                    a->unsafe_wrap(AT, pointer(a), (1,)),
                    a->unsafe_wrap(AT, a)]
              a = [1]
              b = f(a)

              @test typeof(b) <: CuArray{Int,1,CUDA.UnifiedMemory}
              @test size(b) == (1,)
              @test Array(b) == a
          end
        end

        # wrapping an Array keeps it alive
        memtypes = []
        CUDA.supports_hmm(device()) && push!(memtypes, CUDA.UnifiedMemory)
        can_register && push!(memtypes, CUDA.HostMemory)
        for M in memtypes
            b = unsafe_wrap(CuArray{Int,1,M}, collect(1:1024))
            GC.gc(true)
            @test Array(b) == 1:1024
            b .+= 1
            @test Array(b) == 2:1025

            # also by arrays derived from the wrapper
            b = reshape(unsafe_wrap(CuArray{Int,1,M}, collect(1:1024)), 32, 32)
            GC.gc(true)
            @test vec(Array(b)) == 1:1024
        end

        # freeing the wrapper doesn't wait for the GPU, but the Array is kept alive (and
        # registered) until the work on it has finished. errors while releasing are only
        # logged, so check for those too.
        function launch_on_wrapped(out, M; stream=stream())
            a = collect(1:1024)
            b = unsafe_wrap(CuArray{Int,1,M}, a)
            @cuda stream=stream slow_sum(out, b, 500_000_000)
            CUDA.unsafe_free!(b)
            return
        end
        # allocate and fill arrays of the same size, which would overwrite freed memory
        function churn()
            for _ in 1:10
                GC.gc(true)
                fill!(Vector{Int}(undef, 1024), 0)
            end
        end
        for M in memtypes
            @test_logs min_level=Base.CoreLogging.Error begin
                # the kernel's output is written to wrapped host memory
                outh = [0]
                out = unsafe_wrap(CuArray{Int,1,M}, outh)
                launch_on_wrapped(out, M)
                churn()
                synchronize()
                @test outh[] == sum(1:1024)

                # an Array whose wrapper has been freed can be wrapped again right away
                a = collect(1:1024)
                b = unsafe_wrap(CuArray{Int,1,M}, a)
                @cuda slow_sum(out, b, 500_000_000)
                CUDA.unsafe_free!(b)
                b = unsafe_wrap(CuArray{Int,1,M}, a)
                @test Array(b) == 1:1024

                # also when the stream the work was submitted to has been destroyed since
                outh[] = 0
                s = CuStream()
                launch_on_wrapped(out, M; stream=s)
                finalize(s)
                churn()
                device_synchronize()
                @test outh[] == sum(1:1024)
            end
        end

        # freeing a wrapper while another stream is being captured, here by the task that
        # frees it, doesn't affect that capture
        for M in memtypes
            @test_logs min_level=Base.CoreLogging.Error begin
                outh = [0]
                out = unsafe_wrap(CuArray{Int,1,M}, outh)
                a = collect(1:1024)
                wrapped = Channel(1)
                finish = Channel(1)
                t = @async begin
                    b = unsafe_wrap(CuArray{Int,1,M}, a)
                    @cuda slow_sum(out, b, 500_000_000)
                    put!(wrapped, b)
                    take!(finish)
                end
                b = take!(wrapped)
                c = CUDA.zeros(Int, 1)
                graph = CUDA.capture() do
                    CUDA.unsafe_free!(b)
                    c .+= 1
                end
                put!(finish, nothing)
                wait(t)
                CUDA.launch(CUDA.instantiate(graph))
                @test Array(c) == [1]
                device_synchronize()
                @test outh[] == sum(1:1024)

                # also when the stream the work was submitted to has been destroyed since
                outh[] = 0
                b = unsafe_wrap(CuArray{Int,1,M}, a)
                s = CuStream()
                @cuda stream=s slow_sum(out, b, 500_000_000)
                finalize(s)
                graph = CUDA.capture() do
                    CUDA.unsafe_free!(b)
                    c .+= 1
                end
                @test graph !== nothing
                device_synchronize()
                @test outh[] == sum(1:1024)
                @test Array(unsafe_wrap(CuArray{Int,1,M}, a)) == 1:1024
            end
        end

        # the same holds when the GC frees the wrapper
        function launch_and_drop(outh, M)
            a = collect(1:1024)
            out = unsafe_wrap(CuArray{Int,1,M}, outh)
            b = unsafe_wrap(CuArray{Int,1,M}, a)
            @cuda slow_sum(out, b, 500_000_000)
            return
        end
        for M in memtypes
            outh = [0]
            launch_and_drop(outh, M)
            churn()
            synchronize()
            @test outh[] == sum(1:1024)
        end
    end

    # errors
    let a = cu([1]; device=true)
        @test_throws ArgumentError unsafe_wrap(Array, a)
    end
    let a = [1]
        @test_throws ArgumentError unsafe_wrap(CuArray{Int,1,CUDA.DeviceMemory}, a)
    end

    # some actual operations
    let buf = CUDA.alloc(CUDA.HostMemory, sizeof(Int), CUDA.MEMHOSTALLOC_DEVICEMAP)
        gpu_ptr = convert(CuPtr{Int}, buf)
        gpu_arr = unsafe_wrap(CuArray, gpu_ptr, 1)
        gpu_arr .= 42

        synchronize()

        cpu_ptr = convert(Ptr{Int}, buf)
        cpu_arr = unsafe_wrap(Array, cpu_ptr, 1)
        @test cpu_arr == [42]
    end

    # symbols and tuples thereof
    let a = CuArray([:a])
      b = unsafe_wrap(CuArray, pointer(a), 1)
      @test typeof(b) <: CuArray{Symbol,1}
      @test size(b) == (1,)
    end
    let a = CuArray([(:a,:b)])
      b = unsafe_wrap(CuArray, pointer(a), 1)
      @test typeof(b) <: CuArray{Tuple{Symbol,Symbol},1}
      @test size(b) == (1,)
    end
end

@testset "adapt" begin
  A = rand(Float32, 3, 3)
  dA = CuArray(A)
  @test Adapt.adapt(Array, dA) == A
  @test Adapt.adapt(CuArray, A) isa CuArray
  @test Array(Adapt.adapt(CuArray, A)) == A

  @test Adapt.adapt(CuArray{Float64}, A) isa CuArray{Float64}
  @test Adapt.adapt(CuArray{Float64,2}, A) isa CuArray{Float64,2}
  @test Adapt.adapt(CuArray{Float64,2, CUDA.UnifiedMemory}, A) isa CuArray{Float64,2, CUDA.UnifiedMemory}

  # unspecified type parameters are taken from the source array (JuliaGPU/Metal.jl#363)
  M = CUDACore.default_memory
  @test Adapt.adapt(CuMatrix, [1 2;3 4]) isa CuArray{Int, 2, M}
  @test Adapt.adapt(CuArray{<:Any, <:Any, CUDA.UnifiedMemory}, [1 2;3 4]) isa CuArray{Int, 2, CUDA.UnifiedMemory}
  @test Adapt.adapt(CuVector{<:Any, CUDA.UnifiedMemory}, [1, 2]) isa CuArray{Int, 1, CUDA.UnifiedMemory}
  @test Adapt.adapt(CuArray{Float32, <:Any, CUDA.UnifiedMemory}, [1 2;3 4]) isa CuArray{Float32, 2, CUDA.UnifiedMemory}
  @test Adapt.adapt(CuArray{Float32, 2, CUDA.UnifiedMemory}, [1 2;3 4]) isa CuArray{Float32, 2, CUDA.UnifiedMemory}
  let xs = Adapt.adapt(CuArray{<:Any, <:Any, CUDA.UnifiedMemory}, (Float32[1], Int32[1 2]))
    @test xs[1] isa CuArray{Float32, 1, CUDA.UnifiedMemory}
    @test xs[2] isa CuArray{Int32, 2, CUDA.UnifiedMemory}
  end
  @test_throws MethodError Adapt.adapt(CuVector{Float32}, [1 2;3 4])
  @test_throws ArgumentError Adapt.adapt(CuArray{<:Real}, ComplexF32[1])
  let xs = CuArray{Float32, 1, CUDA.UnifiedMemory}([1])
    @test Adapt.adapt(CuArray, xs) === xs
    @test Adapt.adapt(CuArray{Float32}, xs) === xs
    @test Adapt.adapt(CuArray{Int32}, xs) isa CuArray{Int32, 1, CUDA.UnifiedMemory}
    @test Adapt.adapt(typeof(xs), xs) === xs
    @test Adapt.adapt(CuArray{<:Any, <:Any, CUDA.DeviceMemory}, xs) isa CuArray{Float32, 1, CUDA.DeviceMemory}
  end
end

@testset "view" begin
  @test testf(rand(5)) do x
    y = x[2:4]
    y .= 1
    x
  end

  @test testf(rand(5)) do x
    y = view(x, 2:4)
    y .= 1
    x
  end

  @test testf(x->view(x, :, 1:4, 3), rand(Float32, 5, 4, 3))

  let x = CuArray(rand(Float32, 5, 4, 3))
    @test_throws BoundsError view(x, :, :, 1:10)
  end

  # bug in parentindices conversion
  let x = CuArray{Int}(undef, 1, 1)
    x[1,:] .= 42
    @test Array(x)[1,1] == 42
  end

  # bug in conversion of indices (#506)
  show(devnull, cu(view(ones(1), [1])))

  # performance loss due to Array indices
  let x = CuArray{Int}(undef, 1)
    i = [1]
    y = view(x, i)
    @test parent(y) isa CuArray
    @test parentindices(y) isa Tuple{CuArray}
  end

  @testset "GPU array source" begin
      a = rand(3)
      i = rand(1:3, 2)
      @test testf(view, a, i)
      @test testf(view, a, view(i, 2:2))
  end

  @testset "CPU array source" begin
      a = rand(3)
      i = rand(1:3, 2)
      @test testf(view, a, Ref(i))
      @test testf(view, a, Ref(view(i, 2:2)))
  end

  @testset "unmanaged view" begin
    a = CuArray([1,2,3])
    ptr = pointer(a, 2)

    b = unsafe_wrap(CuArray, ptr, 2)
    @test Array(b) == [2,3]

    c = view(b, 2:2)
    @test Array(c) == [3]
  end
end

@testset "reshape" begin
  A = [1 2 3 4
       5 6 7 8]
  gA = reshape(CuArray(A),1,8)
  _A = reshape(A,1,8)
  _gA = Array(gA)
  @test all(_A .== _gA)
  A = [1,2,3,4]
  gA = reshape(CuArray(A),4)

  @testset "unmanaged reshape" begin
    a = CuArray([1,2,3])
    ptr = pointer(a, 2)

    b = unsafe_wrap(CuArray, ptr, 2)
    @test Array(b) == [2,3]

    c = reshape(b, (1,2))
    @test Array(c) == [2 3]
  end
end

@testset "reinterpret" begin
  A = Int32[-1,-2,-3]
  dA = CuArray(A)
  dB = reinterpret(UInt32, dA)
  @test reinterpret(UInt32, A) == Array(dB)

  @test collect(reinterpret(Int32, CUDA.fill(1f0)))[] == reinterpret(Int32, 1f0)

  @testset "reinterpret of view with non-aligned offset" begin
    # reinterpreting a view to a larger element type where the byte offset
    # is not a multiple of the new element size
    a = CuArray(Float32[1,2,3,4,5,6,7,8,9])
    v = view(a, 2:7)  # offset of 1 Float32 = 4 bytes
    r = reinterpret(Float64, v)  # Float64 = 8 bytes; 4 is not a multiple of 8
    @test Array(r) == reinterpret(Float64, @view Array(a)[2:7])

    # kernels require aligned elements
    @test_throws ArgumentError r .+ 1
    @test Array(copy(r) .+ 1) == reinterpret(Float64, @view Array(a)[2:7]) .+ 1
    @test_throws ArgumentError Base.unsafe_convert(CuDeviceVector{Float64,AS.Global}, r)
    # empty arrays have no elements to access
    e = reinterpret(Float64, view(a, 2:1))
    @test isempty(cudaconvert(e))
    @test isempty(Base.unsafe_convert(CuDeviceVector{Float64,AS.Global}, e))

    # elements in global memory are aligned to their size, up to 16 bytes
    c = reinterpret(ComplexF32, view(a, 2:9))
    @test_throws ArgumentError c .+ 1
    @test Array(copy(c) .+ 1) == reinterpret(ComplexF32, @view Array(a)[2:9]) .+ 1
    @test Array(reinterpret(ComplexF32, view(a, 3:6)) .+ 1) ==
          reinterpret(ComplexF32, @view Array(a)[3:6]) .+ 1
  end

  @testset "unmanaged reinterpret" begin
    a = CuArray(Int32[-1,-2,-3])
    ptr = pointer(a, 2)

    b = unsafe_wrap(CuArray, ptr, 2)
    @test Array(b) == Int32[-2,-3]

    c = reinterpret(UInt32, b)
    @test Array(c) == reinterpret(UInt32, Int32[-2,-3])
  end

  @testset "reinterpret(reshape)" begin
    a = CuArray(ComplexF32[1.0f0+2.0f0*im, 2.0f0im, 3.0f0im])
    b = reinterpret(reshape, Float32, a)
    @test a isa CuArray{ComplexF32, 1}
    @test b isa CuArray{Float32, 2}
    @test Array(b) == [1.0 0.0 0.0; 2.0 2.0 3.0]

    a = CuArray(Float32[1.0 0.0 0.0; 2.0 2.0 3.0])
    b = reinterpret(reshape, ComplexF32, a)
    @test Array(b) == ComplexF32[1.0f0+2.0f0*im, 2.0f0im, 3.0f0im]
  end

  @testset "exception: non-isbits" begin
    local err
    @test try
      reinterpret(Float64, CuArray([1,nothing]))
      nothing
    catch err′
      err = err′
    end isa Exception
    @test occursin(
      "cannot reinterpret an `Union{Nothing, Int64}` array to `Float64`, because not all types are bitstypes",
      sprint(showerror, err))
  end

  @testset "exception: 0-dim" begin
    local err
    @test try
      reinterpret(Int128, CUDA.fill(1f0))
      nothing
    catch err′
      err = err′
    end isa Exception
    @test occursin(
      "cannot reinterpret a zero-dimensional `Float32` array to `Int128` which is of a different size",
      sprint(showerror, err))
  end

  @testset "exception: divisibility" begin
    local err
    @test try
      reinterpret(Int128, CUDA.ones(3))
      nothing
    catch err′
      err = err′
    end isa Exception
    @test occursin(
      "cannot reinterpret an `Float32` array to `Int128` whose first dimension has size `3`.",
      sprint(showerror, err))
  end
end


@testset "Dense derivatives" begin
  a = CuArray(rand(Int64, 5, 4, 3))
  @test a isa CuArray

  # Contiguous views should return new CuArray
  @test view(a, :, 1, 2) isa CuVector{Int64}
  @test view(a, 1:4, 1, 2) isa CuVector{Int64}
  @test view(a, :, 1:4, 3) isa CuMatrix{Int64}
  @test view(a, :, :, 1) isa CuMatrix{Int64}
  @test view(a, :, :, :) isa CuArray{Int64,3}
  @test view(a, :) isa CuVector{Int64}
  @test view(a, 1:3) isa CuVector{Int64}
  @test view(a, 1, 1, 1) isa CuArray{Int64}

  # Non-contiguous views should fall back to base's SubArray
  @test view(a, 1:3, 1:3, 3) isa SubArray
  @test view(a, 1, :, 3) isa SubArray
  @test view(a, 1, 1:4, 3) isa SubArray
  @test view(a, :, 1, 1:3) isa SubArray
  @test view(a, :, 1:2:4, 1) isa SubArray
  @test view(a, 1:2:5, 1, 1) isa SubArray

  # CartsianIndices should be treated as scalars
  @test view(a, 1, :, CartesianIndex(3)) isa SubArray
  @test view(a, CartesianIndex(1), :, CartesianIndex(3)) isa SubArray

  b = reshape(a, (6,10))
  @test b isa CuArray
  @test b isa StridedCuArray
  @test view(b, :, :, 1) isa DenseCuArray

  b = reshape(a, :)
  @test b isa CuArray

  b = reinterpret(Float64, a)
  @test b isa CuArray
  @test b isa StridedCuArray
  @test view(b, :, :, 1) isa DenseCuArray
end

@testset "Diagonal conversions" begin
  x = rand(Float32, 5)
  @test Array(Diagonal(CuArray(x))) == Diagonal(x)
  @test Array(CuArray(Diagonal(CuArray(x)))) == Diagonal(x)
  @test Array(CuArray(Diagonal(x))) == Diagonal(x)
  @test Array(CuMatrix{Float64}(Diagonal(CuArray(x)))) == Diagonal(Float64.(x))
  @test size(CuArray(Diagonal(CuVector{Float32}(undef, 0)))) == (0, 0)
end

@testset "StridedArray" begin
  a = CuArray(rand(Int64, 2,2,2))
  @test a isa StridedCuArray

  @test view(a, :, :, 1) isa StridedCuArray
  @test view(a, :, 1, :) isa StridedCuArray
  @test view(a, 1, :, :) isa StridedCuArray

  b = reshape(a, (2,4))
  @test b isa CuArray
  @test b isa StridedCuArray
  @test view(b, :, 1, :) isa StridedCuArray

  b = reinterpret(Float64, a)
  @test b isa CuArray
  @test b isa StridedCuArray
  @test view(b, :, 1, :) isa StridedCuArray
end

# composition of affine maps x -> a*x + b: associative, but not commutative
compose_affine(f, g) = (f[1]*g[1], f[2]*g[1] + g[2])

@testset "accumulate" begin
  for n in (0, 1, 2, 3, 10, 10_000, 16384, 16384+1) # small, large, odd & even, pow2 and not
    @test testf(x->accumulate(+, x), rand(n))
    @test testf(x->accumulate(+, x), rand(n,2))
    @test testf((x,y)->accumulate(+, x; init=y), rand(n), rand())
  end

  # multidimensional
  for (sizes, dims) in ((2,) => 2,
                        (3,4,5) => 2,
                        (1, 70, 50, 20) => 3)
    @test testf(x->accumulate(+, x; dims=dims), rand(Int, sizes))
    @test testf(x->accumulate(+, x), rand(Int, sizes))
  end

  # using initializer
  for (sizes, dims) in ((2,) => 2,
                        (3,4,5) => 2,
                        (1, 70, 50, 20) => 3)
    @test testf((x,y)->accumulate(+, x; dims=dims, init=y), rand(Int, sizes), rand(Int))
    @test testf((x,y)->accumulate(+, x; init=y), rand(Int, sizes), rand(Int))
  end

  # non-commutative operator
  affine(dims...) = map(_ -> (rand((-1, 1)), rand(-100:100)), CartesianIndices(dims))
  for n in (4, 10_000, 16384+1)
    x = affine(n)
    @test Array(accumulate(compose_affine, CuArray(x))) == accumulate(compose_affine, x)
    @test Array(accumulate(compose_affine, CuArray(x); init=(2, 5))) ==
          accumulate(compose_affine, x; init=(2, 5))
  end
  let x = affine(3, 4, 5)
    @test Array(accumulate(compose_affine, CuArray(x); dims=2)) ==
          accumulate(compose_affine, x; dims=2)
  end

  # in place
  @test testf(x->(accumulate!(+, x, copy(x)); x), rand(2))

  # specialized
  @test testf(cumsum, rand(2))
  @test testf(cumprod, rand(2))

  # operator without a known neutral element, across multiple thread blocks
  let op(a, b) = a + b
    for n in (10_000, 3_000_000)
      x = CUDA.ones(Int, n)
      @test Array(accumulate(op, x)) == 1:n
    end
    x = CUDA.ones(Int, 3, 5000, 2)
    @test Array(accumulate(op, x; dims=2)) == cumsum(Array(x); dims=2)
    x = CUDA.rand(Float32, 10_000)
    @test Array(accumulate(op, x; init=0)) ≈ cumsum(Array(x))
  end

  @test_throws ArgumentError("accumulate does not support the keyword arguments [:bad_kwarg]") accumulate(+, CuArray(rand(Float32, 1024)); bad_kwarg="bad")
end

@testset "logical indexing" begin
  @test CuArray{Int}(undef, 2)[CUDA.ones(Bool, 2)] isa CuArray
  @test CuArray{Int}(undef, 2, 2)[CUDA.ones(Bool, 2, 2)] isa CuArray
  @test CuArray{Int}(undef, 2, 2, 2)[CUDA.ones(Bool, 2, 2, 2)] isa CuArray
  @test CuArray{Int}(undef, 2, 2)[CUDA.ones(Bool, 2), CUDA.ones(Bool, 2)] isa CuArray

  @test CuArray{Int}(undef, 2)[ones(Bool, 2)] isa CuArray
  @test CuArray{Int}(undef, 2, 2)[ones(Bool, 2, 2)] isa CuArray
  @test CuArray{Int}(undef, 2, 2, 2)[ones(Bool, 2, 2, 2)] isa CuArray
  @test CuArray{Int}(undef, 2, 2)[ones(Bool, 2), ones(Bool, 2)] isa CuArray

  @test testf((x,y)->x[y], rand(2), ones(Bool, 2))
  @test testf((x,y)->x[y], rand(2, 2), ones(Bool, 2, 2))
  @test testf((x,y)->x[y], rand(2, 2, 2), ones(Bool, 2, 2, 2))
  @test testf((x,y)->x[y,y], rand(2, 2), ones(Bool, 2))

  @test testf(x -> x[x .> 0.5], rand(2))
  @test testf(x -> x[x .> 0.5], rand(2,2))
  @test testf(x -> x[x .> 0.5], rand(2,2,2))

  @test testf(x -> filter(y->y .> 0.5, x), rand(2))
  @test testf(x -> filter(y->y .> 0.5, x), rand(2,2))
  @test testf(x -> filter(y->y .> 0.5, x), rand(2,2,2))

  A = CuArray([1 2; 3 4; 5 6])
  @test Array(A[CuArray([true, false, true]), :]) == [1 2; 5 6]

  x = CuArray([0.0, 0.25, 0.5, 1.0])
  x[x .> 0] .= 0
  @test Array(x) == zeros(4)
end

@testset "reverse" begin
    # 1-d out-of-place
    @test testf(x->reverse(x), rand(1000))
    @test testf(x->reverse(x, 10), rand(1000))
    @test testf(x->reverse(x, 10, 90), rand(1000))

    # 1-d in-place
    @test testf(x->reverse!(x), rand(1000))
    @test testf(x->reverse!(x, 10), rand(1000))
    @test testf(x->reverse!(x, 10, 90), rand(1000))

    # n-d out-of-place
    for shape in ([1, 2, 4, 3], [4, 2], [5], [2^5, 2^5, 2^5]),
        dim in 1:length(shape)
      @test testf(x->reverse(x; dims=dim), rand(shape...))

      cpu = rand(shape...)
      gpu = CuArray(cpu)
      reverse!(gpu; dims=dim)
      @test Array(gpu) == reverse(cpu; dims=dim)
    end

    # supports multidimensional reverse
    for shape in ([1, 2, 4, 3], [2^5, 2^5, 2^5]),
        dim in ((1,2),(2,3),(1,3),:)
      @test testf(x->reverse(x; dims=dim), rand(shape...))

      cpu = rand(shape...)
      gpu = CuArray(cpu)
      reverse!(gpu; dims=dim)
      @test Array(gpu) == reverse(cpu; dims=dim)
    end

    # wrapped array
    @test testf(x->reverse(x), reshape(rand(2,2), 4))

    # error throwing
    cpu = rand(1,2,3,4)
    gpu = CuArray(cpu)
    @test_throws ArgumentError reverse!(gpu, dims=5)
    @test_throws ArgumentError reverse!(gpu, dims=0)
    @test_throws ArgumentError reverse(gpu, dims=5)
    @test_throws ArgumentError reverse(gpu, dims=0)
end

@testset "findall" begin
    # 1D
    @test testf(x->findall(x), rand(Bool, 0))
    @test testf(x->findall(x), rand(Bool, 100))
    @test testf(x->findall(y->y>0.5, x), rand(100))

    # ND
    let x = rand(Bool, 0, 0)
      @test findall(x) == Array(findall(CuArray(x)))
    end
    let x = rand(Bool, 10, 10)
      @test findall(x) == Array(findall(CuArray(x)))
    end
    let x = rand(10, 10)
      @test findall(y->y>0.5, x) == Array(findall(y->y>0.5, CuArray(x)))
    end
end

@testset "issue #543" begin
  x = CuArray(rand(ComplexF32, 1))
  @test x isa CuArray{Complex{Float32}}

  y = exp.(x)
  @test y isa CuArray{Complex{Float32}}
end

@testset "resizing" begin
  for data in ([1, 2, 3], [1, nothing, 3])
    a = CuArray(data)
    initial_capacity = a.maxsize
    @test initial_capacity == sizeof(a)

    # resizing an array should increment the capacity
    CUDA.resize!(a, 4)
    @test length(a) == 4
    @test Array(a)[1:3] == data
    resized_capacity = a.maxsize
    @test resized_capacity > sizeof(a)

    # resizing again should use the existing capacity
    CUDA.resize!(a, 5)
    @test length(a) == 5
    @test a.maxsize == resized_capacity

    # resizing significantly should trigger an exact reallocation
    CUDA.resize!(a, 1000)
    @test length(a) == 1000
    @test Array(a)[1:3] == data
    resized_capacity = a.maxsize
    @test resized_capacity == sizeof(a)

    # shrinking back down shouldn't immediately reduce capacity
    CUDA.resize!(a, 999)
    @test length(a) == 999
    @test a.maxsize == resized_capacity

    # shrinking significantly should trigger an exact reallocation
    CUDA.resize!(a, 10)
    @test length(a) == 10
    @test Array(a)[1:3] == data
    @test a.maxsize == sizeof(a)
  end

  # views don't grow into memory that isn't theirs
  for data in ([1, 2, 3, 4], [1, nothing, 3, nothing])
    a = CuArray(data)
    v = view(a, 3:4)
    CUDA.resize!(v, 4)
    @test length(v) == 4
    @test Array(v)[1:2] == data[3:4]
    @test Array(a) == data
  end

  # elements of zero size have no capacity to speak of
  let data = Union{Nothing,Missing}[nothing, missing, missing]
    a = CuArray(data)
    CUDA.resize!(a, 6)
    @test length(a) == 6
    @test isequal(Array(a)[1:3], data)
    CUDA.resize!(a, 1)
    @test isequal(Array(a), [nothing])

    v = view(CuArray(data), 2:3)
    CUDA.resize!(v, 4)
    @test isequal(Array(v)[1:2], [missing, missing])
  end
end

@testset "aliasing" begin
  x = CuArray([1,2])
  y = view(x, 2:2)
  @test Base.mightalias(x, x)
  @test Base.mightalias(x, y)
  z = view(x, 1:1)
  @test Base.mightalias(x, z)
  @test !Base.mightalias(y, z)

  a = copy(y)::typeof(x)
  @test !Base.mightalias(x, a)
  a .= 3
  @test Array(y) == [2]

  b = Base.unaliascopy(y)::typeof(y)
  @test !Base.mightalias(x, b)
  b .= 3
  @test Array(y) == [2]

  # contiguous views are CuArrays with an offset into the parent's memory,
  # which should still alias wrapped arrays (like SubArrays) of that memory
  x = CuArray(1:16)
  @test Base.mightalias(view(x, 2:16), view(x, 15:-1:1))
  @test Base.mightalias(view(x, 1:2:15), view(x, 2:9))
  @test Base.mightalias(view(x, 2:16), view(reinterpret(Int32, x), 1:2:31))
  @test !Base.mightalias(view(x, 2:16), view(CuArray(1:16), 15:-1:1))

  # memory wrapped from a view's pointer
  for M in (CUDA.DeviceMemory, CUDA.UnifiedMemory, CUDA.HostMemory)
    y = view(CuArray{Int,1,M}(1:16), 2:16)
    z = unsafe_wrap(CuArray, pointer(y), size(y); own=false)
    @test Base.mightalias(y, view(z, 15:-1:1))
  end

  # so in-place broadcasts between them should make a copy first (issue #3286)
  n = 2^24
  x = CuArray{Float32}(1:n)
  view(x, 2:n) .= view(x, n-1:-1:1)
  @test Array(x) == [1; n-1:-1:1]
end

@testset "issue 919" begin
  # two-step mapreduce with wrapped CuArray as output
  @test vec(Array(sum!(view(CUDA.zeros(1,1,1), 1, :, :), CUDA.ones(1,4096)))) == [4096f0]
end

struct ReductionWrapper
  x::Int32
end
Base.:+(a::ReductionWrapper, b::ReductionWrapper) = ReductionWrapper(a.x + b.x)
Base.zero(::Type{ReductionWrapper}) = ReductionWrapper(zero(Int32))
@testset "mapreduce without warp shuffles" begin
  # element types that aren't on the shuffle whitelist reduce through shared memory;
  # cover the shapes that make that path use several thread blocks
  for dims in ((1000,), (10, 10, 10), (100, 100), (64, 1024))
    a = rand(Int32(1):Int32(10), dims)
    da = CuArray(ReductionWrapper.(a))
    @test sum(da).x == sum(a)
    for d in 1:length(dims)
      @test Array(sum(da; dims=d)) == ReductionWrapper.(sum(a; dims=d))
    end
  end
end

@testset "mapreduce inference" begin
  input = CUDA.ones(512)
  output = similar(input, 1)
  @test @inferred(Base.mapreducedim!(identity, +, output, input)) === output
end

@testset "issue 1202" begin
  # test that deepcopying a struct with a CuArray field gets properly deepcopied
  a = (x = CUDA.zeros(2),)
  b = deepcopy(a)
  a.x .= -1
  @test b.x != a.x
end

struct Issue3181 end
@testset "issue 3181: copy with zero-size element type" begin
  # copying a non-empty array of a zero-size element type should not touch the
  # (NULL) backing pointer, as there are no bytes to copy
  a = CuArray(fill(Issue3181(), 10))
  @test sizeof(a) == 0
  @test length(copy(a)) == 10
  @test length(deepcopy(a)) == 10
  @test Array(a) == fill(Issue3181(), 10)
  @test length(copyto!(similar(a), a)) == 10
end

@testset "copyto! between device arrays of different eltypes" begin
  # device-to-device copies with mismatched eltypes go through GPUArrays' generic
  # copy kernel; this is how e.g. cuSOLVER promotes its inputs to a BLAS type
  for S in (Float16, Float32, Float64, ComplexF16, ComplexF32, ComplexF64,
            Int32, Int64, Complex{Int32}, Complex{Int64}),
      T in (Float32, Float64, ComplexF32, ComplexF64)
    promote_type(S, T) == T || continue
    src = CuArray(rand(S, 4, 3))
    dst = copyto!(similar(src, T), src)
    @test eltype(dst) == T
    @test Array(dst) == T.(Array(src))
  end
end

@testset "isbits unions" begin
  # test that the selector bytes are preserved when up and downloading
  let a = [1, nothing, 3]
    b = CuArray(a)
    c = Array(b)
    @test a == c
  end

  # test that we can correctly read and write unions from device code
  let a = [1, nothing, 3]
    b = CuArray(a)
    c = similar(b, Bool)
    function kernel(x)
      i = threadIdx().x
      val = x[i]
      if val !== nothing
        x[i] = val + 1
      end
      return
    end
    @cuda threads=length(b) kernel(b)
    @test Array(b) == [2, nothing, 4]
  end

  # same for views, which have their own selector bytes (the data is chosen so that
  # the parent's first selector bytes differ from the view's)
  let a = [nothing, nothing, 1, nothing, 3, 5]
    b = CuArray(a)
    v = view(b, 3:5)
    @test Array(v) == view(a, 3:5)
    @test Array(copy(v)) == view(a, 3:5)
    @test Array(map(x -> something(x, 0), v)) == [1, 0, 3]
  end
  let a = [nothing, nothing, 1, nothing, 3, 5]
    b = CuArray(a)
    v = view(b, 3:5)
    function kernel(x)
      i = threadIdx().x
      val = x[i]
      if val !== nothing
        x[i] = val + 1
      end
      return
    end
    @cuda threads=length(v) kernel(v)
    @test Array(v) == [2, nothing, 4]
    @test Array(b) == [nothing, nothing, 2, nothing, 4, 5]

    fill!(view(b, 2:3), nothing)
    @test Array(b) == [nothing, nothing, nothing, nothing, 4, 5]
    view(b, 4:5) .= 7
    @test Array(b) == [nothing, nothing, nothing, 7, 7, 5]
    copyto!(view(b, 1:2), [1, nothing])
    @test Array(b) == [1, nothing, nothing, 7, 7, 5]

    # derived from views
    @test Array(view(view(b, 2:6), 2:4)) == [nothing, 7, 7]
    @test Array(reshape(view(b, 3:6), 2, 2)) == [nothing 7; 7 5]
    @test Array(vec(view(reshape(b, 2, 3), :, 2))) == [nothing, 7]
    @test Array(b[[2, 4, 6]]) == [nothing, 7, 5]
  end

  # test that we can create and use arrays with all singleton objects
  let a = [nothing, missing, missing, nothing]
    b = CuArray(a)
    errors = CuArray([0])
    function kernel()
      i = threadIdx().x
      if i == 1 || i == 4
        if b[i] !==  nothing
          errors[] += 1
        end
      else
        if b[i] !== missing
          errors[] += 1
        end
      end
      return
    end
    @cuda threads=length(b) kernel()
    @test Array(errors) == [0]
  end

  # views of such arrays have no byte offset, but still have their own selector bytes
  let b = CuArray(Union{Nothing,Missing}[nothing, nothing, missing, missing])
    v = view(b, 3:4)
    @test isequal(Array(v), [missing, missing])
    @test isequal(Array(copy(v)), [missing, missing])

    function kernel(ok, x)
      i = threadIdx().x
      ok[i] = x[i] === missing
      x[i] = nothing
      return
    end
    ok = CuArray(falses(2))
    @cuda threads=2 kernel(ok, v)
    @test all(Array(ok))
    @test Array(b) == [nothing, nothing, nothing, nothing]

    fill!(view(b, 2:3), missing)
    @test isequal(Array(b), [nothing, missing, missing, nothing])
  end

  # arrays with union{union{...}, ...}
  let a = CuArray{Union{Union{Missing,Nothing},Int}}([0])
    function kernel(x)
      i = threadIdx().x
      val = x[i]
      if val !== nothing && val !== missing
        x[i] = val + 1
      end
      return
    end
    @cuda threads=length(a) kernel(a)
    @test Array(a) == [1]
  end

  # members of different sizes and alignments
  for data in (Union{Int8,Float64}[Int8(1), 2.5, Int8(3)],
               Union{NTuple{3,Int8},Int16}[Int8.((1, 2, 3)), Int16(4), Int8.((5, 6, 7))])
    b = CuArray(data)
    @test Array(b) == data
    @test Array(view(b, 2:3)) == data[2:3]
    @test Array(copy(b)) == data
    @test Array(reverse(b)) == reverse(data)
    @test Array(vcat(b, b)) == vcat(data, data)
  end

  # unions of types that are otherwise filled using memset
  for (T, xs) in ((Union{Int8,Float32}, (Int8(1), 2f0)),
                  (Union{Int8,Int16}, (Int8(1), Int16(2))),
                  (Union{Float16,Float32}, (Float16(1), 2f0)))
    b = CuArray{T}(undef, 3)
    for x in xs
      fill!(b, x)
      @test all(y -> y === x, Array(b))
    end
  end

  # operations that go through kernels
  let a = Union{Missing,Bool}[missing, true, false]
    b = CuArray(a)
    @test isequal(Array(b .| false), a .| false)
    @test any(ismissing, b)
    @test !all(ismissing, b)
    @test count(ismissing, b) == 1
  end
  let a = [1, nothing, 3, nothing]
    b = CuArray(a)
    @test sum(x -> something(x, 0), b) == 4
    @test Array(findall(isnothing, b)) == [2, 4]
    fill!(b, nothing)
    @test Array(b) == [nothing, nothing, nothing, nothing]
    fill!(b, 5)
    @test Array(b) == [5, 5, 5, 5]
    view(b, [1, 3]) .= nothing
    @test Array(b) == [nothing, 5, nothing, 5]
    @test CUDA.@allowscalar(b[1]) === nothing
    CUDA.@allowscalar b[1] = 1
    @test Array(b) == [1, 5, nothing, 5]
  end

  # scalar indexing of memory that's accessible from the host
  for M in (CUDA.UnifiedMemory, CUDA.HostMemory)
    a = CuVector{Union{Int32,Nothing},M}([1, nothing, 3])
    @test a[1] === Int32(1)
    @test a[2] === nothing
    a[1] = nothing
    a[2] = 2
    @test Array(a) == [nothing, 2, 3]
    @test view(a, 2:3)[2] === Int32(3)
  end

  # struct with unions are not isbits but are allocatedinline
  let
    @gensym typnam
    typ = @eval begin
      struct $typnam
        foo::Union{Int,Float32}
      end
      $typnam
    end
    a = CuArray{typ}(undef, 2)
    function kernel(x::AbstractArray{T}) where {T}
      i = threadIdx().x
      x[i] = if i == 1
        T(Int(i))
      else
        T(Float32(i))
      end
      return
    end
    @cuda threads=length(a) kernel(a)
    @test Array(a) == [typ(1), typ(2f0)]
  end
end

@testset "large map reduce" begin
  # more independent slices than the GPU has threads
  big_size = 2^17 + 5
  a = rand(Float32, big_size, 31)
  c = CuArray(a)

  expected = minimum(a, dims=2)
  actual = minimum(c, dims=2)
  @test expected == Array(actual)

  expected = findmax(a, dims=2)
  actual = findmax(c, dims=2)
  @test expected == map(Array, actual)

  expected = sum(a, dims=2)
  actual = sum(c, dims=2)
  @test expected == Array(actual)

  a = rand(Int, big_size, 31)
  c = CuArray(a)

  expected = minimum(a, dims=2)
  actual = minimum(c, dims=2)
  @test expected == Array(actual)

  expected = findmax(a, dims=2)
  actual = findmax(c, dims=2)
  @test expected == map(Array, actual)

  expected = sum(a, dims=2)
  actual = sum(c, dims=2)
  @test expected == Array(actual)

  @testset "#1169" begin
    function test_cuda_sum!(Nx, Ny, Nz)
        A = randn(Nx, Ny, Nz)
        R = zeros(1, Ny, Nz)
        dA = CuArray(A)
        dR = CuArray(R)
        sum!(dR, dA)
        sum!(R, A)
        R ≈ Array(dR)
    end

    @test test_cuda_sum!(32, 32, 32)
    @test test_cuda_sum!(256, 256, 256)
    @test test_cuda_sum!(85, 1320, 100)
  end
end

@testset "unified memory" begin
  dev = device()

  let
    a = CuVector{Int,CUDA.DeviceMemory}(undef, 1)
    @test is_device(a)
    @test !is_host(a)
    @test !is_unified(a)
    @test !is_managed(pointer(a))
  end

  let
    a = CuVector{Int,CUDA.UnifiedMemory}(undef, 1)
    @test !is_device(a)
    @test is_unified(a)
    @test !is_host(a)
    @test is_managed(pointer(a))
    a .= 0
    @test Array(a) == [0]

    if length(devices()) > 1
      other_devs = filter(!isequal(dev), collect(devices()))
      device!(first(other_devs)) do
        a .+= 1
        @test Array(a) == [1]
      end
      @test Array(a) == [1]
    end
  end

  let
    for B = [CUDA.DeviceMemory, CUDA.UnifiedMemory]
      a = CuVector{Float32,B}(rand(Float32, 1))
      @test !xor(B == CUDA.UnifiedMemory, is_unified(a))

      # check that buffer types are preserved
      let b = similar(a)
        @test eltype(b) == eltype(a)
        @test !xor(B == CUDA.UnifiedMemory, is_unified(b))
      end
      let b = CuArray(a)
        @test eltype(b) == eltype(a)
        @test !xor(B == CUDA.UnifiedMemory, is_unified(b))
      end
      let b = CuArray{Float64}(a)
        @test eltype(b) == Float64
        @test !xor(B == CUDA.UnifiedMemory, is_unified(b))
      end

      # change buffer type
      let b = CuVector{Float32,CUDA.DeviceMemory}(a)
        @test eltype(b) == eltype(a)
        @test !is_unified(b)
      end
      let b = CuVector{Float32,CUDA.UnifiedMemory}(a)
        @test eltype(b) == eltype(a)
        @test is_unified(b)
      end

      # change type and buffer type
      let b = CuVector{Float64,CUDA.DeviceMemory}(a)
        @test eltype(b) == Float64
        @test !is_unified(b)
      end
      let b = CuVector{Float64,CUDA.UnifiedMemory}(a)
        @test eltype(b) == Float64
        @test is_unified(b)
      end
    end

    # cu: supports unified keyword
    let a = cu(rand(Float64, 1); device=true)
      @test !is_unified(a)
      @test eltype(a) == Float32
    end
    let a = cu(rand(Float64, 1); unified=true)
      @test is_unified(a)
      @test eltype(a) == Float32
    end
  end

  # issue #3322: accessing unified memory on the CPU while another stream keeps the GPU busy.
  # this only guards against regressions on devices without concurrent managed access
  # (Windows, Jetson boards up to Orin), where it crashed; other devices always allow it.
  # compute-sanitizer serializes kernels, so the GPU wouldn't get to our own work.
  sanitize || let
    a = cu([1, 2, 3]; unified=true)
    a .+= 1
    synchronize()
    while_gpu_busy() do
      # freshly allocated memory, initialized on the CPU
      a = cu([1, 2, 3]; unified=true)
      @test a[1] == 1

      # after using it on the GPU
      a .+= 1
      @test Array(a) == [2, 3, 4]
      a[1] = 0
      a .+= 1
      @test a[1] == 1
    end
  end
end

if attribute(device(), CUDA.DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED) != 0
@testset "issue: invalid handling of device pointers" begin
  # failed when DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM == 0
  cpu = rand(2,2)
  buf = CUDA.register(CUDA.HostMemory, pointer(cpu), sizeof(cpu), CUDA.MEMHOSTREGISTER_DEVICEMAP)
  gpu_ptr = convert(CuPtr{eltype(cpu)}, buf)
  gpu = unsafe_wrap(CuArray, gpu_ptr, size(cpu))
  @test Array(gpu) == cpu
end
end

function slow_fill(a, val, cycles)
    t0 = clock(UInt64)
    while clock(UInt64) - t0 < cycles end
    for i in eachindex(a)
        a[i] = val
    end
    return
end

@testset "stream-ordered copies from host memory" begin
  # copies from host memory need to wait for the kernels that write that memory
  for M in (CUDA.HostMemory, CUDA.UnifiedMemory)
    h = CuArray{Int,1,M}([1, 2, 3, 4])
    d = CUDA.zeros(Int, 4)
    copyto!(d, h)   # so that compiling doesn't delay the copy below
    @cuda slow_fill(h, 42, 100_000_000)
    copyto!(d, h)
    @test Array(d) == fill(42, 4)
  end
end

@testset "pointer copies between the CPU and host memory" begin
  # memory from the pinned host pool isn't a device allocation as far as the driver knows
  a = CuArray{Int,1,CUDA.HostMemory}(undef, 4)
  h = [1, 2, 3, 4]
  GC.@preserve a h unsafe_copyto!(pointer(a), pointer(h), 4)
  @test Array(a) == h
  d = zeros(Int, 4)
  GC.@preserve a d unsafe_copyto!(pointer(d), pointer(a), 4)
  @test d == h
end

@testset "copies to the GPU don't read the source after returning" begin
  # keep the stream busy, so that the copies are queued behind a kernel
  busy = CUDA.zeros(Int, 1)
  @cuda slow_fill(busy, 0, 1)
  can_pin = attribute(device(), CUDA.DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED) != 0
  for pinned in (can_pin ? (false, true) : (false,))
    h = [1, 2, 3, 4]
    pinned && CUDA.pin(h)

    @cuda slow_fill(busy, 0, 100_000_000)
    d = CuArray(h)
    h .= 0
    @test Array(d) == [1, 2, 3, 4]

    h .= [1, 2, 3, 4]
    d = CUDA.zeros(Int, 4)
    @cuda slow_fill(busy, 0, 100_000_000)
    copyto!(d, 2, h, 3, 2)
    h .= 0
    @test Array(d) == [0, 3, 4, 0]
  end

  h = Union{Int,Nothing}[1, nothing, 3, nothing]
  CuArray(h)  # so that compiling doesn't delay the copy below
  @cuda slow_fill(busy, 0, 100_000_000)
  d = CuArray(h)
  h .= 0
  @test Array(d) == [1, nothing, 3, nothing]
end

@testset "copies of blocks between host and device" begin
  # strided blocks on the host with wide rows, which are copied with a single 3D copy
  host = rand(64, 9, 8, 5)
  @testset "$M" for M in (CUDA.DeviceMemory, CUDA.UnifiedMemory, CUDA.HostMemory)
    dev = CuArray{Float64,4,M}(host)
    for (Rh, Rd) in ((CartesianIndices((2:33, 1:9, 1:8, 1:5)), CartesianIndices((3:34, 1:9, 1:8, 1:5))),
                     (CartesianIndices((1:40, 2:6, 3:3, 2:4)), CartesianIndices((5:44, 1:5, 8:8, 3:5))),
                     (CartesianIndices((1:64, 1:3:9, 1:8, 2:2)), CartesianIndices((1:64, 1:3, 1:8, 4:4))),
                     # blocks that a 3D copy can't express, or with rows too narrow for one
                     (CartesianIndices((2:63, 2:8, 2:7, 2:4)), CartesianIndices((2:63, 2:8, 2:7, 2:4))),
                     (CartesianIndices((1:4, 1:9, 1:8, 1:5)), CartesianIndices((5:8, 1:9, 1:8, 1:5))),
                     (CartesianIndices((33:64, 1:9, 1:8, 1:1)), CartesianIndices((1:32, 1:9, 1:8, 5:5))))
      h = copy(host)
      copyto!(h, Rh, dev, Rd)
      @test h == copyto!(copy(host), Rh, host, Rd)

      d = copy(dev)
      copyto!(d, Rd, host, Rh)
      @test Array(d) == copyto!(copy(host), Rd, host, Rh)
    end
  end

  # strided blocks with whole but narrow columns, which GPUArrays copies (and before 12.3
  # treated as contiguous), for every kind of memory
  host = rand(8, 9)
  @testset "$M" for M in (CUDA.DeviceMemory, CUDA.UnifiedMemory, CUDA.HostMemory)
    dev = CuArray{Float64,2,M}(host)
    for (Rh, Rd) in ((CartesianIndices((1:8, 1:3:9)), CartesianIndices((1:8, 1:3))),
                     (CartesianIndices((1:8, 1:3)), CartesianIndices((1:8, 1:3:9))))
      h = copy(host)
      copyto!(h, Rh, dev, Rd)
      @test h == copyto!(copy(host), Rh, host, Rd)

      d = copy(dev)
      copyto!(d, Rd, host, Rh)
      @test Array(d) == copyto!(copy(host), Rd, host, Rh)
    end
  end

  # stream ordering: wait for kernels writing the source, and don't read the host source
  # after returning
  busy = CUDA.zeros(Int, 1)
  @cuda slow_fill(busy, 0, 1)
  can_pin = attribute(device(), CUDA.DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED) != 0
  R = CartesianIndices((1:32, 1:4))
  for pinned in (can_pin ? (false, true) : (false,))
    d = CUDA.zeros(Int, 32, 4)
    h = zeros(Int, 64, 4)
    pinned && CUDA.pin(h)
    copyto!(h, R, d, R)  # so that compiling doesn't delay the copy below
    @cuda slow_fill(d, 42, 100_000_000)
    copyto!(h, R, d, R)
    @test all(==(42), h[R])

    h .= 1
    copyto!(d, R, h, R)
    @cuda slow_fill(busy, 0, 100_000_000)
    copyto!(d, R, h, R)
    h .= 0
    @test all(==(1), Array(d))
  end
end

if length(devices()) > 1
@testset "multigpu" begin
  dev = device()
  other_devs = filter(!isequal(dev), collect(devices()))
  other_dev = first(other_devs)

  @testset "issue 1176" begin
    A = [1,2,3]
    dA = CuArray(A)
    synchronize()
    B = fetch(@async begin
        device!(other_dev)
        Array(dA)
    end)
    @test A == B
  end

  @testset "issue 1263" begin
    function unified_cuarray(::Type{T}, dims::NTuple{N}) where {T, N}
        buf = CUDA.alloc(CUDA.UnifiedMemory, prod(dims) * sizeof(T))
        array = unsafe_wrap(CuArray{T, N}, convert(CuPtr{T}, buf), dims)
        finalizer(_ -> CUDA.free(buf), array)
        return array
    end

    A = rand(5, 5)
    B = rand(5, 5)

    # should be able to copy to/from unified memory regardless of the context
    device!(dev)
    dA = CuArray(A)
    device!(other_dev)
    dB = unified_cuarray(eltype(A), size(A))
    device!(dev)
    copyto!(dB, dA)
    @test Array(dB) == A

    device!(other_dev)
    copyto!(dB, B)
    synchronize()
    device!(dev)
    copyto!(dA, dB)
    @test Array(dA) == B

    function host_cuarray(::Type{T}, dims::NTuple{N}) where {T, N}
        buf = CUDA.alloc(CUDA.UnifiedMemory, prod(dims) * sizeof(T))
        array = unsafe_wrap(CuArray{T, N}, convert(CuPtr{T}, buf), dims)
        finalizer(_ -> CUDA.free(buf), array)
        return array
    end

    # same for host memory
    device!(dev)
    dA = CuArray(A)
    device!(other_dev)
    dB = host_cuarray(eltype(A), size(A))
    device!(dev)
    copyto!(dB, dA)
    @test Array(dB) == A

    device!(other_dev)
    copyto!(dB, B)
    synchronize()
    device!(dev)
    copyto!(dA, dB)
    @test Array(dA) == B
  end

  @testset "issue 1136: copies between devices" begin
    device!(dev)
    data = rand(5, 5)
    a = CuArray(data)

    device!(other_dev)
    b = similar(a)
    @test device(b) == other_dev
    copyto!(b, a)

    synchronize()
    @test Array(a) == Array(b) == data

    device!(dev)
    @test Array(a) == Array(b) == data

    # now do the same, but with the other context active when copying
    device!(dev)
    rand!(data)
    copyto!(a, data)

    copyto!(b, a)

    synchronize()
    @test Array(a) == Array(b) == data

    device!(other_dev)
    @test Array(a) == Array(b) == data
    device!(dev)
  end

  @testset "peer access to pooled memory" begin
    # A copy can succeed by staging through the host even when the peer can't
    # access the pool. Check the permission on the destination pool as well.
    function pool_access(owner, peer)
      location = Ref{CUDACore.CUmemLocation}()
      GC.@preserve location begin
        ptr = Base.unsafe_convert(Ptr{CUDACore.CUmemLocation}, location)
        ptr.type = CUDACore.CU_MEM_LOCATION_TYPE_DEVICE
        ptr.id = deviceid(peer)
      end
      flags = Ref{CUDACore.CUmemAccess_flags}()
      CUDACore.cuMemPoolGetAccess(flags, CUDA.pool_create(owner), location)
      return flags[]
    end

    increment!(a) = (a[1] += Int32(1); return)
    for (src, dst) in ((dev, other_dev), (other_dev, dev))
      CUDACore.stream_ordered(dst) || continue
      device!(src) do
        a = CuArray{Int32,1,CUDA.DeviceMemory}([41])
        b = device!(dst) do
          CuArray{Int32,1,CUDA.DeviceMemory}([0])
        end
        before = pool_access(dst, src)
        copyto!(b, a)
        @test Array(b) == [41]
        after = pool_access(dst, src)
        if !CUDACore.maybe_enable_peer_access(src, dst)
          @test after == before
          @test_throws ArgumentError pointer(b)
        elseif CUDACore.pool_peer_access_supported()
          @test after == CUDA.ACCESS_FLAGS_PROT_READWRITE
          if after == CUDA.ACCESS_FLAGS_PROT_READWRITE
            @cuda increment!(b)
            @test Array(b) == [42]
          end
        else
          @test after == before
        end
      end
    end
  end

  @testset "copies between host and device memory on another device" begin
    device!(other_dev) do
      h = CuArray{Float32,1,CUDA.HostMemory}([1, 2, 3])
      d = CuArray{Float32}(undef, 3)
      copyto!(d, h)
      @test Array(d) == [1, 2, 3]
      d .+= 1
      copyto!(h, d)
      synchronize()
      @test Array(h) == [2, 3, 4]
    end
  end
end
end

@testset "inplaceability" begin
  a = CuArray(rand(Float32, 10, 10))
  @test is_inplaceable_destination(a)
  a′ = copy(a)
  b = CuArray(rand(Float32, 10, 10))
  c = add!!(a, b)
  @test c == a′ + b
  @test c === a
end

@testset "transpose!" begin
    for T in [Float32, Float64, ComplexF32, ComplexF64]
        a = CuArray(rand(T, 10, 20))
        b = similar(a, reverse(size(a)))
        c = similar(a)
        @test Array(transpose!(b, a)) == transpose(Array(a))
        @test_throws DimensionMismatch transpose!(c, a)
    end
end

@testset "issue 2595" begin
  # mixed-type reductions resulted in a deadlock because of union splitting over shfl
  a = CUDA.zeros(Float32, 1)
  b = CUDA.ones(Float64, 2)
  sum!(a, b)
  @test Array(a) == [2f0]
end

@testset "mapreducedim! returning same type" begin
    R = transpose(CUDA.zeros(Float32, 2, 3))
    A = CUDA.rand(Float32, 3, 2, 10)
    @test @inferred(Base.mapreducedim!(identity, +, R, A)) === R
end

@testset "memory imported with unsafe_wrap(; own=true)" begin
    for M in (CUDA.HostMemory, CUDA.UnifiedMemory)
        mem = CUDA.alloc(M, 1024)
        p = convert(CuPtr{UInt8}, mem)
        # (no other array should be freed during the accounting comparison below)
        enabled = GC.enable(false)
        try
            before = CUDACore._host_stats.live
            a = unsafe_wrap(CuArray{UInt8,1,M}, p, (1024,); own=true)
            CUDA.unsafe_free!(a)
            # wasn't allocated by CUDA.jl, so doesn't count towards its memory usage
            @test CUDACore._host_stats.live == before
        finally
            GC.enable(enabled)
        end
        # and isn't reused, as it may not have been allocated the way CUDA.jl does
        b = CuArray{UInt8,1,M}(undef, 1024)
        @test pointer(b) != p
        CUDA.unsafe_free!(b)
    end
    CUDA.reclaim()
end
