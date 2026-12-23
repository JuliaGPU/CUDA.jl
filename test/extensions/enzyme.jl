using Adapt
using Enzyme, EnzymeCore
using GPUCompiler
using StaticArrays
using Test
using CUDA

@testset "compiler_job_from_backend" begin
    @test EnzymeCore.compiler_job_from_backend(CUDABackend(), typeof(()->nothing), Tuple{}) isa GPUCompiler.CompilerJob
    for fastmath in (false, true)
        job = EnzymeCore.compiler_job_from_backend(CUDABackend(; fastmath),
                                                  typeof(identity), Tuple{Float32})
        @test job.config.target.fastmath == fastmath
    end
    for rdc in (false, true)
        job = EnzymeCore.compiler_job_from_backend(CUDABackend(; rdc),
                                                  typeof(identity), Tuple{Float32})
        @test job.config.params.rdc == rdc
    end
end

@testset "Make_zero" begin
   A = CUDA.ones(64)
   dA = Enzyme.make_zero(A)
   @test all(dA .≈ 0)
   dA = CUDA.ones(64)
   Enzyme.make_zero!(dA)
   @test all(dA .≈ 0)

   # element types that are made up of floats are zeroed like floats are
   A = CuArray(fill(SVector{3, Float64}(1, 2, 3), 8))
   dA = Enzyme.make_zero(A)
   @test dA isa CuArray{SVector{3, Float64}}
   @test pointer(dA) != pointer(A)
   @test all(iszero, Array(dA))
   Enzyme.make_zero!(A)
   @test all(iszero, Array(A))

   # element types that hold no float at all are inactive and left alone,
   # as they are on the CPU
   B = CuArray(Int32[1, 2, 3])
   @test Enzyme.make_zero(B) === B
   Enzyme.make_zero!(B)
   @test Array(B) == Int32[1, 2, 3]
end

function square_kernel!(x)
    i = threadIdx().x
    x[i] *= x[i]
    sync_threads()
    return nothing
end

# basic squaring on GPU
function square!(x)
    @cuda blocks = 1 threads = length(x) square_kernel!(x)
    return nothing
end

@testset "Forward Kernel" begin
    A = CuArray(rand(Float32, 64))
    dA = CUDA.ones(64)
    A .= (1:1:64)
    dA .= 1
    Enzyme.autodiff(Forward, square!, Const, Duplicated(A, dA))
    @test all(dA .≈ (2:2:128))

    A = CuArray(rand(Float32, 32))
    dA = CUDA.ones(32)
    dA2 = CUDA.ones(32)
    A .= (1:1:32)
    dA .= 1
    dA2 .= 3
    Enzyme.autodiff(Forward, square!, Const, BatchDuplicated(A, (dA, dA2)))
    @test all(dA .≈ (2:2:64))
    @test all(dA2 .≈ 3*(2:2:64))
end

@testset "Reverse Kernel" begin
    A = CuArray(rand(Float32, 64))
    dA = CUDA.ones(64)
    A .= (1:1:64)
    dA .= 1
    Enzyme.autodiff(Reverse, square!, Duplicated(A, dA))
    @test all(dA .≈ (2:2:128))

    A = CuArray(rand(Float32, 32))
    dA = CUDA.ones(32)
    dA2 = CUDA.ones(32)
    A .= (1:1:32)
    dA .= 1
    dA2 .= 3
    Enzyme.autodiff(Reverse, square!, BatchDuplicated(A, (dA, dA2)))
    @test all(dA .≈ (2:2:64))
    @test all(dA2 .≈ 3*(2:2:64))
end

# a launch that goes through the kernel object rather than through `@cuda`
function square_launch_false!(x)
    kernel = @cuda launch = false square_kernel!(x)
    kernel(x; threads = length(x))
    return nothing
end

# a launch with a constant scalar, and with compiler and extra launch keyword arguments
function scale_kernel!(x, a)
    i = threadIdx().x
    x[i] = a * x[i] * x[i]
    return nothing
end

function scale!(x, a)
    @cuda threads = length(x) maxthreads = 64 shmem = 16 scale_kernel!(x, a)
    return nothing
end

@testset "Reverse Kernel (kernel object)" begin
    A = CuArray(Float32.(1:64))
    dA = CUDA.ones(64)
    Enzyme.autodiff(Reverse, square_launch_false!, Duplicated(A, dA))
    @test all(dA .≈ (2:2:128))
end

@testset "Kernel with launch keywords" begin
    A = CuArray(Float32.(1:64))
    dA = CUDA.ones(64)
    Enzyme.autodiff(Forward, scale!, Const, Duplicated(A, dA), Const(3f0))
    @test all(dA .≈ 6 .* (1:64))

    A = CuArray(Float32.(1:64))
    dA = CUDA.ones(64)
    Enzyme.autodiff(Reverse, scale!, Duplicated(A, dA), Const(3f0))
    @test all(dA .≈ 6 .* (1:64))
end

# a launch split in steps, as library code does to pick the launch configuration
function weighted_scale_kernel!(y, x, w, a)
    i = threadIdx().x
    y[i] = a * w[i] * x[i] * x[i]
    return nothing
end

function weighted_scale_call!(y, x, w, a)
    call = CUDA.KernelCall(weighted_scale_kernel!, y, x, w, a)
    kernel = CUDA.kernel_compile(call)
    CUDA.kernel_launch(kernel, call; threads = length(y))
    return nothing
end

# a launch that relies on `kernel_launch` converting an argument to the compiled signature,
# which the Enzyme rules reject rather than differentiating another method
function weighted_scale_mismatch!(y, x, w, a)
    kernel = CUDA.kernel_compile(CUDA.KernelCall(weighted_scale_kernel!, y, x, w, Float32(a)))
    call = CUDA.KernelCall(weighted_scale_kernel!, y, x, w, a)
    CUDA.kernel_launch(kernel, call; threads = length(y))
    return nothing
end

# a callable kernel that captures an array, converted (and its memory managed) with the call
struct WeightedScale{W}
    w::W
end
Adapt.@adapt_structure WeightedScale

function (k::WeightedScale)(y, x, a)
    i = threadIdx().x
    y[i] = a * k.w[i] * x[i] * x[i]
    return nothing
end

function weighted_scale_capture!(y, x, w, a)
    call = CUDA.KernelCall(WeightedScale(w), y, x, a)
    CUDA.kernel_launch(CUDA.kernel_compile(call), call; threads = length(y))
    return nothing
end

function weighted_scale_other_callable!(y, x, w, a)
    kernel = CUDA.kernel_compile(CUDA.KernelCall(WeightedScale(similar(w)), y, x, a))
    call = CUDA.KernelCall(WeightedScale(w), y, x, a)
    CUDA.kernel_launch(kernel, call; threads = length(y))
    return nothing
end

function square_sum(x)
    y = similar(x)
    weighted_scale_call!(y, x, CUDA.ones(length(x)), 1f0)
    return sum(y)
end

@testset "Kernel launched from a KernelCall" begin
    x = CuArray(Float32.(1:32))
    w = CuArray(Float32.(33:64))
    y = CUDA.zeros(32)
    dx = CUDA.ones(32)
    dx2 = CUDA.fill(3f0, 32)
    dy = CUDA.zeros(32)
    dy2 = CUDA.zeros(32)
    Enzyme.autodiff(Forward, weighted_scale_call!, Const, BatchDuplicated(y, (dy, dy2)),
                    BatchDuplicated(x, (dx, dx2)), Const(w), Const(2f0))
    @test all(y .≈ 2 .* w .* x .^ 2)
    @test all(dy .≈ 4 .* w .* x)
    @test all(dy2 .≈ 12 .* w .* x)

    # an active scalar, with a tangent that happens to equal its value
    dx = CUDA.zeros(32)
    dy = CUDA.zeros(32)
    Enzyme.autodiff(Forward, weighted_scale_call!, Const, Duplicated(y, dy), Duplicated(x, dx),
                    Const(w), Duplicated(2f0, 2f0))
    @test all(dy .≈ 2 .* w .* x .^ 2)

    y = CUDA.zeros(32)
    dx = CUDA.zeros(32)
    dy = CUDA.ones(32)
    Enzyme.autodiff(Reverse, weighted_scale_call!, Duplicated(y, dy), Duplicated(x, dx),
                    Const(w), Const(2f0))
    @test all(y .≈ 2 .* w .* x .^ 2)
    @test all(dx .≈ 4 .* w .* x)

    @test_throws ArgumentError Enzyme.autodiff(Forward, weighted_scale_mismatch!, Const,
                                               Duplicated(y, dy), Duplicated(x, dx),
                                               Const(w), Const(2.0))

    # (reverse mode fails like it does with `@cuda`: the tape holds the captured array)
    dx = CUDA.ones(32)
    dy = CUDA.zeros(32)
    Enzyme.autodiff(Forward, weighted_scale_capture!, Const, Duplicated(y, dy),
                    Duplicated(x, dx), Const(w), Const(2f0))
    @test all(dy .≈ 4 .* w .* x)

    @test_throws ArgumentError Enzyme.autodiff(Forward, weighted_scale_other_callable!, Const,
                                               Duplicated(y, dy), Duplicated(x, dx),
                                               Const(w), Const(2f0))

    # device arrays are passed by value, but refer to memory
    dx = CUDA.zeros(32)
    dy = CUDA.ones(32)
    GC.@preserve y dy x dx w begin
        Enzyme.autodiff(set_runtime_activity(Reverse), weighted_scale_call!,
                        Duplicated(cudaconvert(y), cudaconvert(dy)),
                        Duplicated(cudaconvert(x), cudaconvert(dx)),
                        Const(cudaconvert(w)), Const(2f0))
    end
    @test all(dx .≈ 4 .* w .* x)

    # adapted from the direct-launch reproducer in #3407, which gave a zero gradient
    dx = CUDA.zeros(32)
    Enzyme.autodiff(set_runtime_activity(Reverse), square_sum, Active, Duplicated(x, dx))
    @test all(dx .≈ 2 .* x)
end

# a launch of a kernel compiled with `cufunction`, synchronizing afterwards
function square_cufunction!(x)
    kernel = cufunction(square_kernel!, Tuple{typeof(cudaconvert(x))})
    kernel(x; threads = length(x))
    synchronize()
    return nothing
end

@testset "Kernel compiled with cufunction" begin
    A = CuArray(Float32.(1:32))
    dA = CUDA.ones(32)
    dA2 = CUDA.fill(3f0, 32)
    Enzyme.autodiff(Forward, square_cufunction!, Const, BatchDuplicated(A, (dA, dA2)))
    @test all(A .≈ (1:32) .^ 2)
    @test all(dA .≈ (2:2:64))
    @test all(dA2 .≈ 3 .* (2:2:64))

    A = CuArray(Float32.(1:64))
    dA = CUDA.ones(64)
    Enzyme.autodiff(Reverse, square_cufunction!, Duplicated(A, dA))
    @test all(dA .≈ (2:2:128))
end

# using the task's stream in differentiated code
function square_stream!(x)
    @cuda threads = length(x) stream = stream() square_kernel!(x)
    synchronize(stream())
    return nothing
end

@testset "Task stream" begin
    A = CuArray(Float32.(1:32))
    dA = CUDA.ones(32)
    Enzyme.autodiff(Forward, square_stream!, Const, Duplicated(A, dA))
    @test all(dA .≈ (2:2:64))

    A = CuArray(Float32.(1:32))
    dA = CUDA.ones(32)
    Enzyme.autodiff(Reverse, square_stream!, Duplicated(A, dA))
    @test all(dA .≈ (2:2:64))
end

function resize_sum(x, n)
    y = copy(x)
    resize!(y, n)
    return sum(view(y, 1:min(n, length(x))))
end

# a view keeps using the original memory
function resize_shared(x)
    y = copy(x)
    v = view(y, 1:4)
    resize!(y, 8)
    return sum(v) + 2 * sum(view(y, 1:2))
end

# whether the view sees the array being zeroed depends on `resize!` reallocating
function resize_zero!(x, n)
    v = view(x, 1:2)
    resize!(x, n)
    fill!(view(x, 1:2), 0)
    return sum(v)
end

# elements past the end of a shadow don't contribute, even if it doesn't reallocate
function resize_append!(x)
    resize!(x, 4)
    copyto!(x, 3, x, 1, 2)
    return nothing
end

function resize_square!(x, n)
    resize!(x, n)
    square!(x)
    return nothing
end

@testset "resize!" begin
    x = CuArray([1.0, 2.0, 3.0, 4.0])

    @testset "reverse" begin
        for (n, grad) in [(8, [1, 1, 1, 1]), (4, [1, 1, 1, 1]), (2, [1, 1, 0, 0])]
            dx = CUDA.zeros(Float64, 4)
            autodiff(Reverse, resize_sum, Active, Duplicated(x, dx), Const(n))
            @test Array(dx) == grad
        end

        dx = CUDA.zeros(Float64, 4)
        autodiff(Reverse, resize_shared, Active, Duplicated(x, dx))
        @test Array(dx) == [3, 3, 1, 1]

        # shadows follow the array in whether they reallocate, even if their capacity differs
        spare(xs) = resize!(CuArray(Float64.(xs)), 2)
        for (y, dy, n, reallocates) in
                [(CuArray([1.0, 2.0]), spare(zeros(4)), 4, true),
                 (spare(1:4), spare(zeros(4)), 4, false),
                 (CuArray(1.0:16.0), CUDA.zeros(Float64, 16), 2, true)]
            _, primal = autodiff(ReverseWithPrimal, resize_zero!, Active, Duplicated(y, dy), Const(n))
            @test primal == (reallocates ? 3 : 0)
            @test Array(dy)[1:2] == (reallocates ? [1, 1] : [0, 0])
        end
        @test_throws "capacity" autodiff(ReverseWithPrimal, resize_zero!, Active,
                                         Duplicated(spare(1:4), CUDA.zeros(Float64, 2)), Const(4))

        dy = resize!(CuArray([1.0, 1.0, NaN, NaN]), 2)
        autodiff(Reverse, resize_append!, Const, Duplicated(spare(1:4), dy))
        @test Array(dy) == [1, 1]

        # resizing an argument also resizes its shadows, until the reverse pass undoes that
        y = copy(x)
        dy1, dy2 = CUDA.ones(Float64, 4), CuArray([0.0, 1.0, 0.0, 1.0])
        autodiff(Reverse, resize_square!, Const, BatchDuplicated(y, (dy1, dy2)), Const(2))
        @test Array(y) == [1, 4]
        @test Array(dy1) == [2, 4, 1, 1]
        @test Array(dy2) == [0, 4, 0, 1]
    end

    @testset "forward" begin
        for (n, grad) in [(8, [1, 2, 3, 4, 0, 0, 0, 0]), (2, [1, 2])]
            y, dy = copy(x), copy(x)
            shadow, primal = autodiff(ForwardWithPrimal, resize!, Duplicated, Duplicated(y, dy), Const(n))
            @test primal === y
            @test shadow === dy
            @test length(y) == n
            @test Array(dy) == grad
        end
    end
end

# Converting the arguments with `cudaconvert` inside the differentiated code, as Oceananigans'
# `launch!` does, passes every activity annotation through the `cudaconvert` rules.
function weighted_square_kernel!(y, x, w)
    i = threadIdx().x
    y[i] = w[i] * x[i] * x[i]
    return nothing
end

function weighted_square!(y, x, w)
    args = map(cudaconvert, (y, x, w))
    @cuda threads = length(y) weighted_square_kernel!(args...)
    return nothing
end

# Holds both array and scalar data, so Enzyme annotates it as mixed activity
struct MixedActivity{A, T}
    data::A
    scale::T
end
Adapt.adapt_structure(to, m::MixedActivity) = Adapt.adapt(to, m.data)

@testset "cudaconvert" begin
    x = CuArray(Float64.(1:32))
    w = CuArray(Float64.(33:64))
    y = CUDA.zeros(Float64, 32)

    # a `Const` argument has a zero shadow
    dx = CUDA.ones(Float64, 32)
    dy = CUDA.zeros(Float64, 32)
    Enzyme.autodiff(Forward, weighted_square!, Const, Duplicated(y, dy), Duplicated(x, dx), Const(w))
    @test Array(dy) ≈ 2 .* Array(w) .* Array(x)

    dx2 = CUDA.fill(3.0, 32)
    dy .= 0
    dy2 = CUDA.zeros(Float64, 32)
    Enzyme.autodiff(Forward, weighted_square!, Const, BatchDuplicated(y, (dy, dy2)),
                    BatchDuplicated(x, (dx, dx2)), Const(w))
    @test Array(dy) ≈ 2 .* Array(w) .* Array(x)
    @test Array(dy2) ≈ 6 .* Array(w) .* Array(x)

    # a mixed-activity argument has its shadow boxed in a `Ref`
    m = MixedActivity(w, 2.0)
    dm = MixedActivity(CUDA.zeros(Float64, 32), 0.0)
    dx .= 0
    dy .= 1
    Enzyme.autodiff(set_runtime_activity(Reverse), weighted_square!, Const,
                    Duplicated(y, dy), Duplicated(x, dx), Duplicated(m, dm))
    @test Array(dx) ≈ 2 .* Array(w) .* Array(x)
    @test Array(dm.data) ≈ Array(x) .^ 2
end

# a reshaped array shares the memory of its parent, and its shadow that of the parent's shadow
function double_reshaped!(x)
    y = reshape(x, 8, 8)
    y .*= 2
    return nothing
end

@testset "Forward reshape" begin
    A = CUDA.ones(64)
    dA = CUDA.ones(64)
    Enzyme.autodiff(Forward, double_reshaped!, Const, Duplicated(A, dA))
    @test all(A .≈ 2)
    @test all(dA .≈ 2)
end

@testset "Forward Fill!" begin
    A = CUDA.ones(64)
    dA = CUDA.ones(64)
    Enzyme.autodiff(Forward, fill!, Duplicated(A, dA), Duplicated(2.0, 3.0))
    @test all(A .≈ 2.0)
    @test all(dA .≈ 3.0)
end

@testset "Reverse Fill!" begin
    A = CUDA.zeros(64)
    dA = CUDA.ones(64)
    res = Enzyme.autodiff(Reverse, fill!, Const, Duplicated(A, dA), Active(1.0))[1][2]
    @test res ≈ 64
    @test all(A .≈ 1)
    @test all(dA .≈ 0)
end

alloc(x) = CuArray{Float32, 1, CUDA.DeviceMemory}(undef, (x,))

@testset "Forward allocate" begin
    dup = Enzyme.autodiff(ForwardWithPrimal, alloc, Duplicated, Const(10))
    @test all(dup[1] .≈ 0.0)

    dup = Enzyme.autodiff(Forward, alloc, Duplicated, Const(10))
    @test all(dup[1] .≈ 0.0)
end

@testset "Reverse allocate" begin
    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(alloc)}, Duplicated, Const{Int})
    tape, prim, shad = fwd(Const(alloc), Const(10))
    @test all(shad .≈ 0.0)
end

svalloc(x) = CuArray{SVector{3, Float64}, 1, CUDA.DeviceMemory}(undef, (x,))

@testset "Allocate SVector" begin
    dup = Enzyme.autodiff(ForwardWithPrimal, svalloc, Duplicated, Const(10))
    @test all(iszero, Array(dup[1]))

    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(svalloc)}, Duplicated, Const{Int})
    tape, prim, shad = fwd(Const(svalloc), Const(10))
    @test all(iszero, Array(shad))
end

# an isbits struct without a `zero` method
struct FloatPair
    a::Float64
    b::Float64
end
pairalloc(x) = CuArray{FloatPair, 1, CUDA.DeviceMemory}(undef, (x,))

@testset "Allocate struct" begin
    dup = Enzyme.autodiff(ForwardWithPrimal, pairalloc, Duplicated, Const(10))
    @test all(==(FloatPair(0, 0)), Array(dup[1]))

    fwd, rev = Enzyme.autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(pairalloc)}, Duplicated, Const{Int})
    tape, prim, shad = fwd(Const(pairalloc), Const(10))
    @test all(==(FloatPair(0, 0)), Array(shad))
end

firstsum(x, y) = first(x .+ y)
@testset "Forward broadcast" begin
    x = CuArray(5*ones(5))
    y = CuArray(3*ones(5))
    dx = CuArray([1.0, 0.0, 0.0, 0.0, 0.0])
    dy = CuArray([0.2, 0.0, 0.1, 0.0, 0.0])
    # TODO enable once cuMemcpy derivatives are implemented
    #res = CUDA.@allowscalar autodiff(Forward, firstsum, Duplicated, Duplicated(x, dx), Duplicated(y, dy))
    #@test res[1] ≈ 8
    #@test res[2] ≈ 1.2
end

@testset "Forward sum" begin
    x = CuArray([1.0, 2.0, 3.0, 4.0])
    dx = CuArray([100., 300.0, 500.0, 700.0])
    res = Enzyme.autodiff(Forward, sum, Duplicated(x, dx))
    @test res[1] ≈ 100+300+500+700.
end

@testset "Reverse sum" begin
    x = CuArray([1.0, 2.0, 3.0, 4.0])
    dx = CuArray([0., 0.0, 0.0, 0.0])
    Enzyme.autodiff(Reverse, sum, Duplicated(x, dx))
    @test all(dx .≈ 1.0)
end


function setadd(out, x, y)
  out .= x .+ y
  nothing
end

@testset "Forward setadd" begin
    out = CuArray([0.0, 0.0, 0.0, 0.0])
    dout = CuArray([0.0, 0.0, 0.0, 0.0])
    x = CuArray([1.0, 2.0, 3.0, 4.0])
    dx = CuArray([100., 300.0, 500.0, 700.0])
    y = CuArray([5.0, 6.0, 7.0, 8.0])
    dy = CuArray([500., 600.0, 700.0, 800.0])
    res = Enzyme.autodiff(Forward, setadd, Duplicated(out, dout), Duplicated(x, dx), Duplicated(y, dy))
    @test all(dout .≈ dx .+ dy)
end

@testset "setadd sum" begin
    out = CuArray([0.0, 0.0, 0.0, 0.0])
    dout = CuArray([1.0, 1.0, 1.0, 1.0])
    x = CuArray([1.0, 2.0, 3.0, 4.0])
    dx = CuArray([0., 0.0, 0.0, 0.0])
    y = CuArray([5.0, 6.0, 7.0, 8.0])
    dy = CuArray([0., 0.0, 0.0, 0.0])
    res = Enzyme.autodiff(Reverse, setadd, Duplicated(out, dout), Duplicated(x, dx), Duplicated(y, dy))
    @test all(dx .≈ 1)
    @test all(dy .≈ 1)
end

sumsvabs2(x) = sum(sum.(abs2, x))

@testset "Reverse sum abs2 SVector" begin
    x = CuArray([SVector{3, Float64}(1, 2, 3), SVector{3, Float64}(4, 5, 6)])
    dx = CUDA.fill(zero(SVector{3, Float64}), 2)
    Enzyme.autodiff(Reverse, sumsvabs2, Active, Duplicated(x, dx))
    @test Array(dx) ≈ 2 .* Array(x)
end

sumsv(x) = sum(abs2, sum(x))

@testset "Reverse sum of SVectors" begin
    x = CuArray([SVector{3, Float64}(1, 2, 3), SVector{3, Float64}(4, 5, 6)])
    dx = CUDA.fill(zero(SVector{3, Float64}), 2)
    Enzyme.autodiff(Reverse, sumsv, Active, Duplicated(x, dx))
    @test Array(dx) ≈ fill(2 .* SVector{3, Float64}(5, 7, 9), 2)
end

sumabs2(x) = sum(abs2.(x))

@testset "Reverse sum abs2" begin
    x = CuArray([1.0, 2.0, 3.0, 4.0])
    dx = CuArray([0., 0.0, 0.0, 0.0])
    Enzyme.autodiff(Reverse, sumabs2, Active, Duplicated(x, dx))
    @test all(dx .≈ 2 .* x)
end

# TODO once reverse kernels are in
# function togpu(x)
#     x = CuArray(x)
#     square!(x)
# end

curef_alloc(x) = (CuRef{Float32}(1f0); x * x)
curef_square(x) = (r = CuRef{Float32}(x); r[] * r[])
curef_value(x) = CuRef(x)[]
curef_convert(x::Float64) = CuRef{Float32}(x)[]
function curef_overwrite(x)
    r = CuRef{Float32}(x)
    a = r[]
    r[] = 5f0
    return a * r[]
end
function curef_set(x)
    r = CuRef{Float32}()
    r[] = 2f0 * x
    return r[] * x
end
function curef_square!(y, x)
    r = CuRef{Float32}(x[])
    y[] = r[] * r[]
    return nothing
end

# forward mode reads and writes a box through the forward `unsafe_copyto!` rules in Enzyme.jl
const curef_forward = hasmethod(Enzyme.EnzymeRules.forward,
    Tuple{Enzyme.EnzymeRules.FwdConfig{true,true,1,false,false}, Const{typeof(unsafe_copyto!)},
          Type{Duplicated{CuPtr{Float32}}}, Duplicated{CuPtr{Float32}}, Duplicated{Ptr{Float32}}, Const{Int}})

@testset "CuRef" begin
    # allocating a box must not expose the allocator's statistics to Enzyme
    @test autodiff(Reverse, curef_alloc, Active, Active(3f0)) == ((6f0,),)

    # derivatives flow through values stored in a box
    @test autodiff(Reverse, curef_value, Active, Active(3f0))[1][1] ≈ 1f0
    @test autodiff(Reverse, curef_convert, Active, Active(3.0))[1][1] ≈ 1.0
    @test autodiff(Reverse, curef_square, Active, Active(3f0))[1][1] ≈ 6f0
    @test autodiff(Reverse, curef_set, Active, Active(3f0))[1][1] ≈ 12f0

    # overwriting a box drops the derivative of the old value
    @test autodiff(Reverse, curef_overwrite, Active, Active(3f0))[1][1] ≈ 5f0

    x = Ref(3f0); dx = (Ref(0f0), Ref(0f0))
    y = Ref(0f0); dy = (Ref(1f0), Ref(2f0))
    autodiff(Reverse, curef_square!, Const, BatchDuplicated(y, dy), BatchDuplicated(x, dx))
    @test dx[1][] ≈ 6f0
    @test dx[2][] ≈ 12f0

    if curef_forward
        @test autodiff(Forward, curef_alloc, Duplicated(3f0, 1f0)) == (6f0,)
        @test autodiff(Forward, curef_value, Duplicated(3f0, 1f0))[1] ≈ 1f0
        @test autodiff(Forward, curef_convert, Duplicated(3.0, 1.0))[1] ≈ 1.0
        @test autodiff(Forward, curef_square, Duplicated(3f0, 1f0))[1] ≈ 6f0
        @test autodiff(Forward, curef_set, Duplicated(3f0, 1f0))[1] ≈ 12f0
        dy = autodiff(Forward, curef_square, BatchDuplicated(3f0, (1f0, 2f0)))[1]
        @test dy[1] ≈ 6f0
        @test dy[2] ≈ 12f0
        @test autodiff(Forward, CuRef{Float32}, Duplicated(3f0, 1f0))[1][] ≈ 1f0
        @test autodiff(Forward, curef_overwrite, Duplicated(3f0, 1f0))[1] ≈ 5f0
    end
end
