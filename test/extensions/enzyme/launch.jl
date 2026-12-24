using Adapt
using Enzyme, EnzymeCore
using GPUCompiler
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
