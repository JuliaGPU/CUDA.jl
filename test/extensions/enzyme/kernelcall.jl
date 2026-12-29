using Adapt
using Enzyme
using Test
using CUDA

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

function weighted_scale_cuda!(y, x, w, a)
    @cuda threads=length(y) WeightedScale(w)(y, x, a)
    return nothing
end

function weighted_scale_launch_false!(y, x, w, a)
    kernel = @cuda launch=false WeightedScale(w)(y, x, a)
    kernel(y, x, a; threads = length(y))
    return nothing
end

# launching a kernel object that captures an array
function launch_kernel!(kernel, y, x, a)
    kernel(y, x, a; threads = length(y))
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

    for f in (weighted_scale_capture!, weighted_scale_cuda!, weighted_scale_launch_false!)
        dx = CUDA.ones(32)
        dy = CUDA.zeros(32)
        Enzyme.autodiff(Forward, f, Const, Duplicated(y, dy), Duplicated(x, dx), Const(w),
                        Const(2f0))
        @test all(dy .≈ 4 .* w .* x)
        dx = CUDA.zeros(32)
        dy = CUDA.ones(32)
        Enzyme.autodiff(Reverse, f, Duplicated(y, dy), Duplicated(x, dx), Const(w),
                        Const(2f0))
        @test all(dx .≈ 4 .* w .* x)
    end

    kernel = @cuda launch=false WeightedScale(w)(y, x, 2f0)
    dx = CUDA.ones(32)
    dy = CUDA.zeros(32)
    Enzyme.autodiff(Forward, launch_kernel!, Const, Const(kernel), Duplicated(y, dy),
                    Duplicated(x, dx), Const(2f0))
    @test all(dy .≈ 4 .* w .* x)
    dx = CUDA.zeros(32)
    dy = CUDA.ones(32)
    Enzyme.autodiff(Reverse, launch_kernel!, Const(kernel), Duplicated(y, dy),
                    Duplicated(x, dx), Const(2f0))
    @test all(dx .≈ 4 .* w .* x)

    # launching a kernel compiled for a call that captures another array
    dx = CUDA.ones(32)
    dy = CUDA.zeros(32)
    Enzyme.autodiff(Forward, weighted_scale_other_callable!, Const, Duplicated(y, dy),
                    Duplicated(x, dx), Const(w), Const(2f0))
    @test all(dy .≈ 4 .* w .* x)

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
