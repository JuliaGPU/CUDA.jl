using Enzyme
using Test
using CUDA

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
