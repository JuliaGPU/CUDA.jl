module ByVal

using CUDA, BenchmarkTools, Random
using CUDA: i32

const threads = 256

# simple add matrixes kernel
function kernel_add_mat(n, x1, x2, y)
    i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
    if i <= n
        @inbounds y[i] = x1[i] + x2[i]
    end
    return
end

@inline get_inputs3(indx_y, a, b, c)                            = (a, b, c)
@inline get_inputs3(indx_y, a1, a2, b1, b2, c1, c2)             = indx_y == 1 ? (a1, b1, c1) : (a2, b2, c2)
@inline get_inputs3(indx_y, a1, a2, a3, b1, b2, b3, c1, c2, c3) = indx_y == 1 ? (a1, b1, c1) : indx_y == 2 ? (a2, b2, c2) : (a3, b3, c3)

# add arrays of matrixes kernel
function kernel_add_mat_z_slices(n, vararg...)
    x1, x2, y = get_inputs3(blockIdx().y, vararg...)
    i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
    if i <= n
        @inbounds y[i] = x1[i] + x2[i]
    end
    return
end

function add_z_slices!(y, x1, x2)
    m1, n1 = size(x1[1]) #get size of first slice
    blocks = (m1 * n1 + threads - 1) ÷ threads
    # get length(x1) more blocks than needed to process 1 slice
    @cuda blocks = blocks, length(x1) threads = threads kernel_add_mat_z_slices(m1 * n1, x1..., x2..., y...)
end

function add!(y, x1, x2)
    m1, n1 = size(x1)
    blocks = (m1 * n1 + threads - 1) ÷ threads
    @cuda blocks = blocks, 1          threads = threads kernel_add_mat(m1 * n1, x1, x2, y)
end

# swap two arrays in a loop
function kernel_pingpong(n, a, b)
    i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
    if i <= n
        src, dst = a, b
        for _ in 1:8
            @inbounds dst[i] = src[i] * 0.5f0 + 1f0
            src, dst = dst, src
        end
    end
    return
end

function pingpong!(a, b)
    blocks = (length(a) + threads - 1) ÷ threads
    @cuda blocks threads kernel_pingpong(length(a), a, b)
end

# index a tuple dynamically
function kernel_lookup(n, y, x, t)
    i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
    if i <= n
        @inbounds y[i] = x[i] * t[i % length(t) + 1]
    end
    return
end

# the same, after choosing between two tuples
function kernel_select_lookup(n, y, x, t1, t2)
    i = (blockIdx().x-1i32) * blockDim().x + threadIdx().x
    if i <= n
        t = isodd(i) ? t1 : t2
        @inbounds y[i] = x[i] * t[i % length(t) + 1]
    end
    return
end

function lookup!(y, x, t...)
    blocks = (length(y) + threads - 1) ÷ threads
    kernel = length(t) == 1 ? kernel_lookup : kernel_select_lookup
    @cuda blocks threads kernel(length(y), y, x, t...)
end

function main()
    results = BenchmarkGroup()

    num_z_slices = 3
    Random.seed!(1)

    #m, n = 7, 5          # tiny to measure overhead
    #m, n = 521, 111
    #m, n = 1521, 1111
    #m, n = 3001, 1511    # prime numbers to test memory access correctness
    m, n = 3072, 1536    # 256 multiplier
    #m, n = 6007, 3001    # prime numbers to test memory access correctness

    x1 = [cu(randn(Float32, (m, n)) .+ Float32(0.5)) for i = 1:num_z_slices]
    x2 = [cu(randn(Float32, (m, n)) .+ Float32(0.5)) for i = 1:num_z_slices]
    y1 = [similar(x1[1]) for i = 1:num_z_slices]

    # reference down to bones add on GPU
    results["reference"] = @benchmark CUDA.@sync blocking=true add!($y1[1], $x1[1], $x2[1])

    # adding arrays in an array
    for slices = 1:num_z_slices
        results["slices=$slices"] = @benchmark CUDA.@sync blocking=true add_z_slices!($y1[1:$slices], $x1[1:$slices], $x2[1:$slices])
    end

    results["pingpong"] = @benchmark CUDA.@sync blocking=true pingpong!($x1[1], $y1[1])
    t1 = ntuple(Float32, 32)
    t2 = ntuple(i -> -Float32(i), 32)
    results["lookup"] = @benchmark CUDA.@sync blocking=true lookup!($y1[1], $x1[1], $t1)
    results["select and lookup"] = @benchmark CUDA.@sync blocking=true lookup!($y1[1], $x1[1], $t1, $t2)

    # BenchmarkTools captures inputs, JuliaCI/BenchmarkTools.jl#127, so forcibly free them
    CUDA.unsafe_free!.(x1)
    CUDA.unsafe_free!.(x2)
    CUDA.unsafe_free!.(y1)

    return results
end

end

ByVal.main()
