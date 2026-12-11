using Random

n = 256

function apply_seed(seed)
    if seed === missing
        # should result in different numbers across launches
        Random.seed!()
        # XXX: this currently doesn't work, because of the definition in Base,
        #      `seed!(r::MersenneTwister=default_rng())`, which breaks overriding
        #      `default_rng` with a non-MersenneTwister RNG.
    elseif seed !== nothing
        # should result in the same numbers
        Random.seed!(seed)
    elseif seed === nothing
        # should result in different numbers across launches,
        # as determined by the seed set during module loading.
    end
end

@testset "rand($T), seed $seed" for T in (Int16, Int32, Int64, Int128,
                                          UInt16, UInt32, UInt64, UInt128,
                                          Float16, Float32, Float64,
                                          ComplexF16, ComplexF32, ComplexF64,
                                          Complex{Int16}, Complex{Int32}, Complex{Int64},
                                          Complex{UInt16}, Complex{UInt32}, Complex{UInt64}),
                                    seed in (nothing, #=missing,=# 1234)
    # different kernel invocations should get different numbers
    @testset "across launches" begin
        function kernel(A::AbstractArray{T}, seed) where {T}
            apply_seed(seed)
            tid = threadIdx().x
            A[tid] = rand(T)
            return nothing
        end

        a = CUDA.zeros(T, n)
        b = CUDA.zeros(T, n)

        @cuda threads=n kernel(a, seed)
        @cuda threads=n kernel(b, seed)

        if seed === nothing || seed === missing
            @test Array(a) != Array(b)
        else
            @test Array(a) == Array(b)
        end
    end

    # multiple calls to rand should get different numbers
    @testset "across calls" begin
        function kernel(A::AbstractArray{T}, B::AbstractArray{T}, seed) where {T}
            apply_seed(seed)
            tid = threadIdx().x
            A[tid] = rand(T)
            B[tid] = rand(T)
            return nothing
        end

        a = CUDA.zeros(T, n)
        b = CUDA.zeros(T, n)

        @cuda threads=n kernel(a, b, seed)

        @test Array(a) != Array(b)
    end

    # different threads should get different numbers
    @testset "across threads" for active_dim in 1:6
        function kernel(A::AbstractArray{T}, seed) where {T}
            apply_seed(seed)
            id = threadIdx().x*threadIdx().y*threadIdx().z*blockIdx().x*blockIdx().y*blockIdx().z
            A[id] = rand(T)
            return nothing
        end

        tx, ty, tz, bx, by, bz = [dim == active_dim ? 3 : 1 for dim in 1:6]
        a = CUDA.zeros(T, 3)

        @cuda threads=(tx, ty, tz) blocks=(bx, by, bz) kernel(a, seed)

        # NOTE: we don't just generate two numbers and compare them, instead generating a
        #       couple more and checking they're not all the same, in order to avoid
        #       occasional collisions with lower-precision types (i.e., Float16).
        @test length(unique(Array(a))) > 1
    end
end

@testset "basic randn($T), seed $seed" for T in (Float16, Float32, Float64,
                                                 ComplexF16, ComplexF32, ComplexF64),
                                           seed in (nothing, #=missing,=# 1234)
    function kernel(A::AbstractArray{T}, seed) where {T}
        apply_seed(seed)
        tid = threadIdx().x
        A[tid] = randn(T)
        return
    end

    a = CUDA.zeros(T, n)
    b = CUDA.zeros(T, n)

    @cuda threads=n kernel(a, seed)
    @cuda threads=n kernel(b, seed)

    if seed === nothing || seed === missing
        @test Array(a) != Array(b)
    else
        @test Array(a) == Array(b)
    end
end

@testset "randn in complex kernels" begin
    # Test that randn works in deeply-nested kernel code (JuliaGPU/CUDA.jl#xxxx),
    # which used to fail due to recursion in the Ziggurat rejection sampling.
    function complex_randn_kernel(result)
        i = threadIdx().x
        s = 0.0
        x = 0.5
        for j in 1:20
            x = sin(x) * cos(x + randn())
            s += x * randn() + randexp()
        end
        result[i] = s
        return
    end

    a = CUDA.zeros(64)
    @cuda threads=64 complex_randn_kernel(a)
    @test !all(==(0.0), Array(a))
end

@testset "basic randexp($T), seed $seed" for T in (Float16, Float32, Float64),
                                           seed in (nothing, #=missing,=# 1234)
    function kernel(A::AbstractArray{T}, seed) where {T}
        apply_seed(seed)
        tid = threadIdx().x
        A[tid] = randexp(T)
        return
    end

    a = CUDA.zeros(T, n)
    b = CUDA.zeros(T, n)

    @cuda threads=n kernel(a, seed)
    @cuda threads=n kernel(b, seed)

    if seed === nothing || seed === missing
        @test Array(a) != Array(b)
    else
        @test Array(a) == Array(b)
    end
end

@testset "randexp tables in global memory" begin
    # the tables are indexed by a random value, so threads of a warp read different entries,
    # which constant memory would serialize
    function kernel(A)
        A[1] = randexp()
        return
    end
    ptx = sprint(io->CUDA.code_ptx(io, kernel, Tuple{CuDeviceVector{Float64,AS.Global}};
                                   kernel=true, dump_module=true))
    for table in (:ke, :we, :fe)
        # declarations without their initializers; every use of a table emits its own
        # copy, with a numeric suffix
        decls = [split(line, " = ")[1] for line in eachline(IOBuffer(ptx))
                 if occursin(Regex("^\\.\\S.* gpu_$(table)_data\\d*\\["), line)]
        @test !isempty(decls)
        @test all(startswith(".global "), decls)
    end
end
