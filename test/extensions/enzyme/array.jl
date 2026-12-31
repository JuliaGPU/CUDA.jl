using Enzyme
using StaticArrays
using Test
using CUDA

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

    # Returning a reshaped shadow without the primal must not leak the primal DataRef.
    fwd_reshape_only(X, dX) =
        Enzyme.autodiff(Forward, x -> reshape(x, 8, 8), Duplicated, Duplicated(X, dX))[1]
    B = CUDA.ones(64)
    dB = CUDA.ones(64)
    dres = fwd_reshape_only(B, dB)
    GC.gc(true)
    CUDA.reclaim()
    @test B.data.rc.count[] == 1
    @test dB.data.rc.count[] == 2
    dres = nothing
    GC.gc(true)
    CUDA.reclaim()
    @test B.data.rc.count[] == 1
    @test dB.data.rc.count[] == 1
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
