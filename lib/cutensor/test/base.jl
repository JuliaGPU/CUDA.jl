@testset "base" begin

using LinearAlgebra, Random

@test cuTENSOR.functional()
@test cuTENSOR.version() isa VersionNumber

@testset "type basics" begin
    N = 2
    dmax = 2^div(18,N)
    dims = rand(2:dmax, N)
    p = randperm(N)
    indsA = collect(('a':'z')[1:N])
    dimsA = dims
    A = rand(Float64, dimsA...)
    dA = CuArray(A)
    p = randperm(N)
    indsA = collect(('a':'z')[1:N])
    ctA = CuTensor(dA, indsA)
    @test length(ctA) == length(A)
    @test size(ctA) == size(A)
    @test size(ctA, 1) == size(A, 1)
    @test ndims(ctA) == ndims(A)
    @test strides(ctA) == strides(A)
    @test eltype(ctA) == eltype(A)
end

@testset "operations don't accumulate resources" begin
    A = CuArray(rand(Float32, 4, 4))
    B = similar(A)
    A_bs = cuTENSOR.CuTensorBS([A], [1, 1], [(4,), (4,)], [(1, 1)], [1, 2])

    held = length(CUDACore.resource_holds.reclaim)
    plan = cuTENSOR.plan_permutation(A, [1, 2], cuTENSOR.OP_IDENTITY, B, [2, 1])
    CUDACore.unsafe_free!(plan)     # as operations do after executing their plan
    foreach(finalize, (plan, cuTENSOR.CuTensorDescriptor(A),
                       cuTENSOR.CuTensorBSDescriptor(A_bs)))
    CUDACore.pool_status(devnull)   # releases what doesn't need to wait for the GPU
    @test length(CUDACore.resource_holds.reclaim) <= held
end

end
