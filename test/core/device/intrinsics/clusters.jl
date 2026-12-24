@testset "thread block clusters" begin

# the barriers must survive to device IR on every Julia; on LLVM <= 16 they
# used to demote to a silent trap stub (runs on any hardware)
@testset "barrier codegen" begin
    @test @filecheck CUDA.code_llvm(Tuple{}) do
        @check "llvm.nvvm.barrier.cluster.arrive"
        @check "llvm.nvvm.barrier.cluster.wait"
        @check_not "gpu_exception_site"
        cluster_arrive()
        cluster_wait()
    end

    # PTX ISA 7.8 introduced sm_90, but `.relaxed` requires 8.0
    for (ptx, inst) in ((v"7.8", "barrier.cluster.arrive;"),
                        (v"8.0", "barrier.cluster.arrive.relaxed;"))
        ptx in CUDACore.ptxas_compat().ptx || continue
        @test @filecheck CUDA.code_ptx(Tuple{}; arch=sm"90", ptx, codegen=:nvptx) do
            @check "$inst"
            cluster_arrive_relaxed()
        end
    end
end

if capability(device()) >= v"9.0" && VERSION >= v"1.11-"

###########################################################################################

@testset "indexing" begin
    function f(A::AbstractArray{Int32,9})
        ti = threadIdx().x
        tj = threadIdx().y
        tk = threadIdx().z
        bi = blockIdxInCluster().x
        bj = blockIdxInCluster().y
        bk = blockIdxInCluster().z
        ci = clusterIdx().x
        cj = clusterIdx().y
        ck = clusterIdx().z
        A[ti,tj,tk,bi,bj,bk,ci,cj,ck] = 1
        nothing
    end

    threads = (3,5,7)
    clustersize = (2,2,2)
    blocks = (4,6,8)
    A = CUDA.zeros(Int32, threads..., clustersize..., (blocks .÷ clustersize)...)
    @cuda threads=threads blocks=blocks clustersize=clustersize f(A)

    @test all(==(1), Array(A))
end

###########################################################################################

@testset "distributed shared memory" begin
    function f(A::AbstractArray{Int32,3})
        ti = threadIdx().x
        nt = blockDim().x
        @assert 1<=ti<=nt
        bi = blockIdxInCluster().x
        nb = clusterDim().x
        @assert 1<=bi<=nb
        ci = clusterIdx().x
        nc = gridClusterDim().x
        @assert 1<=ci<=nc

        sm = CuStaticSharedArray(Int32, 8)
        for i in 1:nb
            sm[i] = -1
        end
        cluster_wait()

        for i in 1:nb
            dsm = CuDistributedSharedArray(sm, i)
            dsm[bi] = bi
        end
        cluster_wait()

        for i in 1:nb
            A[i,bi,ci] = sm[i]
        end
        return nothing
    end

    threads = 1
    clustersize = 4
    blocks = 16
    A = CUDA.zeros(Int32, clustersize, clustersize, blocks ÷ clustersize)
    @cuda threads=threads blocks=blocks clustersize=clustersize f(A)

    B = Array(A)
    goodB = [i for i in 1:clustersize, bi in 1:clustersize, ci in 1:blocks ÷ clustersize]
    @test B == goodB
end

###########################################################################################

end
end
