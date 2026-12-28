# Calling a real library of device code: a matrix multiplication from NVIDIA's cuBLASDx, for
# which libmathdx generates LTO-IR on demand.

using libmathdx_jll

# linking device libraries needs nvJitLink, which isn't found in local toolkits, and
# libmathdx uses NVRTC from CUDA 13, as loaded by CUDA_Compiler_jll
if isdefined(CUDACore.CUDA_Compiler, :libnvJitLink) && libmathdx_jll.is_available() &&
   CUDACore.compiler_version() >= v"13"

using LinearAlgebra: mul!

function mathdx_check(status::Cint)
    status == 0 && return
    len = Ref{Csize_t}(0)
    @ccall libmathdx.commondxGetLastErrorStrSize(len::Ptr{Csize_t})::Cint
    msg = zeros(UInt8, len[] + 1)
    @ccall libmathdx.commondxGetLastErrorStr(C_NULL::Ptr{Cint}, len[]::Csize_t,
                                             msg::Ptr{UInt8})::Cint
    error("libmathdx error $status: ", GC.@preserve msg unsafe_string(pointer(msg)))
end

# generate `gemm(alpha*, A*, B*, beta*, C*)`, multiplying column-major `N`×`N` matrices of
# Float32 in shared memory using all `threads` threads of a block
function generate_gemm(N, threads, arch)
    desc = Ref{Clonglong}()
    mathdx_check(@ccall libmathdx.cublasdxCreateDescriptor(desc::Ptr{Clonglong})::Cint)
    code = Ref{Clonglong}()
    mathdx_check(@ccall libmathdx.commondxCreateCode(code::Ptr{Clonglong})::Cint)
    try
        # values of the `cublasdxOperatorType` enum, and of the enums they take
        for (operator, values) in (0 => [0],            # FUNCTION: MM
                                   1 => [N, N, N],      # SIZE
                                   2 => [0],            # TYPE: REAL
                                   3 => [5, 5, 5],      # PRECISION: F32
                                   4 => [100arch.major + 10arch.minor], # SM
                                   5 => [1],            # EXECUTION: BLOCK
                                   6 => [threads, 1, 1], # BLOCK_DIM
                                   9 => [0],            # API: SMEM
                                   10 => [0, 0, 0])     # ARRANGEMENT: COL_MAJOR
            if length(values) == 1
                mathdx_check(@ccall libmathdx.cublasdxSetOperatorInt64(
                    desc[]::Clonglong, operator::Cint, values[1]::Clonglong)::Cint)
            else
                mathdx_check(@ccall libmathdx.cublasdxSetOperatorInt64s(
                    desc[]::Clonglong, operator::Cint, length(values)::Csize_t,
                    Clonglong.(values)::Ptr{Clonglong})::Cint)
            end
        end
        mathdx_check(@ccall libmathdx.cublasdxSetOptionStr(
            desc[]::Clonglong, 0::Cint #= SYMBOL_NAME =#, "gemm"::Cstring)::Cint)

        target = Clonglong[100arch.major + 10arch.minor,
                           (baseline=0, arch=1, family=2)[arch.feature_set]]
        mathdx_check(@ccall libmathdx.commondxSetCodeOptionInt64s(
            code[]::Clonglong, 1::Cint #= TARGET_SM =#, 2::Csize_t,
            target::Ptr{Clonglong})::Cint)
        mathdx_check(@ccall libmathdx.cublasdxFinalizeCode(
            code[]::Clonglong, desc[]::Clonglong)::Cint)

        len = Ref{Csize_t}()
        mathdx_check(@ccall libmathdx.commondxGetCodeLTOIRSize(
            code[]::Clonglong, len::Ptr{Csize_t})::Cint)
        ltoir = Vector{UInt8}(undef, len[])
        mathdx_check(@ccall libmathdx.commondxGetCodeLTOIR(
            code[]::Clonglong, len[]::Csize_t, ltoir::Ptr{UInt8})::Cint)
        return ltoir
    finally
        @ccall libmathdx.commondxDestroyCode(code[]::Clonglong)::Cint
        @ccall libmathdx.cublasdxDestroyDescriptor(desc[]::Clonglong)::Cint
    end
end

struct GEMMLibrary{N,threads} <: CUDA.DeviceLibrary end

# generating code takes seconds
const gemm_cache = Dict{Any,Vector{UInt8}}()
function CUDA.device_code(::GEMMLibrary{N,threads}, arch) where {N,threads}
    ltoir = get!(() -> generate_gemm(N, threads, arch), gemm_cache, (N, threads, arch))
    return CUDA.DeviceCode(:ltoir, ltoir)
end

# GPUCompiler's NVVM back-end requires libNVVM from CUDA 13.5
@testset "cuBLASDx ($codegen)" for codegen in
        (CUDACore.compiler_version() >= v"13.5" ? (:nvptx, :nvvm) : (:nvptx,))
    function kernel(C, A, B, alpha, beta, ::Val{N}, ::Val{threads}) where {N,threads}
        batch = blockIdx().x
        a = CuStaticSharedArray(Float32, (N, N))
        b = CuStaticSharedArray(Float32, (N, N))
        c = CuStaticSharedArray(Float32, (N, N))
        range = threadIdx().x:threads:N*N
        offset = (batch - 1) * N * N
        @inbounds for i in range
            a[i] = A[offset+i]
            b[i] = B[offset+i]
            c[i] = C[offset+i]
        end
        sync_threads()
        CUDA.@devicecall GEMMLibrary{N,threads}().gemm(
            alpha::Ref{Float32}, a::Ptr{Float32}, b::Ptr{Float32},
            beta::Ref{Float32}, c::Ptr{Float32})::Cvoid
        sync_threads()
        @inbounds for i in range
            C[offset+i] = c[i]
        end
        return
    end

    N, threads, batches = 8, 32, 4
    A, B, C = (rand(Float32, N, N, batches) for _ in 1:3)
    dC = CuArray(C)
    @cuda threads blocks=batches codegen kernel(dC, CuArray(A), CuArray(B), 2f0, 0.5f0,
                                                Val(N), Val(threads))
    for i in 1:batches
        @views mul!(C[:, :, i], A[:, :, i], B[:, :, i], 2f0, 0.5f0)
    end
    @test Array(dC) ≈ C
end

end
