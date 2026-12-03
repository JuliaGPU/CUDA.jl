using cuBLAS

@test cuBLAS.functional()

@testset "version" begin
    @test cuBLAS.version() isa VersionNumber
    @test cuBLAS.version().major == cuBLAS.cublasGetProperty(CUDACore.MAJOR_VERSION)
    @test cuBLAS.version().minor == cuBLAS.cublasGetProperty(CUDACore.MINOR_VERSION)
    @test cuBLAS.version().patch == cuBLAS.cublasGetProperty(CUDACore.PATCH_LEVEL)
end

@testset "errors" begin
    err = CUBLASError(cuBLAS.CUBLAS_STATUS_INVALID_VALUE)
    # printing an error, e.g. from a fresh task, should not initialize CUDA
    msg, state = fetch(@async (sprint(showerror, err), CUDACore.task_local_state()))
    @test state === nothing
    @test startswith(msg, "CUBLASError: ")
    @test occursin("(code 7, CUBLAS_STATUS_INVALID_VALUE)", msg)
    if cuBLAS.version() >= v"11.6.1"
        @test occursin(unsafe_string(cuBLAS.cublasGetStatusString(err)), msg)
    else
        @test occursin("an invalid value was used as an argument", msg)
    end
end
