@testset "runtime code generation disabled (subprocess)" begin
    mktempdir() do dir
        # Add only preferences, keeping the active project's dependencies and preferences.
        write(joinpath(dir, "Project.toml"), """
            [extras]
            GPUCompiler = "61eb1bfa-7361-4325-ad38-22787b887f55"
            """)
        write(joinpath(dir, "LocalPreferences.toml"), """
            [GPUCompiler]
            runtime_codegen = false
            """)
        script = """
            using GPUCompiler, Test
            @test GPUCompiler.RUNTIME_CODEGEN === false
            # AcceleratedKernels' CUDACoreExt workload still fails to precompile on 1.12+.
            using CUDACore
            @test CUDACore.functional(true)
            a = CuArray{Int32}(undef, 3)
            copyto!(a, Int32[1, 2, 3])
            @test Array(a) == Int32[1, 2, 3]
            kernel(a) = nothing
            @test_throws r"runtime_codegen" @cuda kernel(a)
            CUDACore.unsafe_free!(a)
            synchronize()
            """
        load_path = join(["@", dir, "@stdlib"], Sys.iswindows() ? ';' : ':')
        proc, out, err = julia_exec(`--startup-file=no -e $script`,
                                  "JULIA_LOAD_PATH" => load_path)
        if !success(proc)
            print(stderr, out, err)
        end
        @test success(proc)
    end
end
