@testset "@hostcall syntax" begin
    f(x) = x
    # the return type is required unless async
    @test_throws LoadError @eval @hostcall f(1)
    @test_throws LoadError @eval @hostcall async=true f(1)::Int
    @test_throws LoadError @eval @hostcall lanes=:all f(1)::Int
    @test_throws LoadError @eval @hostcall f(1; y=2)::Int
    ex = @macroexpand @hostcall f(1, 2.0)::Int
    @test Meta.isexpr(ex, :call) && ex.args[1] == GlobalRef(CUDACore, :hostcall)
    @test ex.args[3] == :Int
    ex = @macroexpand @hostcall async=true f(1)
    @test Meta.isexpr(ex, :call) && ex.args[1] == GlobalRef(CUDACore, :hostcall_async)
    ex = @macroexpand @hostcall async=true f(1)::Nothing
    @test Meta.isexpr(ex, :call) && ex.args[1] == GlobalRef(CUDACore, :hostcall_async)
    ex = @macroexpand @hostcall f(x::Float32)::Int
    @test Meta.isexpr(ex.args[4], :call) && ex.args[4].args[1].name == :convert
end

@testset "non-isbits values" begin
    # values are shipped in their Julia layout, so they have to be isbits
    badrt() = (@hostcall string(1)::String; nothing)
    @test_throws "hostcall return types must be isbits" @cuda launch=false badrt()
    badarg() = (@hostcall length("literal")::Int; nothing)
    @test_throws "hostcall functions and arguments must be isbits" @cuda launch=false badarg()
end

@testset "128-bit integers" begin
    # before Julia 1.12, x86 hosts align 128-bit integers to 8 bytes, the device to 16
    wide(x) = (@hostcall async=true identity((Int64(1), Int128(x))); nothing)
    if Base.datatype_alignment(Int128) != 16
        @test_throws "only supported on Julia 1.12" @cuda launch=false wide(1)
    else
        @test @cuda(launch=false, wide(1)) isa CUDACore.HostKernel
    end
end

@testset "memory model" begin
    # mailbox accesses are system-scope, with fences and sleeps where available
    function probe(client, out)
        port = CUDACore.hostcall_open(client, UInt64(1))
        port, _ = CUDACore.hostcall_send!(port) do pkt end
        port, _ = CUDACore.hostcall_recv!(port) do pkt
            out[1] = unsafe_load(reinterpret(Core.LLVMPtr{UInt64,AS.Global}, pkt))
        end
        CUDACore.hostcall_close!(port)
        return
    end
    tt = Tuple{CUDACore.HostcallClient, CuDeviceVector{UInt64,1}}
    modern = sprint(io -> CUDA.code_ptx(io, probe, tt; arch=sm"70", codegen=:nvptx))
    @test occursin("ld.relaxed.sys.global.u32", modern)
    @test occursin("st.relaxed.sys.global.u32", modern)
    @test occursin("st.release.sys.global.u32", modern)     # the doorbell
    @test occursin("fence.acq_rel.sys", modern)
    @test occursin("nanosleep", modern)

    legacy = sprint(io -> CUDA.code_ptx(io, probe, tt; arch=sm"60", codegen=:nvptx))
    @test occursin("ld.volatile.global.u32", legacy)
    @test occursin("st.volatile.global.u32", legacy)
    @test occursin("membar.sys", legacy)
    @test !occursin("nanosleep", legacy)

    # the port locks are device-scope; check them in LLVM IR, as the PTX spelling of the
    # ordering and scope qualifiers varies between back-ends
    llvm = sprint(io -> CUDA.code_llvm(io, probe, tt))
    @test occursin(r"atomicrmw or .*syncscope\(\"device\"\)", llvm)

    for ptx in (modern, legacy)
        @test occursin("activemask", ptx)
        @test occursin("bar.warp.sync", ptx)
    end
end
