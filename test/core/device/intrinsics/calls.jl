using CUDACore: nvvm_call, @asmcall, collective
using Core: LLVMPtr

const plain = Val((:nounwind,))
const codegens = CUDACore.compiler_version() >= v"13.5" ? (:nvptx, :nvvm) : (:nvptx,)

@testset "operands and results: $codegen" for codegen in codegens
    function kernel(out, x::Int32)
        # a converted argument, and an immediate
        @inbounds out[1] = nvvm_call(Val(Symbol("llvm.smax.i32")), plain, Int32,
                                     Tuple{Int32,Int32}, Int64(x), Val(-2))
        @inbounds out[2] = nvvm_call(Val(Symbol("llvm.smax.i32")), plain, Int32,
                                     Tuple{Int32,Int32}, -x, Val(-2))

        # Tuples stand for multiple operands and results
        a, = nvvm_call(Val(Symbol("llvm.fshl.i32")), plain, Tuple{Int32},
                       Tuple{NTuple{2,Int32},Int32}, (x, x), 1)
        @inbounds out[3] = a

        # except for those of `VecElement`s, which are vectors
        vec = (VecElement(1f0), VecElement(2f0))
        v = nvvm_call(Val(Symbol("llvm.fabs.v2f32")), plain, NTuple{2,VecElement{Float32}},
                      Tuple{NTuple{2,VecElement{Float32}}}, (VecElement(-1f0), VecElement(2f0)))
        @inbounds out[4] = v === vec
        return
    end
    out = CUDA.zeros(Int32, 4)
    @cuda codegen=codegen kernel(out, Int32(42))
    @test Array(out) == [42, -2, 84, 1]
end

if v"8.0" in CUDACore.ptxas_compat().cap
@testset "multiple results: $codegen" for codegen in codegens
    @test @filecheck CUDA.code_ptx(Tuple{CuDeviceVector{UInt32,AS.Global}, LLVMPtr{UInt32,AS.Shared}}; arch=sm"80", codegen) do a, ptr
        @check "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{{.*}}, [[SECOND:%.+]]}, [%"
        @check "st.global.b32 {{.*}}, [[SECOND]];"
        x, y = nvvm_call(Val(Symbol("llvm.nvvm.ldmatrix.sync.aligned.m8n8.x2.b16.p3")), Val(collective),
                         NTuple{2,UInt32}, Tuple{LLVMPtr{UInt32,AS.Shared}}, ptr)
        @inbounds a[1] = y
        return
    end
end
end

# LLVM 15 and 16 define this intrinsic with an `i64*`
if v"8.0" in CUDACore.ptxas_compat().cap
@testset "typed pointers" begin
    @test @filecheck CUDA.code_ptx(Tuple{LLVMPtr{Int64,AS.Shared}}; arch=sm"80", codegen=:nvptx) do barrier
        @check "mbarrier.init.shared.b64"
        nvvm_call(Val(Symbol("llvm.nvvm.mbarrier.init.shared")), plain, Nothing,
                  Tuple{LLVMPtr{Int64,AS.Shared},Int32}, barrier, Val(4))
        return
    end
end
end

@testset "collective: $codegen" for codegen in codegens
    @inline shuffle(x) = @asmcall("shfl.sync.bfly.b32 \$0, \$1, 1, 31, -1;", "=r,r", true,
                                  UInt32, Tuple{UInt32}, x; attributes=collective)
    @inline shuffle_intrinsic(x) =
        nvvm_call(Val(Symbol("llvm.nvvm.shfl.sync.bfly.i32")), Val(collective), UInt32,
                  Tuple{UInt32,UInt32,UInt32,UInt32}, x, Val(1), Val(31), Val(0xffffffff))

    # the tests below can pass with only one of the attributes
    @test @filecheck CUDA.code_llvm(Tuple{CuDeviceVector{UInt32,AS.Global}}; codegen, raw=true, dump_module=true) do a
        @check "call i32 @llvm.nvvm.shfl.sync.bfly.i32({{.*}} #[[ATTRS:[0-9]+]]"
        @check "attributes #[[ATTRS]] = {{.*}}convergent{{.*}}nomerge"
        @inbounds a[1] = shuffle_intrinsic(a[1])
        return
    end
    @test @filecheck CUDA.code_llvm(Tuple{CuDeviceVector{UInt32,AS.Global}}; codegen, raw=true, dump_module=true) do a
        @check "call i32 asm sideeffect \"shfl.sync{{.*}} #[[ATTRS:[0-9]+]]"
        @check "attributes #[[ATTRS]] = {{.*}}convergent{{.*}}nomerge"
        @inbounds a[1] = shuffle(a[1])
        return
    end

    copies(f) = count("shfl.sync", sprint(io -> CUDA.code_ptx(io, f, Tuple{CuDeviceVector{UInt32,AS.Global}}; codegen)))

    # LLVM would thread the branches, executing the call separately for each side
    function between_branches(a)
        cond = threadIdx().x == 1
        cond && @inbounds a[1] = 1
        x = shuffle(threadIdx().x % UInt32)
        cond && @inbounds a[2] = x
        return
    end
    @test copies(between_branches) == 1

    # LLVM would merge identical calls
    function in_branches(a)
        if threadIdx().x == 1
            @inbounds a[1] = shuffle(UInt32(1))
        else
            @inbounds a[2] = shuffle(UInt32(1))
        end
        return
    end
    @test copies(in_branches) == 2
end
