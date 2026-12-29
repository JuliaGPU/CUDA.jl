# TODO: unify with Base.@atomic
using CUDA: @atomic, AtomicError
using BFloat16s: BFloat16
import UnsafeAtomics

@testset "atomics (low-level)" begin

# tested on all natively-supported atomics

@testset "atomic_add" begin
    types = [Int32, Int64, UInt32, UInt64, Float32]
    capability(device()) >= v"6.0" && push!(types, Float64)
    capability(device()) >= v"7.0" && push!(types, Float16)

    @testset for T in types
        a = CuArray(T[0])

        function kernel(a, b)
            CUDA.atomic_add!(pointer(a), b)
            return
        end

        @cuda threads=1024 kernel(a, one(T))
        @test Array(a)[1] == 1024
    end

    # PTX's addition flushes Float32 subnormals on global memory, which LLVM 24 only accepts
    # instead of a compare-and-swap loop when the IR says so (#3656). libNVVM always selects
    # the instruction, so GPUCompiler only annotates the IR for NVPTX.
    @test @filecheck CUDA.code_llvm(Tuple{CuDeviceVector{Float32,1}}; raw=true, codegen=:nvptx) do a
        @check "atomicrmw fadd {{.*}} !atomic.ignore.denormal.mode"
        CUDA.atomic_add!(pointer(a), 1f0)
        return
    end
    @test @filecheck CUDA.code_ptx(Tuple{CuDeviceVector{Float32,1}}) do a
        @check "atom{{.*}}.global.add.f32"
        @check_not "cas"
        CUDA.atomic_add!(pointer(a), 1f0)
        return
    end
end

@testset "atomic_sub" begin
    types = [Int32, Int64, UInt32, UInt64]

    @testset for T in types
        a = CuArray(T[2048])

        function kernel(a, b)
            CUDA.atomic_sub!(pointer(a), b)
            return
        end

        @cuda threads=1024 kernel(a, one(T))
        @test Array(a)[1] == 1024
    end
end

@testset "atomic_inc" begin
    @testset for T in [Int32]
        a = CuArray(T[0])

        function kernel(a, b)
            CUDA.atomic_inc!(pointer(a), b)
            return
        end

        @cuda threads=768 kernel(a, T(512))
        @test Array(a)[1] == 255
    end
end

@testset "atomic_dec" begin
    @testset for T in [Int32]
        a = CuArray(T[1024])

        function kernel(a, b)
            CUDA.atomic_dec!(pointer(a), b)
            return
        end

        @cuda threads=256 kernel(a, T(512))
        @test Array(a)[1] == 257
    end
end

@testset "atomic_xchg" begin
    @testset for T in [Int32, Int64, UInt32, UInt64]
        a = CuArray([zero(T)])

        function kernel(a, b)
            CUDA.atomic_xchg!(pointer(a), b)
            return
        end

        @cuda threads=1024 kernel(a, one(T))
        @test Array(a)[1] == one(T)
    end
end

@testset "atomic_and" begin
    @testset for T in [Int32, Int64, UInt32, UInt64]
        a = CuArray(T[1023])

        function kernel(a, T)
            i = threadIdx().x - 1
            k = 1
            for i = 1:i
                k *= 2
            end
            b = 1023 - k  # 1023 - 2^i
            CUDA.atomic_and!(pointer(a), T(b))
            return
        end

        @cuda threads=10 kernel(a, T)
        @test Array(a)[1] == zero(T)
    end
end

@testset "atomic_or" begin
    @testset for T in [Int32, Int64, UInt32, UInt64]
        a = CuArray(T[0])

        function kernel(a, T)
            i = threadIdx().x
            b = 1  # 2^(i-1)
            for i = 1:i
                b *= 2
            end
            b /= 2
            CUDA.atomic_or!(pointer(a), T(b))
            return
        end

        @cuda threads=10 kernel(a, T)
        @test Array(a)[1] == 1023
    end
end

@testset "atomic_xor" begin
    @testset for T in [Int32, Int64, UInt32, UInt64]
        a = CuArray(T[1023])

        function kernel(a, T)
            i = threadIdx().x
            b = 1  # 2^(i-1)
            for i = 1:i
                b *= 2
            end
            b /= 2
            CUDA.atomic_xor!(pointer(a), T(b))
            return
        end

        @cuda threads=10 kernel(a, T)
        @test Array(a)[1] == 0
    end
end

@testset "atomic_cas" begin
    types = [Int32, Int64, UInt32, UInt64]
    capability(device()) >= v"7.0" && append!(types, [UInt16, BFloat16])

    @testset for T in types
        a = CuArray(T[0])

        function kernel(a, b, c)
            CUDA.atomic_cas!(pointer(a), b, c)
            return
        end

        @cuda threads=1024 kernel(a, zero(T), one(T))
        @test Array(a)[1] == 1
    end
end

@testset "atomic_max" begin
    types = [Int32, Int64, UInt32, UInt64]

    @testset for T in types
        a = CuArray([zero(T)])

        function kernel(a, T)
            i = threadIdx().x
            CUDA.atomic_max!(pointer(a), T(i))
            return
        end

        @cuda threads=1024 kernel(a, T)
        @test Array(a)[1] == 1024
    end
end

@testset "atomic_min" begin
    types = [Int32, Int64, UInt32, UInt64]

    @testset for T in types
        a = CuArray(T[1024])

        function kernel(a, T)
            i = threadIdx().x
            CUDA.atomic_min!(pointer(a), T(i))
            return
        end

        @cuda threads=1024 kernel(a, T)
        @test Array(a)[1] == 1
    end
end

@testset "shared memory" begin
    function kernel()
        shared = CuStaticSharedArray(Float32, 1)
        @atomic shared[threadIdx().x] += 0f0
        return
    end

    CUDA.@sync @cuda kernel()
end

end

@testset "atomics (high-level)" begin

# tested on all types supported by atomic_cas! (which empowers the fallback definition)

@testset "add" begin
    types = [Int32, Int64, UInt32, UInt64, Float32, Float64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16, Float16])

    @testset for T in types
        a = CuArray([zero(T)])

        function kernel(T, a)
            @atomic a[1] = a[1] + 1
            @atomic a[1] += 1
            return
        end

        @cuda threads=1024 kernel(T, a)
        @test Array(a)[1] == 2048
    end
end

@testset "sub" begin
    types = [Int32, Int64, UInt32, UInt64, Float32, Float64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16, Float16])

    @testset for T in types
        a = CuArray(T[2048])

        function kernel(T, a)
            @atomic a[1] = a[1] - 1
            @atomic a[1] -= 1
            return
        end

        @cuda threads=1024 kernel(T, a)
        @test Array(a)[1] == 0
    end
end

@testset "mul" begin
    types = [Int32, Int64, UInt32, UInt64, Float32, Float64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16, Float16])

    @testset for T in types
        a = CuArray(T[1])

        function kernel(T, a)
            @atomic a[1] = a[1] * 2
            @atomic a[1] *= 2
            return
        end

        @cuda threads=5 kernel(T, a)
        @test Array(a)[1] == 1024
    end
end

@testset "div" begin
    types = [Int32, Int64, UInt32, UInt64, Float32, Float64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16, Float16])

    @testset for T in types
        a = CuArray(T[1024])

        function kernel(T, a)
            @atomic a[1] = a[1] / 2
            @atomic a[1] /= 2
            return
        end

        @cuda threads=5 kernel(T, a)
        @test Array(a)[1] == 1
    end
end

@testset "and" begin
    types = [Int32, Int64, UInt32, UInt64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16])

    @testset for T in types
        a = CuArray([~zero(T), ~zero(T)])

        function kernel(T, a)
            i = threadIdx().x
            mask = ~(T(1) << (i-1))
            @atomic a[1] = a[1] & mask
            @atomic a[2] &= mask
            return
        end

        @cuda threads=8*sizeof(T) kernel(T, a)
        @test Array(a)[1] == zero(T)
        @test Array(a)[2] == zero(T)
    end
end

@testset "or" begin
    types = [Int32, Int64, UInt32, UInt64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16])

    @testset for T in types
        a = CuArray([zero(T), zero(T)])

        function kernel(T, a)
            i = threadIdx().x
            mask = T(1) << (i-1)
            @atomic a[1] = a[1] | mask
            @atomic a[2] |= mask
            return
        end

        @cuda threads=8*sizeof(T) kernel(T, a)
        @test Array(a)[1] == ~zero(T)
        @test Array(a)[2] == ~zero(T)
    end
end

@testset "xor" begin
    types = [Int32, Int64, UInt32, UInt64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16])

    @testset for T in types
        a = CuArray([zero(T), zero(T)])

        function kernel(T, a)
            i = threadIdx().x
            mask = T(1) << ((i-1)%(8*sizeof(T)))
            @atomic a[1] = a[1] ⊻ mask
            @atomic a[2] ⊻= mask
            return
        end

        nb = 4
        @cuda threads=(8*sizeof(T)+nb) kernel(T, a)
        @test Array(a)[1] == ~zero(T) & ~((one(T) << nb) - one(T))
        @test Array(a)[2] == ~zero(T) & ~((one(T) << nb) - one(T))
    end
end

@testset "max" begin
    types = [Int32, Int64, UInt32, UInt64, Float32, Float64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16, Float16])

    @testset for T in types
        a = CuArray([zero(T)])

        function kernel(T, a)
            i = threadIdx().x
            @atomic a[1] = max(a[1], i)
            return
        end

        @cuda threads=32 kernel(T, a)
        @test Array(a)[1] == 32
    end
end

@testset "min" begin
    types = [Int32, Int64, UInt32, UInt64, Float32, Float64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16, Float16])

    @testset for T in types
        a = CuArray([typemax(T)])

        function kernel(T, a)
            i = threadIdx().x
            @atomic a[1] = min(a[1], i)
            return
        end

        @cuda threads=32 kernel(T, a)
        @test Array(a)[1] == 1
    end
end

@testset "shift" begin
    types = [Int32, Int64, UInt32, UInt64]
    capability(device()) >= v"7.0" && append!(types, [Int16, UInt16])

    @testset for T in types
        a = CuArray([one(T)])

        function kernel(T, a)
            @atomic a[1] <<= 1
            return
        end

        @cuda threads=8 kernel(T, a)
        @test Array(a)[1] == 1<<8
    end
end

# other types are modified with a compare-and-swap loop on an integer of the same size
@testset "complex" begin
    types = [ComplexF16, ComplexF32]
    # 128-bit compare-and-swap requires sm_90
    capability(device()) >= v"9.0" && push!(types, ComplexF64)

    @testset for T in types
        a = CuArray([zero(T)])

        function add_kernel(a, b)
            @atomic a[1] = a[1] + b
            @atomic a[1] += b
            return
        end

        @cuda threads=256 add_kernel(a, T(1, -2))
        @test Array(a)[1] == T(512, -1024)

        function mul_kernel(a)
            @atomic a[1] *= im
            return
        end

        a = CuArray([one(T)])
        @cuda threads=3 mul_kernel(a)
        @test Array(a)[1] == -im
    end
end

@testset "macro" begin

    @testset "NaN" begin
        f(x,y) = 3x + 2y

        function kernel(x)
            CUDA.@atomic x[1] = f(x[1],42f0)
            nothing
        end

        a = CuArray([0f0])
        @cuda kernel(a)
        @test Array(a)[1] ≈ 84

        a = CuArray([NaN32])
        @cuda kernel(a)
        @test isnan(Array(a)[1])
    end

    @testset "NaN payloads ($T)" for T in (Float32, Float16)
        # the operation stores a NaN with another payload, as a racing thread could, so
        # the compare-and-swap fails and the update has to be retried
        other = reinterpret(T, reinterpret(Base.uinttype(T), T(NaN)) | one(Base.uinttype(T)))
        function kernel(x, other)
            g(old, new) = (unsafe_store!(pointer(x), other); new)
            CUDA.@atomic x[1] = g(x[1], one(eltype(x)))
            nothing
        end

        a = CuArray([T(NaN)])
        @cuda kernel(a, other)
        @test Array(a)[1] == one(T)
    end

    @testset "bounds checking" begin
        function kernel(a, I...)
            @atomic a[I...] += 1
            return
        end
        function kernel_inbounds(a, I...)
            @inbounds @atomic a[I...] += 1
            return
        end

        a = CUDA.zeros(Int32, 2, 2)
        @cuda kernel(a, 4)
        @cuda kernel(a, 1, 2)
        @test Array(a) == [0 1; 0 1]

        @test_throws CUDACore.KernelException begin
            @cuda kernel(a, 5)
            synchronize()
        end
        # the linear index is in bounds, but the first index isn't
        @test_throws CUDACore.KernelException begin
            @cuda kernel(a, 3, 1)
            synchronize()
        end

        # `@inbounds` elides the check, so (3, 1) updates a[1, 2], which it linearizes to.
        # `--check-bounds=yes`, which `Pkg.test` passes on Julia 1.10 and 1.11, keeps it.
        if Base.JLOptions().check_bounds != 1
            @cuda kernel_inbounds(a, 3, 1)
            @test Array(a) == [0 2; 0 1]
        end
    end

    @testset "begin and end" begin
        function kernel(a, b)
            @atomic a[end] += 1
            @atomic a[begin] = a[begin] + 2
            @atomic a[max(begin, end - 1)] -= 1
            @atomic (b.x)[end, begin] += 1
            return
        end

        a = CUDA.zeros(Int32, 3)
        b = CUDA.zeros(Int32, 2, 2)
        @cuda kernel(a, (; x=b))
        @test Array(a) == [2, -1, 1]
        @test Array(b) == [0 0; 1 0]
    end

    @test_throws AtomicError("right-hand side of an @atomic assignment should be a call") @macroexpand begin
        @atomic a[1] = 1
    end
    @test_throws AtomicError("right-hand side of an @atomic assignment should be a call") @macroexpand begin
        @atomic a[1] = b ? 1 : 2
    end

    @test_throws AtomicError("right-hand side of a non-inplace @atomic assignment should reference the left-hand side") @macroexpand begin
        @atomic a[1] = a[2] + 1
    end

    @test_throws AtomicError("unknown @atomic expression") @macroexpand begin
        @atomic wat(a[1])
    end

    @test_throws AtomicError("@atomic should be applied to an array reference expression") @macroexpand begin
        @atomic a = a + 1
    end
end

@testset "shared memory" begin
    # test that atomic operations on shared memory work
    # https://github.com/JuliaGPU/CUDA.jl/issues/311

    function kernel(a)
        b = CUDA.CuStaticSharedArray(Int, 1)

        if threadIdx().x == 1
            b[] = a[]
        end
        sync_threads()

        CUDA.atomic_add!(pointer(b), 1)
        sync_threads()

        if threadIdx().x == 1
            a[] = b[]
        end
        return
    end

    a = CuArray([0])
    @cuda threads=16 kernel(a)
    @test Array(a) == [16]
end

@testset "shared memory bug" begin
    # shared memory atomics resulted in illegal memory accesses
    # https://github.com/JuliaGPU/CUDA.jl/issues/558

    function kernel()
        tid = threadIdx().x
        shared = CuStaticSharedArray(Float32, 4)
        CUDA.atomic_add!(pointer(shared, tid), shared[tid + 2])
        sync_threads()
        CUDA.atomic_add!(pointer(shared, tid), shared[tid + 2])
        return
    end

    @cuda threads=2 kernel()
    synchronize()
end

end


@testset "memory scopes" begin

dev_cap = capability(device())
system_scope_supported = dev_cap >= v"6.0" &&
                         (!Sys.iswindows() || dev_cap >= v"7.0") &&
                         (!CUDA.is_tegra() || dev_cap >= v"7.2")

@testset "reflection" begin
    # what LLVM spells out depends on the target: sm_5x has no scope qualifiers at all,
    # sm_6x adds them, and sm_70+ also spells out the (relaxed) semantics.
    function cas_pattern(cap, scope)
        sem = cap >= v"7.0" ? ".relaxed" : ""
        qual = cap >= v"6.0" ? ".$scope" : ""
        "atom$sem$qual.global.cas.b32"
    end

    # atomicrmw carries the scope in the IR; whether the back-end spells it out in PTX
    # depends on the LLVM version, so check the IR rather than the PTX.
    @test @filecheck CUDA.code_llvm(Tuple{CuDeviceVector{Int32,1}}) do a
        @check "atomicrmw add {{.*}} syncscope(\"device\")"
        CUDA.atomic_add!(pointer(a), Int32(1))
        return
    end
    @test @filecheck CUDA.code_llvm(Tuple{CuDeviceVector{Int32,1}}) do a
        @check "atomicrmw add {{.*}} syncscope(\"block\")"
        CUDA.atomic_add!(pointer(a), Int32(1), Val(:block))
        return
    end
    @test @filecheck CUDA.code_llvm(Tuple{CuDeviceVector{Int32,1}}) do a
        @check "atomicrmw add"
        @check_not "syncscope"
        CUDA.atomic_add!(pointer(a), Int32(1), Val(:system))
        return
    end

    for (arch, cap) in ((nothing, dev_cap), (sm"61", v"6.1"), (sm"50", v"5.0"))
        kwargs = arch === nothing ? (;) : (; arch, codegen=:nvptx)
        @test @filecheck CUDA.code_ptx(Tuple{CuDeviceVector{Int32,1}}; kwargs...) do a
            @check cas_pattern(cap, "gpu")
            CUDA.atomic_cas!(pointer(a), Int32(0), Int32(1))
            return
        end
        @test @filecheck CUDA.code_ptx(Tuple{CuDeviceVector{Int32,1}}; kwargs...) do a
            @check cas_pattern(cap, "cta")
            CUDA.atomic_cas!(pointer(a), Int32(0), Int32(1), Val(:block))
            return
        end
        if cap >= v"6.0"
            @test @filecheck CUDA.code_ptx(Tuple{CuDeviceVector{Int32,1}}; kwargs...) do a
                @check cas_pattern(cap, "sys")
                CUDA.atomic_cas!(pointer(a), Int32(0), Int32(1), Val(:system))
                return
            end
        end
    end

    # Bounds-checking exception paths must not introduce system atomics (#3187).
    function checked_store(a)
        a[1] = Int32(42)
        return
    end
    ptx = sprint(io -> CUDA.code_ptx(io, checked_store, Tuple{CuDeviceVector{Int32,1}};
                                    arch=sm"61", codegen=:nvptx, kernel=true,
                                    dump_module=true))
    @test occursin("atom.gpu", ptx)
    @test !occursin(r"(?:atom|red)\.sys", ptx)

    if dev_cap >= v"7.0"
        # 16-bit CAS uses inline assembly, which spells out the scope too
        @test @filecheck CUDA.code_ptx(Tuple{CuDeviceVector{Int16,1}}) do a
            @check "atom.relaxed.gpu.global.cas.b16"
            CUDA.atomic_cas!(pointer(a), Int16(0), Int16(1))
            return
        end
        @test @filecheck CUDA.code_ptx(Tuple{CuDeviceVector{Int16,1}}) do a
            @check "atom.relaxed.cta.global.cas.b16"
            CUDA.atomic_cas!(pointer(a), Int16(0), Int16(1), Val(:block))
            return
        end
    end
end

@testset "block scope" begin
    a = CuArray(Int32[0])

    function add_kernel(a, scope)
        CUDA.atomic_add!(pointer(a), Int32(1), scope)
        return
    end
    @cuda threads=1024 add_kernel(a, Val(:block))
    @test Array(a)[1] == 1024

    function cas_kernel(a, scope)
        CUDA.atomic_cas!(pointer(a), Int32(1024), Int32(1), scope)
        return
    end
    @cuda threads=1024 cas_kernel(a, Val(:block))
    @test Array(a)[1] == 1

    function incdec_kernel(a, scope)
        CUDA.atomic_inc!(pointer(a), Int32(2047), scope)
        CUDA.atomic_dec!(pointer(a, 2), Int32(2047), scope)
        return
    end
    a = CuArray(Int32[0, 0])
    @cuda threads=1024 incdec_kernel(a, Val(:block))
    @test Array(a) == [1024, 2048 - 1024]
end

# system-scope atomics require sm_60, and are not available on Pascal under Windows, nor on
# Tegra before sm_72
if system_scope_supported
@testset "system scope" begin
    function add_kernel(a, scope)
        CUDA.atomic_add!(pointer(a), Int32(1), scope)
        return
    end
    function cas_kernel(a, scope)
        CUDA.atomic_cas!(pointer(a), Int32(1024), Int32(1), scope)
        return
    end
    function incdec_kernel(a, scope)
        CUDA.atomic_inc!(pointer(a), Int32(2047), scope)
        CUDA.atomic_dec!(pointer(a, 2), Int32(2047), scope)
        return
    end

    a = CuArray(Int32[0])
    @cuda threads=1024 add_kernel(a, Val(:system))
    @test Array(a)[1] == 1024
    @cuda threads=1024 cas_kernel(a, Val(:system))
    @test Array(a)[1] == 1

    a = CuArray(Int32[0, 0])
    @cuda threads=1024 incdec_kernel(a, Val(:system))
    @test Array(a) == [1024, 2048 - 1024]

    # Smoke-test host-pinned memory. Synchronization precedes the host read; this
    # does not test concurrent CPU/GPU atomicity. System-scope atomics on pinned
    # memory are only atomic at system scope when the host supports native atomics
    # (e.g., NVLink C2C); compute-sanitizer flags them as invalid otherwise.
    if attribute(device(), CUDA.DEVICE_ATTRIBUTE_HOST_NATIVE_ATOMIC_SUPPORTED) == 1
        counter = Int32[0]
        a = unsafe_wrap(CuArray{Int32,1,CUDA.HostMemory}, counter)
        @cuda threads=1024 add_kernel(a, Val(:system))
        synchronize()
        @test counter[1] == 1024
    end
end
end

@testset "floating-point scopes" begin
    types = [Float32, Float64]
    dev_cap >= v"7.0" && push!(types, Float16)
    for scope in (Val(:block), Val(:device), Val(:system))
        if scope === Val(:system) && !system_scope_supported
            continue
        end
        for T in types
            a = CuArray(T[0])
            function kernel(a, scope)
                CUDA.atomic_add!(pointer(a), one(eltype(a)), scope)
                return
            end
            @cuda threads=128 kernel(a, scope)
            @test Array(a) == T[128]
        end
    end
end

@testset "inc/dec return values and unsigned limits" begin
    scopes = (Val(:device), Val(:block), Val(:system))
    for scope in scopes
        if scope === Val(:system) && !system_scope_supported
            continue
        end
        for op in (CUDA.atomic_inc!, CUDA.atomic_dec!),
            initial in Int32[0, 1, 7, 8, -1, typemin(Int32)],
            limit in Int32[0, 7, -1, typemin(Int32)]
            a = CuArray(Int32[initial])
            result = similar(a)
            function kernel(a, result, op, limit, scope)
                @inbounds result[1] = op(pointer(a), limit, scope)
                return
            end
            @cuda kernel(a, result, op, limit, scope)
            old, bound = reinterpret(UInt32, initial), reinterpret(UInt32, limit)
            expected = if op === CUDA.atomic_inc!
                old >= bound ? UInt32(0) : old + UInt32(1)
            else
                old == 0 || old > bound ? bound : old - UInt32(1)
            end
            @test Array(result) == [initial]
            @test Array(a) == [reinterpret(Int32, expected)]
        end
    end
end

@testset "validation" begin
    # compile up to PTX, where validation runs, without invoking ptxas: the targets
    # tested here need not match the test GPU, but the toolkit's PTX ISA has to support them.
    function validate_kernel(f, tt; arch, kwargs...)
        # libNVVM doesn't support the targets before Turing
        codegen = CUDACore.base_version(arch) < v"7.5" ? :nvptx : CUDACore.default_codegen
        source = CUDACore.methodinstance(typeof(f), tt)
        config = CUDACore.compiler_config(device(); arch, codegen, kwargs...)
        job = CUDACore.CompilerJob(source, config)
        CUDACore.GPUCompiler.JuliaContext() do ctx
            CUDACore.GPUCompiler.compile(:asm, job)
        end
        return
    end

    function system_kernel(a)
        CUDA.atomic_cas!(pointer(a), Int32(0), Int32(1), Val(:system))
        return
    end
    function device_kernel(a)
        CUDA.atomic_cas!(pointer(a), Int32(0), Int32(1))
        return
    end
    function shared_kernel(a)
        b = CuStaticSharedArray(Int32, 1)
        CUDA.atomic_add!(pointer(b), Int32(1), Val(:system))
        a[] = b[]
        return
    end
    T = Tuple{CuDeviceVector{Int32,1}}

    # system scope requires sm_60; LLVM would silently emit device scope on sm_5x
    err = try
        validate_kernel(system_kernel, T; arch=sm"50")
        nothing
    catch err
        err
    end
    @test err isa CUDA.InvalidIRError
    @test occursin("system-scope atomic operation (requires compute capability 6.0",
                   sprint(showerror, err))
    @test any(frame -> frame.func == :system_kernel,
              Iterators.flatten(e[2] for e in err.errors))

    # all atomic functions are checked, as are atomics used without them, e.g. through
    # UnsafeAtomics (or Atomix, which uses it)
    function rmw_kernel(a)
        CUDA.atomic_add!(pointer(a), Int32(1), Val(:system))
        return
    end
    function cas16_kernel(a)
        CUDA.atomic_cas!(pointer(a), Int16(0), Int16(1), Val(:system))
        return
    end
    function inc_kernel(a)
        CUDA.atomic_inc!(pointer(a), Int32(7), Val(:system))
        return
    end
    function dec_kernel(a)
        CUDA.atomic_dec!(pointer(a), Int32(7), Val(:system))
        return
    end
    function modify_kernel(a)
        CUDACore.atomic_modify!(pointer(a), *, Int32(2), Val(:system))
        return
    end
    function unsafe_atomics_kernel(a)
        CUDACore.UnsafeAtomics.add!(pointer(a), Int32(1))
        return
    end
    for (f, tt) in ((rmw_kernel, T), (cas16_kernel, Tuple{CuDeviceVector{Int16,1}}),
                    (inc_kernel, T), (dec_kernel, T), (modify_kernel, T),
                    (unsafe_atomics_kernel, T))
        @test_throws "system-scope atomic operation" validate_kernel(f, tt; arch=sm"50")
        validate_kernel(f, tt; arch=sm"75")
    end

    # the default scope, and shared memory, are fine everywhere
    validate_kernel(device_kernel, T; arch=sm"50")
    validate_kernel(shared_kernel, T; arch=sm"50")

    # Windows rejects Pascal modules containing system-scope atomics (#3187), and Tegra
    # GPUs only support them from sm_72
    if Sys.iswindows() || CUDA.is_tegra()
        @test_throws "system-scope atomic operation (not supported on this platform" validate_kernel(system_kernel, T; arch=sm"61")
    else
        validate_kernel(system_kernel, T; arch=sm"61")
    end
    validate_kernel(system_kernel, T; arch=sm"75")

    # 128-bit values, like ComplexF64, require 128-bit compare-and-swap
    function complex_kernel(a)
        @atomic a[1] += 1
        return
    end
    TC = Tuple{CuDeviceVector{ComplexF64,1}}
    @test_throws "128-bit atomic operation (requires compute capability 9.0" validate_kernel(complex_kernel, TC; arch=sm"75")
    # (targeting sm_90 needs PTX ISA 7.8, from CUDA 11.8)
    CUDA.compiler_version() >= v"11.8" && validate_kernel(complex_kernel, TC; arch=sm"90")

    # there are no atomics on values of other sizes
    add(x, y) = (x[1] + y[1], x[2] + y[2], x[3] + y[3])
    function tuple_kernel(a)
        @atomic a[1] = add(a[1], (1f0, 2f0, 3f0))
        return
    end
    @test_throws "atomic operations require values of 1, 2, 4, 8 or 16 bytes" validate_kernel(tuple_kernel, Tuple{CuDeviceVector{NTuple{3,Float32},1}}; arch=sm"75")
end

end

@testset "sub-word atomics on the last element" begin
    # LLVM implements 8- and 16-bit atomics on the containing 32-bit word, which has to be
    # part of the allocation for compute-sanitizer not to flag an out-of-bounds access.
    function global_kernel(a)
        UnsafeAtomics.modify!(pointer(a, length(a)), +, one(eltype(a)), UnsafeAtomics.monotonic,
                              UnsafeAtomics.device)
        return
    end
    @testset for T in (Int8, Int16), len in (1, 3)
        a = CUDA.zeros(T, len)
        @cuda threads=4 global_kernel(a)
        @test Array(a)[end] == 4
    end

    function shared_kernel(out, ::Val{len}, dynamic) where {len}
        T = eltype(out)
        shared = dynamic ? CuDynamicSharedArray(T, len) : CuStaticSharedArray(T, len)
        threadIdx().x == 1 && (shared[len] = zero(T))
        sync_threads()
        UnsafeAtomics.modify!(pointer(shared, len), +, one(T), UnsafeAtomics.monotonic)
        sync_threads()
        threadIdx().x == 1 && (out[] = shared[len])
        return
    end
    @testset for T in (Int8, Int16), len in (1, 3), dynamic in (false, true)
        out = CuArray{T}(undef)
        @cuda threads=4 shmem=(dynamic ? len*sizeof(T) : 0) shared_kernel(out, Val(len), dynamic)
        @test Array(out)[] == 4
    end
end
