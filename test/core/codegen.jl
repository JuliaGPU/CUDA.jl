@testset "LLVM IR" begin

@testset "JuliaLang/julia#21121" begin
    @test @filecheck CUDA.code_llvm(Tuple{}) do
        @check_not "inttoptr"
        weight_matrix = CuStaticSharedArray(Float32, (16, 16))
        sync_threads()
        weight_matrix[1, 16] *= 2
        sync_threads()
    end
end

@testset "CUDA.jl#553" begin
    @test @filecheck CUDA.code_llvm(Tuple{Ptr{Float32}}) do ptr
        @check_not "@__nv_fmaf"
        unsafe_store!(ptr, CUDA.fma(unsafe_load(ptr), unsafe_load(ptr,2), unsafe_load(ptr,3)))
        return
    end
end

@testset "fma uses LLVM intrinsic" begin
    for (T, suffix) in ((Float32, "f32"), (Float64, "f64"), (Float16, "f16"))
        @test @filecheck CUDA.code_llvm(Tuple{Ptr{T}}) do ptr
            @check "llvm.fma.$suffix"
            @check_not "__nv_fma"
            unsafe_store!(ptr, fma(unsafe_load(ptr), unsafe_load(ptr,2), unsafe_load(ptr,3)))
            return
        end
    end
end

@testset "muladd uses LLVM intrinsic" begin
    # `Base.muladd` emits `fmul contract + fadd contract` upstream, which the
    # backend usually fuses to `fma.rn`. On GPU the fusion is unreliable under
    # vectorization (JuliaGPU/CUDA.jl#3149), so the override routes through
    # `llvm.fmuladd.fXX` directly.
    for (T, suffix) in ((Float32, "f32"), (Float64, "f64"), (Float16, "f16"))
        @test @filecheck CUDA.code_llvm(Tuple{Ptr{T}}) do ptr
            @check "llvm.fmuladd.$suffix"
            unsafe_store!(ptr, muladd(unsafe_load(ptr), unsafe_load(ptr,2), unsafe_load(ptr,3)))
            return
        end
    end
end

@testset "Float16 fma/muladd on aligned shared memory" begin
    # rooted `ccall` arguments led to a 16-bit load next to an overlapping 32-bit one
    for f in (fma, muladd)
        @test @filecheck CUDA.code_ptx(Tuple{CuDeviceVector{ComplexF16,1}}) do x
            @check_not "ld.shared.b16"
            s = CuStaticSharedArray(ComplexF16, 256)
            i = threadIdx().x
            @inbounds s[i] = x[i]
            sync_threads()
            acc = zero(ComplexF16)
            for k in 1:64
                a = unsafe_load(pointer(s), (i + k) % 256 + 1, Val(4))
                b = unsafe_load(pointer(s), (2i + k) % 256 + 1, Val(4))
                acc = Complex(f(a.re, b.re, -f(a.im, b.im, -acc.re)),
                              f(a.re, b.im, f(a.im, b.re, acc.im)))
            end
            @inbounds x[i] = acc
            return
        end
    end
end

# Julia 1.10 lacks `@consistent_overlay`, so code reaching any overlay is never folded
VERSION >= v"1.11" && @testset "concrete evaluation" begin
    # code reachable from the throw overlays must not form an inference cycle with them,
    # which taints Base conversions like `Int32(::UInt64)` and keeps foldable code using
    # them from being evaluated at compile time (JuliaGPU/Metal.jl#567)
    Base.@assume_effects :foldable function foldable_sum(n::UInt64)
        s = Int32(0)
        i = UInt64(1)
        while i <= n
            s += Int32(i)
            i += UInt64(1)
        end
        return s
    end
    ci, rt = only(CUDA.code_typed(() -> foldable_sum(UInt64(100)), Tuple{}; kernel=false))
    @test ci.code[end] == Core.ReturnNode(Int32(5050))
end

@testset "assume" begin
    @test @filecheck CUDA.code_llvm(Tuple{Int}) do i
        @check "gpu_exception_site"
        cld(42, i)
    end

    @test @filecheck CUDA.code_llvm(Tuple{Int}) do i
        @check_not "gpu_exception_site"
        CUDA.assume(i > 0)
        cld(42, i)
    end
end

@testset "stripping invariant.load" begin
    function kernel(ptr, x)
        i = CUDACore.threadIdx_x()
        @inbounds ptr[] = x[i]
        return
    end

    arr = CuArray(zeros(Float64))

    @cuda kernel(arr, (1., 2., ))
    @test Array(arr)[] == 1.
end

@testset "stripping const TBAA" begin
    # this one is particularly nasty because it occurs in a nested function

    _a = rand(Int, 2, 1)
    b = ((1,9999),(1,9999))

    out = CuArray(zeros(Int, 2,1))
    a = Tuple(_a)

    function kernel(out, a, b)
        i = threadIdx().x
        blockIdx().x
        @inbounds out[i,1] = a[i] + b[i][1]
        return
    end

    @cuda threads=2 kernel(out, a, b)
    @test Array(out) == (_a .+ 1)
end

@testset "ptxas-compatible control flow" begin
    @noinline function throw_some()
        throw(42)
        return
    end

    @inbounds function kernel(input, output, n)
        i = threadIdx().x

        temp = CuStaticSharedArray(Int, 1)
        if i == 1
            1 <= n || throw_some()
            temp[1] = input
        end
        sync_threads()

        1 <= n || throw_some()
        unsafe_store!(output, temp[1], i)

        return
    end

    function gpu(input)
        output = CuArray(zeros(eltype(input), 2))
        ptr = pointer(output)
        ptr = reinterpret(Ptr{eltype(input)}, ptr)

        @cuda threads=2 kernel(input, ptr, 99)

        return Array(output)
    end

    function cpu(input)
        output = zeros(eltype(input), 2)

        for j in 1:2
            @inbounds output[j] = input
        end

        return output
    end

    input = rand(1:100)
    @test cpu(input) == gpu(input)
end

end

############################################################################################

@testset "PTX" begin

@testset "always_inline" begin
    # without `always_inline`, the helper survives as a separate `.func`;
    # with it set, the helper is inlined and no `.func julia_f_expensive`
    # declaration remains. The closure-form lambdas below recreate the
    # `f_expensive` helper at each test site, so each parent has its own
    # call edge to verify the kwarg sticks.
    f_expensive(x) = (Base.Cartesian.@nexprs 30 i -> x = sin(x)+i; x)
    for always_inline in (false, true)
        @test @filecheck CUDA.code_ptx(Tuple{Float64}; always_inline) do x
            @check     cond=!always_inline "{{\\.func .*julia_f_expensive}}"
            @check_not cond=always_inline  "{{\\.func .*julia_f_expensive}}"
            f_expensive(x)
            return
        end
    end
end

@testset "debug_level" begin
    # only debug level 2 marks the module as debuggable, which makes ptxas compile it as
    # with `--device-debug`. `raw` keeps the debug info that reflection otherwise strips.
    for debug_level in 0:2
        asm = sprint(io -> CUDA.code_ptx(io, (a, i) -> (a[i] = 0; nothing),
                                         Tuple{CuDeviceArray{Int,1,AS.Global},Int};
                                         debug_level, raw=true))
        @test occursin(r"\.target .+, debug", asm) == (debug_level >= 2)
        # ptxas generates line tables from `.loc` directives alone
        @test occursin(r"\.loc\s", asm) == (debug_level >= 1)
        @test occursin(".debug_info", asm) == (debug_level >= 2)
    end
end

@testset "local memory stores due to byval" begin
    # JuliaGPU/GPUCompiler.jl#92
    @test @filecheck CUDA.code_ptx(NTuple{2,CuDeviceArray{Float32,1,AS.Global}};
                                   kernel=true) do y1, y2
        @check_not ".local"
        y = threadIdx().x == 1 ? y1 : y2
        @inbounds y[] = 0
        return
    end

    # dynamically-indexed aggregate arguments should load directly from parameter space
    # instead of being copied to local memory first
    @test @filecheck CUDA.code_ptx(Tuple{CuDeviceArray{Float32,1,AS.Global},
                                         NTuple{32,Float32}, Int}; kernel=true) do out, t, i
        @check_not ".local"
        @inbounds out[1] = t[i]
        return
    end

    # neither should arguments that are swapped in a loop
    @test @filecheck CUDA.code_ptx(Tuple{CuDeviceArray{Float32,1,AS.Global},
                                         CuDeviceArray{Float32,1,AS.Global}, Int};
                                   kernel=true) do a, b, n
        @check_not ".local"
        i = threadIdx().x
        src, dst = a, b
        for _ in 1:n
            @inbounds dst[i] = src[i] * 2f0
            src, dst = dst, src
        end
        return
    end
end

@testset "local memory for a struct carried through a loop" begin
    # the struct is copied in and out of a dynamically indexed `Ref` on every iteration.
    # only the `Ref` needs local memory, the loop-carried copy belongs in registers
    # (JuliaGPU/GPUCompiler.jl#1184)
    mod = @eval module $(gensym())
        using CUDA
        struct State
            values::NTuple{63,Float32}
            steps::Int32
        end
        @inline function advance(state::State, i)
            updated = Ref(state)
            GC.@preserve updated begin
                ptr = Ptr{Float32}(Base.unsafe_convert(Ptr{State}, updated))
                unsafe_store!(ptr, unsafe_load(ptr, mod1(5i, 63)) + 1f0, mod1(i, 63))
            end
            next = updated[]
            return State(next.values, next.steps + Int32(1))
        end
        function kernel(out, start, rounds)
            state = State(start.values, Int32(threadIdx().x))
            for i in 1:rounds
                state = advance(state, i + Int(state.steps))
            end
            @inbounds out[threadIdx().x] = state.values[1] + state.steps
            return
        end
    end
    @test @filecheck begin
        @check "__local_depot{{[0-9]+}}[$(sizeof(mod.State))]"
        CUDA.code_ptx(mod.kernel, Tuple{CuDeviceArray{Float32,1,AS.Global},mod.State,Int};
                      kernel=true)
    end
end

@testset "non-ASCII debug strings" begin
    # JuliaGPU/CUDA.jl#3274: LLVM 23 echoes `.debug_str` entries, like the names of
    # inlined functions, into PTX comments, which ptxas before CUDA 13.1 rejects when
    # they contain non-ASCII characters.
    @inline Δx(i) = 2i
    function kernel(a)
        i = threadIdx().x
        @inbounds a[i] = Δx(i)
        return
    end

    ptx = sprint(io->CUDA.code_ptx(io, kernel, Tuple{CuDeviceVector{Int,1}}; raw=true))
    @test isascii(ptx)

    a = CuArray(zeros(Int, 8))
    @cuda threads=8 kernel(a)
    @test Array(a) == 2:2:16
end

@testset "header rewrite (.target/.version bump)" begin
    # When the LLVM back-end can't reach the device cap (e.g., a device newer
    # than what NVPTX_LLVM_Backend_jll supports), `_compiler_config` produces a
    # split config and `mcgen` rewrites `.target`/`.version` in the emitted asm.
    # `.attribute(.unified)` is target-gated on sm_90+ across CUDA 12.0+ —
    # picked here as a stable cross-toolkit feature gate that exercises the
    # rewrite without requiring such hardware in CI.
    asm_pre = """
    .version 8.0
    .target sm_75
    .address_size 64

    .global .attribute(.unified(19, 95)) .f32 f;
    """

    function run_ptxas(src::String, gpu::String)
        ptx = tempname() * ".ptx"; write(ptx, src)
        out = tempname() * ".cubin"
        opts = ["--compile-only", "--gpu-name", gpu, "--output-file", out, ptx]
        proc = run(pipeline(ignorestatus(`$(CUDACore.CUDA_Compiler.ptxas()) $opts`);
                            stdout=devnull, stderr=devnull); wait=true)
        rm(ptx; force=true); rm(out; force=true)
        proc
    end

    @test !success(run_ptxas(asm_pre, "sm_75"))

    asm_post = CUDACore.rewrite_ptx_header(asm_pre, v"8.0", sm"90")
    @test occursin(".target sm_90", asm_post)

    # Assembling the rewritten headers requires support for both the requested
    # PTX ISA and target (CUDA 12+ for PTX 8.0, CUDA 12.9+ for `f` variants).
    ptxas_support = CUDACore.ptxas_compat()
    if v"8.0" in ptxas_support.ptx && v"9.0" in ptxas_support.cap
        @test success(run_ptxas(asm_post, "sm_90"))
    end

    # Architecture-specific feature set appends an `a` suffix to the .target directive (and the same
    # string is what `compile()` passes to --gpu-name, since ptxas requires exact match for `a`-mode).
    asm_arch = CUDACore.rewrite_ptx_header(asm_pre, v"8.0", sm"90a")
    @test occursin(".target sm_90a", asm_arch)
    if v"8.0" in ptxas_support.ptx && v"9.0" in ptxas_support.cap
        @test success(run_ptxas(asm_arch, "sm_90a"))
    end

    # Family-specific appends `f`. Requires PTX 8.8+ at the `.target` line.
    asm_family = CUDACore.rewrite_ptx_header(asm_pre, v"8.8", sm"100f")
    @test occursin(".target sm_100f", asm_family)
    if v"8.8" in ptxas_support.ptx
        @test success(run_ptxas(asm_family, "sm_100f"))
    end
end

@testset "SMVersion and sm\"...\" macro" begin
    @test sm"90"   == SMVersion(9, 0, :baseline)
    @test sm"90a"  == SMVersion(9, 0, :arch)
    @test sm"100f" == SMVersion(10, 0, :family)
    # printing roundtrips via the macro form
    @test sprint(show, sm"103a") == "sm\"103a\""
    @test sprint(show, sm"100")  == "sm\"100\""
    # cpu_name reflects feature_set
    @test CUDACore.cpu_name(sm"90")   == "sm_90"
    @test CUDACore.cpu_name(sm"90a")  == "sm_90a"
    @test CUDACore.cpu_name(sm"100f") == "sm_100f"
    # base_version drops the suffix back to a comparable VersionNumber
    @test CUDACore.base_version(sm"103a") == v"10.3"
    # constructor rejects bogus feature_set
    @test_throws ErrorException SMVersion(9, 0, :bogus)
    # macro rejects malformed strings
    @test_throws ErrorException parse(SMVersion, "10.3a")    # dotted form (NVIDIA uses dotless)
    @test_throws ErrorException parse(SMVersion, "100x")     # unknown suffix
    @test_throws ErrorException parse(SMVersion, "1")        # only one digit (need at least major + minor)
    @test_throws ErrorException parse(SMVersion, "")         # empty

    # `SMVersion(x)` as the universal normalizer:
    @test SMVersion(sm"103a")          === sm"103a"                        # identity
    @test SMVersion(v"10.3")           == SMVersion(10, 3, :baseline)      # VersionNumber → baseline
    @test SMVersion("103a")            == sm"103a"                         # bare string
    @test SMVersion("sm_103a")         == sm"103a"                         # accepts NVIDIA prefix
    # the macro is just a parse-time call to the constructor
    @test sm"103a"                     == SMVersion("103a")
end

@testset "target compatibility" begin
    ptx_compatible = CUDACore.ptx_compatible
    cubin_compatible = CUDACore.cubin_compatible

    # Baseline cubins are forward-compatible only within a major version.
    @test cubin_compatible(sm"80", v"8.0")
    @test cubin_compatible(sm"80", v"8.6")
    @test !cubin_compatible(sm"86", v"8.0")
    @test !cubin_compatible(sm"90", v"12.0")
    @test !cubin_compatible(sm"75", v"8.0")
    @test cubin_compatible(sm"100", v"10.1")
    @test !cubin_compatible(sm"103", v"10.1")
    @test cubin_compatible(sm"101", v"11.0")

    # Family compatibility follows NVIDIA's architecture families. sm_101f is the
    # pre-CUDA-13 spelling of sm_110f.
    @test cubin_compatible(sm"100f", v"10.0")
    @test cubin_compatible(sm"100f", v"10.3")
    @test cubin_compatible(sm"103f", v"10.7")
    @test !cubin_compatible(sm"100f", v"10.1")
    @test !cubin_compatible(sm"101f", v"10.3")
    @test cubin_compatible(sm"101f", v"10.1")
    @test cubin_compatible(sm"101f", v"11.0")
    @test cubin_compatible(sm"120f", v"12.1")
    @test !cubin_compatible(sm"121f", v"12.0")
    @test !cubin_compatible(sm"100f", v"12.0")

    # Architecture-specific code requires an exact capability.
    @test cubin_compatible(sm"90a", v"9.0")
    @test !cubin_compatible(sm"90a", v"9.1")
    @test !cubin_compatible(sm"90a", v"12.0")
    @test cubin_compatible(sm"101a", v"11.0")

    # Baseline PTX follows the onion model across major versions.
    @test ptx_compatible(sm"90", v"12.0")
    @test !ptx_compatible(sm"120", v"9.0")
end

@testset "target selection" begin
    select_ptxas_sm = CUDACore.select_ptxas_sm

    # Prefer the most capable target whose cubin can load.
    @test select_ptxas_sm([sm"90", sm"120", sm"120f", sm"120a"],
                          v"12.0") == sm"120a"
    @test select_ptxas_sm([sm"100", sm"100f", sm"103", sm"103f"],
                          v"10.3") == sm"103f"
    @test select_ptxas_sm(CUDACore.ptx_sm_support(v"8.0"), v"9.0") == sm"90a"

    # If no cubin can load, retain only a PTX-compatible target for reflection.
    @test select_ptxas_sm([sm"80", sm"80a", sm"90", sm"90a"], v"12.0") == sm"90"
    @test select_ptxas_sm([sm"120"], v"9.0") === nothing
end

@testset "LLVM target selection" begin
    select_llvm_sm = CUDACore.select_llvm_sm

    @test select_llvm_sm([sm"90", sm"90a"], sm"90a") == sm"90a"
    @test select_llvm_sm([sm"90", sm"100", sm"100f"], sm"100f") == sm"100f"
    @test select_llvm_sm([sm"80", sm"90"], sm"90a") == sm"90"
    @test select_llvm_sm([sm"80", sm"90", sm"90a"], sm"120a") == sm"90"
    @test select_llvm_sm([sm"90a", sm"100"], sm"90") === nothing
end

end

############################################################################################

@testset "relocation patching" begin
    # a load from a libjulia global, which has to be patched with its address at load time
    runtime_relocs = @eval module $(gensym())
        relocation_kernel(out) = (out[1] = Base.llvmcall(("""
            @jl_float32_type = external global i64
            define i64 @entry() #0 {
                %tag = load i64, i64* @jl_float32_type
                ret i64 %tag
            }
            attributes #0 = { alwaysinline }""", "entry"), UInt, Tuple{}); return)
    end

    out = CUDA.zeros(UInt, 1)
    @cuda threads=1 runtime_relocs.relocation_kernel(out)
    expected = UInt(unsafe_load(cglobal(:jl_float32_type, Ptr{UInt})))
    @test Array(out)[] == expected

    value_relocs = @eval module $(gensym())
        const relocated_symbol = Symbol("value#global")
        relocated_symbol_kernel(out, name) =
            (out[1] = UInt(name === relocated_symbol); return)
    end

    out = CUDA.zeros(UInt, 1)
    @cuda threads=1 value_relocs.relocated_symbol_kernel(out, Symbol("value#global"))
    @test Array(out)[] == 1

    interior_relocs = @eval module $(gensym())
        @noinline produce(cond::Bool, value::Int32) = cond ? value : 1.5
        function interior_relocation_kernel(out, cond::Bool, value::Int32)
            x = produce(cond, value)
            out[1] = UInt(x isa Float64)
            return
        end
    end

    out = CUDA.zeros(UInt, 1)
    kernel = @cuda launch=false interior_relocs.interior_relocation_kernel(out, false, Int32(1))
    kernel(out, false, Int32(1); threads=1)
    @test Array(out)[] == 1
    # no per-kernel root bookkeeping: resolving the manifest permanently rooted `Float64`
    # in the process (`jl_as_global_root`), so there is nothing kernel-local to assert
end

@testset "non-isbits constants" begin
    # only isbits constants are copied to the device; reading others would dereference a
    # host address, which only works where the GPU can access pageable host memory
    mod = @eval module $(gensym())
        using ..CUDACore
        const ref = Ref(42)
        const units = ((:hour, 3600), (:minute, 60), (:second, 1))
        const seconds = (3600, 60, 1)
        read_ref(a) = (a[1] = ref[]; return)
        read_units(a) = (i = threadIdx().x; a[i] = units[i][2]; return)
        read_seconds(a) = (i = threadIdx().x; a[i] = seconds[i]; return)
        narrow(a, b) = (i = threadIdx().x; a[i] = Int16(b[i]); return)
    end

    a = CUDA.zeros(Int, 3)
    # Julia 1.10 embeds the addresses of constants itself, so they cannot be checked
    if VERSION >= v"1.11"
        @test_throws CUDA.InvalidIRError @cuda launch=false mod.read_ref(a)
        @test_throws CUDA.InvalidIRError @cuda launch=false mod.read_units(a)
    end

    @cuda threads=3 mod.read_seconds(a)
    @test Array(a) == [3600, 60, 1]

    # the `InexactError` path references a Symbol
    b = CUDA.zeros(Int16, 3)
    @cuda threads=3 mod.narrow(b, a)
    @test Array(b) == [3600, 60, 1]
end

############################################################################################

@testset "SASS" begin

@testset "basic reflection" begin
    valid_kernel() = return
    invalid_kernel() = 1

    if can_use_cupti() && !(v"2024.2.0" <= CUPTI.library_version() < v"2025.1.0") # NVIDIA bug #4667039
        @test CUDA.code_sass(devnull, valid_kernel, Tuple{}) == nothing
        @test_throws CUDA.KernelError CUDA.code_sass(devnull, invalid_kernel, Tuple{})
    end
end

@testset "function name mangling" begin
    @eval @noinline $(Symbol("dummy_^"))(x) = x

    @eval kernel_341(ptr) = (@inbounds unsafe_store!(ptr, $(Symbol("dummy_^"))(unsafe_load(ptr))); nothing)

    if can_use_cupti() && !(v"2024.2.0" <= CUPTI.library_version() < v"2025.1.0") # NVIDIA bug #4667039
        CUDA.code_sass(devnull, kernel_341, Tuple{Ptr{Int}})
    end
end

@testset "device runtime" begin
    kernel() = (CUDACore.cudaGetLastError(); return)

    if can_use_cupti() && !(v"2024.2.0" <= CUPTI.library_version() < v"2025.1.0") # NVIDIA bug #4667039
        CUDA.code_sass(devnull, kernel, Tuple{})
    end
end

end
