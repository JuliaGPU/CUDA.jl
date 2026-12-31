## gpucompiler interface implementation

abstract type AbstractCUDACompilerParams <: AbstractCompilerParams end

# extra flags for `ptxas`, as a tuple: GPUCompiler compares parameters with `===`, and the
# kernel cache keeps the flags it was looked up with, which must not change afterwards
ptxas_flags_tuple(flags::Tuple{Vararg{String}}) = flags
ptxas_flags_tuple(flags::Cmd) = Tuple(flags.exec)::Tuple{Vararg{String}}
ptxas_flags_tuple(flags::AbstractVector{<:AbstractString}) =
    Tuple(String.(flags))::Tuple{Vararg{String}}
ptxas_flags_tuple(flags) =
    throw(ArgumentError("`ptxas_flags` must be a `Cmd` or a vector of strings; got $(repr(flags))"))

# the default, parsed like a shell command line (as Julia does with `JULIA_EDITOR`). read at
# load time, so that changing it also recompiles the kernels that package images hold.
const default_ptxas_flags = let str = Preferences.@load_preference("ptxas_flags", "")
    str isa String ||
        error("invalid ptxas_flags preference $(repr(str)): expected a string of flags")
    Tuple(Base.shell_split(str))::Tuple{Vararg{String}}
end

Base.@kwdef struct CUDACompilerParams <: AbstractCUDACompilerParams
    sm::SMVersion
    ptx::VersionNumber
    rdc::Bool = false
    ptxas_flags::Tuple{Vararg{String}} = default_ptxas_flags
end

function Base.hash(params::CUDACompilerParams, h::UInt)
    h = hash(params.sm, h)
    h = hash(params.ptx, h)
    h = hash(params.rdc, h)
    h = hash(params.ptxas_flags, h)

    return h
end

const CUDACompilerConfig = CompilerConfig{PTXCompilerTarget, CUDACompilerParams}
const AnyCUDAJob = CompilerJob{PTXCompilerTarget, <:AbstractCUDACompilerParams}

# run the compiler in the world at the end of `__init__`, where the code precompiled for it
# is still valid after packages loaded later invalidate methods it uses. only for our own
# parameters: other packages subtype `AbstractCUDACompilerParams` and add compiler methods
# for their parameters after we initialized (e.g. cuFFT's callbacks).
GPUCompiler.compiler_world(@nospecialize(job::CompilerJob{PTXCompilerTarget,CUDACompilerParams})) =
    initialization_world

# for `CUDA.return_type`, which is defined after the compiler world
device_return_type(@nospecialize(job::CompilerJob), @nospecialize(sig)) =
    Core.Compiler._return_type(GPUCompiler.get_interpreter(job), sig)

# CUDA 10.2 is the oldest supported toolkit, and Maxwell is the oldest supported GPU.
const minreq = (; ptx=v"6.5", sm=sm"50")

GPUCompiler.runtime_module(@nospecialize(job::AnyCUDAJob)) = CUDACore
# throws report the id of their site, which the host looks up (see `check_exceptions`)
GPUCompiler.uses_exception_sites(@nospecialize(job::AnyCUDAJob)) = true
# keep host references symbolic and emit them as patchable globals; `link_kernel`
# patches every site after loading the module
GPUCompiler.relocation_lowering(@nospecialize(job::AnyCUDAJob)) = :patch

# filter out functions from libdevice and cudadevrt
GPUCompiler.isintrinsic(@nospecialize(job::AnyCUDAJob), fn::String) =
    invoke(GPUCompiler.isintrinsic,
           Tuple{CompilerJob{PTXCompilerTarget}, typeof(fn)},
           job, fn) ||
    fn == "__nvvm_reflect" || startswith(fn, "cuda")

GPUCompiler.device_libraries(@nospecialize(job::AnyCUDAJob)) =
    (GPUCompiler.runtime_library(CUDACore),
     HalfMath.library(),
     GPUCompiler.BitcodeLibrary(:libdevice, CUDA_Compiler.libdevice))

include("math.jl")

GPUCompiler.method_table(@nospecialize(job::AnyCUDAJob)) = method_table

# GPUToolbox's overrides of Base methods that throw with messages built at run time, which
# report their exceptions through our `device_throw`, and of the `Rational` comparisons that
# compute with `Int128` (whose division NVPTX lacks, #2681)
GPUCompiler.method_tables(@nospecialize(job::AnyCUDAJob)) =
    (method_table, GPUToolbox.Overlays.throw_overrides, GPUToolbox.Overlays.int128_overrides)

GPUCompiler.kernel_state_type(job::AnyCUDAJob) = KernelState

# device code passes String constants along, for the host to print (see `HostString`)
GPUCompiler.is_opaque_constant(@nospecialize(job::AnyCUDAJob), @nospecialize(value)) =
    value isa String

function GPUCompiler.finish_module!(@nospecialize(job::AnyCUDAJob),
                                    mod::LLVM.Module, entry::LLVM.Function)
    entry = invoke(GPUCompiler.finish_module!,
                   Tuple{CompilerJob{PTXCompilerTarget}, LLVM.Module, LLVM.Function},
                   job, mod, entry)

    # Make the compilation target available to device code. GPUCompiler used to provide
    # these globals, but target-specific properties are owned by the back-end now.
    feature_set = job.config.target.feature_set === :arch    ? ArchFeatures :
                  job.config.target.feature_set === :family  ? FamilyFeatures :
                                                               BaselineFeatures
    for (name, value) in ["sm_major"    => job.config.target.cap.major,
                          "sm_minor"    => job.config.target.cap.minor,
                          "sm_features" => UInt32(feature_set),
                          "ptx_major"   => job.config.target.ptx.major,
                          "ptx_minor"   => job.config.target.ptx.minor]
        gv = get(mod.globals, name, nothing)
        if gv !== nothing
            gv.initializer = ConstantInt(LLVM.Int32Type(), value)
            gv.linkage = LLVM.Linkage.Private
        end
    end

    # if this kernel uses our RNG, we should prime the shared state.
    # XXX: these transformations should really happen at the Julia IR level...
    if haskey(mod.globals, "global_random_keys")
        f = initialize_rng_state
        ft = typeof(f)
        tt = Tuple{}

        # don't recurse into `initialize_rng_state()` itself
        if job.source.specTypes.parameters[1] == ft
            return entry
        end

        # create a deferred compilation job for `initialize_rng_state()`. it is an overlay,
        # so look it up in the job's method tables.
        src = GPUCompiler.generic_methodinstance(
            ft, tt, job.world; method_table_view=GPUCompiler.method_table_view(job))
        cfg = CompilerConfig(job.config; kernel=false, name=nothing)
        rng_job = CompilerJob(src, cfg, job.world)

        # call `initialize_rng_state()` in a new entry block. it returns nothing: inferring
        # its return type natively would leave host code for it in sysimages.
        top_bb = first(entry.blocks)
        bb = BasicBlock(LLVM.before(top_bb), "initialize_rng")
        @dispose builder=IRBuilder() begin
            position!(builder, LLVM.at_end(bb))
            # give the instructions we generate a line-zero location in the kernel
            subprogram = entry.subprogram
            if subprogram !== nothing
                builder.debug_location = DILocation(0, 0, subprogram)
            end

            llvm_ft = LLVM.FunctionType(LLVM.VoidType())
            fptr = GPUCompiler.deferred_codegen!(builder, rng_job)
            fptr = pointercast!(builder, fptr, LLVM.PointerType(llvm_ft))
            call!(builder, llvm_ft, fptr)
            br!(builder, top_bb)
        end
    end
    return entry
end

# stamp `.version` with the ISA we want `ptxas` to validate against
# and `.target` with the arch that `--gpu-name` will use
function rewrite_ptx_header(asm, ptx::VersionNumber, sm::SMVersion)
    return replace(asm,
        r"(\.version .+)"     => ".version $(ptx.major).$(ptx.minor)",
        r"\.target sm_\d+\w*" => ".target $(cpu_name(sm))")
end

function GPUCompiler.mcgen(@nospecialize(job::AnyCUDAJob), mod::LLVM.Module, format)
    asm = invoke(GPUCompiler.mcgen,
                 Tuple{CompilerJob{PTXCompilerTarget}, LLVM.Module, typeof(format)},
                 job, mod, format)
    # object code is LTO-IR from libNVVM, for linking with nvJitLink
    format == LLVM.CodeGenFileType.Object && return asm

    # remove extraneous debug info on lower debug levels
    if job.config.debug_level < 2
        # LLVM sets `.target debug` as soon as the debug emission kind isn't NoDebug. this
        # is unwanted, as the flag makes `ptxas` behave as if `--device-debug` were set.
        # ideally, we'd need something like LocTrackingOnly/EmitDebugInfo from D4234, but
        # that got removed in favor of NoDebug in D18808, seemingly breaking the use case of
        # only emitting `.loc` instructions...
        #
        # according to NVIDIA, "it is fine for PTX producers to produce debug info but not
        # set `.target debug` and if `--device-debug` isn't passed, ptxas will compile in
        # release mode".
        asm = replace(asm, r"(\.target .+), debug" => s"\1")
    end

    # The rewrite stamps `.target`/`.version` with the *requested* (cuda-side) values.
    # When the GPUCompiler-side target matches, LLVM already emits the right header
    # (including the `a`/`f` suffix, via the CPU name); we only rewrite when they differ,
    # e.g. when we had to clamp the target down for LLVM compatibility.
    sm_param = job.config.params.sm
    ptx_param = job.config.params.ptx
    needs_rewrite = job.config.target.ptx != ptx_param ||
                    job.config.target.cap != base_version(sm_param) ||
                    job.config.target.feature_set !== sm_param.feature_set
    if needs_rewrite
        asm = rewrite_ptx_header(asm, ptx_param, sm_param)
    end

    return asm
end


## compiler implementation (cache, configure, compile, and link)

# GPUCompiler 2.0 caching: back-ends attach a mutable results struct to each cached
# `CodeInstance` (on Julia 1.11+ this is Julia's integrated code cache, which also persists
# artifacts through package precompilation; on 1.10 it's a session-local store). Compilation
# artifacts are kept separate from `CuFunction` handles, which are context-specific and must
# not be serialized into a package image. GPUCompiler only persists the artifacts when the
# generated code is relocatable.
mutable struct CUDACompilerResults
    # compilation artifacts
    image::Union{Nothing,Vector{UInt8}}
    entry::Union{Nothing,String}
    relocations::GPUCompiler.Relocations
    exception_sites::Vector{GPUCompiler.ExceptionSite}
    # which arguments the kernel takes as a pointer to a copy in device memory
    param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan}
    # the host functions the kernel calls (as `hostcall` registry keys), or `nothing` if it
    # doesn't make hostcalls
    hostcall_targets::Union{Nothing,Vector{Type}}

    # session-local kernel handles and their state, linear-scanned by context; usually holds
    # a single entry
    kernels::Vector{Tuple{CuContext,CuFunction,KernelState}}

    CUDACompilerResults() = new(nothing, nothing, GPUCompiler.Relocations(),
                                GPUCompiler.ExceptionSite[], nothing, nothing,
                                Tuple{CuContext,CuFunction,KernelState}[])
end

# cache of compiler configurations, per device (but additionally configurable via kwargs)
const _compiler_configs = Dict{UInt, CUDACompilerConfig}()
const compiler_config_lock = ReentrantLock()
function compiler_config(dev; kwargs...)
    # (as a `NamedTuple`: hashing the `Pairs` boxes each value, on every launch)
    h = hash(dev, hash(values(kwargs)))
    Base.@lock compiler_config_lock begin
        get!(_compiler_configs, h) do
            # there is no device when compiling for an explicit `arch`, e.g., ahead of time
            dev === nothing || check_ptxas_support(dev)
            _compiler_config(dev; kwargs...)
        end
    end
end

# warn if ptxas can't target the device. this runs ptxas, so isn't part of creating a context,
# which has to work without a compiler. the `_id` matches that of the errors about old devices
# in `create_context`, so that those devices don't get this warning too.
function check_ptxas_support(dev::CuDevice)
    if !in(capability(dev), ptxas_compat().cap)
        @warn("""Your $(name(dev)) GPU (compute capability $(capability(dev).major).$(capability(dev).minor)) is not fully supported by CUDA $(compiler_version().major).$(compiler_version().minor).
                 Some functionality may be broken. Ensure you are using the latest version of CUDA.jl in combination with an up-to-date NVIDIA driver.
                 If that does not help, please file an issue to add support for the latest CUDA toolkit.""",
              maxlog=1, _id=deviceid(dev)+1)
    end
end

function default_ptx_versions(llvm_support, ptxas_support)
    requested_ptx = minreq.ptx
    llvm_ptxs = filter(>=(requested_ptx), llvm_support.ptx)
    ptxas_ptxs = filter(>=(requested_ptx), ptxas_support.ptx)
    isempty(llvm_ptxs) &&
        error("CUDA.jl requires PTX $requested_ptx, which is not supported by LLVM $(nvptx_llvm_version)")
    isempty(ptxas_ptxs) &&
        error("CUDA.jl requires PTX $requested_ptx, which is not supported by ptxas $(compiler_version())")

    # LLVM must emit an ISA both tools support. Keep ptxas's newest ISA separately for
    # CUDA-side target selection and PTX header rewriting.
    common_ptxs = intersect(llvm_ptxs, ptxas_ptxs)
    isempty(common_ptxs) &&
        error("CUDA.jl requires a PTX ISA supported by both LLVM $(nvptx_llvm_version) " *
              "and ptxas $(compiler_version())")

    return maximum(common_ptxs), maximum(ptxas_ptxs)
end

# Prefer a target whose cubin can execute on the device. If the toolchain cannot produce
# one, retain the best PTX-compatible target for PTX-level reflection; execution rejects it.
function select_ptxas_sm(ptx_sms, dev_cap)
    supported = filter(sm -> base_version(sm) >= base_version(minreq.sm), ptx_sms)
    candidates = filter(sm -> cubin_compatible(sm, dev_cap), supported)
    if isempty(candidates)
        candidates = filter(sm -> ptx_compatible(sm, dev_cap), supported)
    end
    isempty(candidates) && return nothing

    fs_rank(fs::Symbol) = fs === :arch ? 2 : fs === :family ? 1 : 0
    sm_key(sm::SMVersion) = (base_version(sm), fs_rank(sm.feature_set))
    return argmax(sm_key, candidates)
end

function select_llvm_sm(llvm_sms, ptxas_sm)
    ptxas_sm in llvm_sms && return ptxas_sm

    # Arch/family features do not carry across versions. Use the newest baseline
    # LLVM supports at or below the target that ptxas will assemble for.
    candidates = filter(llvm_sms) do sm
        sm.feature_set === :baseline &&
            base_version(minreq.sm) <= base_version(sm) <= base_version(ptxas_sm)
    end
    isempty(candidates) && return nothing
    return argmax(base_version, candidates)
end

# the code generator turning LLVM IR into PTX: LLVM's NVPTX back-end, or NVIDIA's libNVVM
const default_codegen = let str = Preferences.@load_preference("codegen", "nvptx")
    str in ("nvptx", "nvvm") || error("unknown codegen preference: $str")
    Symbol(str)
end

@noinline function _compiler_config(dev; kernel=true, name=nothing, always_inline=false,
                                         debug_level=Base.JLOptions().debug_level,
                                         arch=nothing, cap=nothing, ptx=nothing,
                                         codegen=default_codegen, rdc=false,
                                         ptxas_flags=default_ptxas_flags,
                                         kernel_param_budget=nothing, kwargs...)
    codegen in (:nvptx, :nvvm) ||
        throw(ArgumentError("`codegen` must be one of :nvptx, :nvvm; got $(repr(codegen))"))

    # `cap=` is the deprecated old name for `arch=` (matches nvcc/ptxas `-arch`).
    if cap !== nothing
        arch === nothing ||
            throw(ArgumentError("pass either `arch=` or the deprecated `cap=`, not both"))
        Base.depwarn("the `cap=` kwarg is deprecated; use `arch=` (matching nvcc/ptxas `-arch`) instead.",
                     :cufunction)
        arch = cap
    end
    # `SMVersion` is the universal normalizer: identity for an SMVersion, baseline-promotes
    # a VersionNumber, parses a string. Anything else falls out as a MethodError naturally.
    arch === nothing || (arch = SMVersion(arch))

    # inspect the toolchain. libNVVM comes from the same toolkit as ptxas, so supports the
    # same targets, and always emits the newest PTX ISA.
    ptxas_support = ptxas_compat()
    llvm_support = codegen === :nvvm ? nothing : llvm_compat()

    # determine the PTX ISA to use.
    if codegen === :nvvm
        ptx === nothing ||
            throw(ArgumentError("`ptx` cannot be combined with `codegen=:nvvm`, which always targets the newest PTX ISA"))
        llvm_ptx = ptxas_ptx = maximum(ptxas_support.ptx)
    elseif ptx !== nothing
        # explicit request: take it exactly, validating against the toolchain
        ptx >= minreq.ptx ||
            error("CUDA.jl requires PTX ISA $(minreq.ptx) or higher")
        ptx in llvm_support.ptx ||
            error("Requested PTX ISA $ptx is not supported by LLVM $(nvptx_llvm_version)")
        ptx in ptxas_support.ptx ||
            error("Requested PTX ISA $ptx is not supported by ptxas $(compiler_version())")
        llvm_ptx = ptxas_ptx = ptx
    else
        # default: pick the newest supported PTX ISA at or above our minimum
        llvm_ptx, ptxas_ptx = default_ptx_versions(llvm_support, ptxas_support)
    end

    # when selecting compute capabilities, we prefer the most recent one, as
    # well as prefer to use architecture-accelerated features when available.
    # determine the compute capability to use.
    ## ptxas
    ptx_sms = ptx_sm_support(ptxas_ptx)
    if arch !== nothing
        # explicit request: take it as-is, validating against the PTX ISA
        base_version(arch) >= base_version(minreq.sm) ||
            error("CUDA.jl requires compute capability $(cpu_name(minreq.sm)) or higher")
        arch in ptx_sms ||
            error("$(cpu_name(arch)) is not supported by PTX ISA $(ptxas_ptx)")
        ptxas_sm = arch
    else
        ptxas_sm = select_ptxas_sm(ptx_sms, capability(dev))
        ptxas_sm === nothing &&
            error("Compute capability $(capability(dev)) is not supported by ptxas " *
                  "$(compiler_version()) at PTX ISA $(ptxas_ptx)")
    end
    ## LLVM
    llvm_sm = codegen === :nvvm ? ptxas_sm : select_llvm_sm(llvm_support.sm, ptxas_sm)
    llvm_sm === nothing &&
        error("Compute capability $(cpu_name(ptxas_sm)) is not supported by LLVM $(nvptx_llvm_version)")

    # system-scope atomics are part of the ISA from sm_60 on (which GPUCompiler checks), but
    # Windows doesn't support them on Pascal GPUs (#3187), nor do Tegra GPUs before sm_72
    sm = base_version(ptxas_sm)
    system_atomics = !(Sys.iswindows() && sm < v"7.0") && !(is_tegra() && sm < v"7.2")

    # create GPUCompiler objects
    target = PTXCompilerTarget(; cap=base_version(llvm_sm), ptx=llvm_ptx,
                                 feature_set=llvm_sm.feature_set, backend=codegen,
                                 system_atomics, debuginfo=true, kwargs...)
    ptxas_flags = ptxas_flags_tuple(ptxas_flags)
    params = CUDACompilerParams(; sm=ptxas_sm, ptx=ptxas_ptx, rdc, ptxas_flags)

    # arguments that don't fit the parameter space are passed through device memory (which
    # keeps a launch with `dependent=true` from overlapping with the preceding kernel).
    # the `kernel_param_budget` keyword lowers the limit; it is internal, for testing.
    limit = param_limit(ptxas_sm, ptxas_ptx)
    if kernel_param_budget === nothing
        kernel_param_budget = kernel ? limit : nothing
    elseif !(kernel_param_budget isa Integer && 1 <= kernel_param_budget <= limit)
        throw(ArgumentError("`kernel_param_budget` must be an integer between 1 and $limit"))
    end
    CompilerConfig(target, params; kernel, name, always_inline, debug_level,
                   kernel_param_budget)
end

# the number of bytes the parameters of a kernel can take
param_limit(sm::SMVersion, ptx::VersionNumber) =
    base_version(sm) >= v"7.0" && ptx >= v"8.1" ? 32764 : 4096

# does the host-side layout of an argument type match the device-side one?
#
# the back-end unconditionally aligns 128-bit integers to 16 bytes, whereas Julia only
# started doing so in 1.12, so aggregates with (U)Int128 fields may lay out differently.
# returns the device-side (size, alignment) of `T`, `:opaque` for types whose layout is
# defined by Julia on both sides (e.g. unions, or non-isbits types passed by reference),
# or `:mismatch`.
function device_layout(@nospecialize(T))
    if T === Int128 || T === UInt128
        return (16, 16)
    elseif !(T isa DataType) || !isbitstype(T)
        return :opaque
    elseif fieldcount(T) == 0
        return (sizeof(T), Base.datatype_alignment(T))
    end
    offset = 0
    align = 1
    for i in 1:fieldcount(T)
        field = device_layout(fieldtype(T, i))
        field === :mismatch && return :mismatch
        if field === :opaque || offset < 0
            # we cannot track offsets anymore, but keep verifying nested layouts
            offset = -1
            continue
        end
        field_size, field_align = field
        offset = cld(offset, field_align) * field_align
        offset == fieldoffset(T, i) || return :mismatch
        offset += field_size
        align = max(align, field_align)
    end
    offset < 0 && return :opaque
    size = cld(offset, align) * align
    size == sizeof(T) || return :mismatch
    return (size, align)
end
# walk `T` and every type reachable from it through type parameters and fields, returning
# `true` as soon as `bad(S)` holds for some reached type `S`. we must look through type
# parameters, not just fields: an aggregate with a mismatching layout is typically reached
# through a pointer (e.g. the element type of a `CuDeviceArray`, carried as a type parameter
# and never as a field), so inspecting only the argument's own fields would miss it and the
# kernel would silently read or write garbage.
function layout_reaches(bad, @nospecialize(T), seen=Base.IdSet{Any}())
    (T isa Type && !(T in seen)) || return false
    push!(seen, T)
    bad(T) && return true
    T isa DataType || return false
    any(p -> layout_reaches(bad, p, seen), T.parameters) && return true
    isconcretetype(T) || return false
    any(i -> layout_reaches(bad, fieldtype(T, i), seen), 1:fieldcount(T))
end

device_compatible_layout(@nospecialize(T)) =
    # since Julia 1.12, host and device layouts are identical
    Base.datatype_alignment(Int128) == 16 ||
    !layout_reaches(S -> device_layout(S) === :mismatch, T)

# compile to executable machine code
function compile(@nospecialize(job::CompilerJob))
    ptx = emit_ptx(job)
    image = link(job, ptx)
    return (; image, ptx.entry, ptx.relocations, ptx.exception_sites, ptx.param_spill,
             ptx.hostcall_targets)
end

# `asm` is PTX code, or LTO-IR for kernels compiled with libNVVM that call functions from
# libraries of device code (see `@devicecall`), which are listed in `libraries`.
const PTXResult = @NamedTuple{asm::Union{String,Vector{UInt8}}, entry::String,
                              relocations::GPUCompiler.Relocations,
                              exception_sites::Vector{GPUCompiler.ExceptionSite},
                              param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan},
                              needs_cudadevrt::Bool,
                              hostcall_targets::Union{Nothing,Vector{Type}},
                              libraries::Vector{Any}}

# check that the kernel can be launched, and lower it to PTX
function emit_ptx(@nospecialize(job::CompilerJob))
    check_argument_layout(job)

    # generate the IR first, to decide on the format of the code by what it calls
    function emit(ir, meta)
        externals = GPUCompiler.external_libraries(ir, meta.compiled)
        # (libraries are identified by their instance, not by what they compare equal to)
        libraries = Any[]
        for lib in values(externals)
            any(other -> other === lib, libraries) || push!(libraries, lib)
        end

        # to link kernels with LTO-IR from libraries, libNVVM can emit them as LTO-IR too
        lto = !isempty(libraries) && job.config.target.backend === :nvvm
        format = lto ? LLVM.CodeGenFileType.Object : LLVM.CodeGenFileType.Assembly
        # (`compile` only reports failures to the `@device_code` hooks until it returns)
        asm, _ = GPUCompiler.report_failure(job) do
            GPUCompiler.emit_asm(job, ir, meta.relocations, format)
        end

        # check if we'll need the device runtime
        undefined_fs = filter(collect(ir.functions)) do f
            isdeclaration(f) && !LLVM.isintrinsic(f) &&
            # intrinsics unknown to the in-process LLVM are still lowered by the back-end
            !startswith(f.name, "llvm.") && !haskey(externals, f.name)
        end
        intrinsic_fns = ["vprintf", "malloc", "free", "__assertfail",
                         "__nvvm_reflect" #= TODO: should have been optimized away =#]
        needs_cudadevrt = !isempty(setdiff(map(f -> f.name, undefined_fs), intrinsic_fns))

        PTXResult((asm, meta.entry.name, meta.relocations, meta.exception_sites,
                   meta.param_spill, needs_cudadevrt,
                   find_hostcall_targets(meta.compiled), libraries))
    end
    try
        # (calls in another world aren't inferred)
        return GPUCompiler.invoke_compiler(job) do job
            GPUCompiler.compile(emit, :llvm, job)
        end::PTXResult
    catch err
        err isa GPUCompiler.ParamBudgetError || rethrow()
        throw_param_budget_error(job, err)
    end
end

# the host functions a kernel calls: `hostcall_impl` is specialized on the registry key of
# every call site, and `compiled` lists everything that was generated for the kernel,
# including the kernels it launches with dynamic parallelism
function find_hostcall_targets(compiled)
    targets = nothing
    for mi in keys(compiled)
        mi = mi::Core.MethodInstance
        mi.def isa Method && mi.def.module === CUDACore && mi.def.name === :hostcall_impl ||
            continue
        targets === nothing && (targets = Type[])
        # (on Julia 1.14, a type argument is `Core.TypeEgal{K} <: Type{K}`)
        T = mi.specTypes.parameters[2]
        Base.isType(T) || error("Unexpected hostcall specialization $(mi.specTypes)")
        K = @static isdefined(Base, :type_parameter) ? Base.type_parameter(T) :
                                                      T.parameters[1]
        # values are copied between host and device in their layout
        F, RT, AT = K.parameters
        if !device_compatible_layout(AT) || !device_compatible_layout(RT)
            error("Hostcall to $F with arguments of type $AT, returning $RT, involves 128-bit integers. This is only supported on Julia 1.12 or later.")
        end
        push!(targets, K)
    end
    return targets
end

function check_argument_layout(@nospecialize(job::CompilerJob))
    for dt in (KernelState, job.source.specTypes.parameters...)
        (isghosttype(dt) || Core.Compiler.isconstType(dt)) && continue
        if !device_compatible_layout(dt)
            error("Kernel argument of type $dt references 128-bit integer fields. This is only supported on Julia 1.12 or later.")
        end
    end
end

@noinline function throw_param_budget_error(@nospecialize(job::CompilerJob),
                                            err::GPUCompiler.ParamBudgetError)
    sm = job.config.params.sm
    ptx = job.config.params.ptx
    limit = param_limit(sm, ptx)
    source = err.budget == limit ? "$(cpu_name(sm)) / PTX v$(ptx.major).$(ptx.minor)" :
                                   "`kernel_param_budget`"
    msg = """Kernel invocation uses too much parameter memory.
             $(Base.format_bytes(err.plan.param_size)) exceeds the $(Base.format_bytes(err.budget)) limit imposed by $source"""
    msg *= isempty(err.plan.spilled) ? ".\n" :
           ", also when passing some arguments through device memory.\n"
    msg *= "\n" * err.details
    if err.budget == limit < param_limit(sm, v"8.1") &&
       err.plan.param_size <= param_limit(sm, v"8.1")
        msg *= "\nNote: use a newer CUDA to support more parameters on your device.\n"
    end
    error(msg)
end

# tell users (with `JULIA_DEBUG=CUDACore`) which arguments a kernel takes through device
# memory, as every launch of it then allocates and uploads a copy of them
@noinline function log_param_spill(@nospecialize(job::CompilerJob),
                                   plan::GPUCompiler.ParamSpillPlan)
    types = Base.unwrap_unionall(job.source.specTypes).parameters
    lines = map(plan.spilled) do param
        what = param.position == 1 ? "the function" : "argument $(param.position - 1)"
        how = param.copied ? ", which the kernel copies to the stack" : ""
        "  - $what ($(types[param.position])): $(Base.format_bytes(param.size))$how"
    end
    @debug """Kernel $(job.source) passes $(length(plan.spilled)) of its arguments through device memory, as they don't fit in $(Base.format_bytes(job.config.kernel_param_budget)) of parameters:
              $(join(lines, '\n'))""" _group=:CUDA
end

# turn the code of a kernel into a cubin. this only runs external tools on private temporary
# files, and the code of libraries of device code, so it does not need `cufunction_lock`.
link(@nospecialize(job::CompilerJob), ptx::PTXResult) =
    isempty(ptx.libraries) ? assemble(job, ptx.asm::String, ptx.needs_cudadevrt) :
                             link_libraries(job, ptx.asm, ptx.needs_cudadevrt, ptx.libraries)

# assemble PTX code into a cubin, linking the device runtime if needed
function assemble(@nospecialize(job::CompilerJob), asm::String, needs_cudadevrt::Bool)
    arch = cpu_name(job.config.params.sm)

    ptxas_opts = String[]
    nvlink_opts = String[]
    ## debug flags
    if job.config.debug_level == 1
        push!(ptxas_opts, "--generate-line-info")
    elseif job.config.debug_level >= 2
        push!(ptxas_opts, "--device-debug")
        push!(nvlink_opts, "--debug")
    end
    ## relocatable device code
    rdc = needs_cudadevrt || job.config.params.rdc
    if rdc
        push!(ptxas_opts, "--compile-only")
    end

    # NOTE: we use tempname since mktemp doesn't support suffixes, and mktempdir is slow
    ptx_input = tempname(cleanup=false) * ".ptx"
    ptxas_output = tempname(cleanup=false) * ".cubin"
    write(ptx_input, asm)

    # we could use the driver's embedded JIT compiler, but that has several disadvantages:
    # 1. fixes and improvements are slower to arrive, by using `ptxas` we only need to
    #    upgrade the toolkit to get a newer compiler;
    # 2. version checking is simpler, we otherwise need to use NVML to query the driver
    #    version, which is hard to correlate to PTX JIT improvements;
    # 3. if we want to be able to use newer (minor upgrades) of the CUDA toolkit on an
    #    older driver, we should use the newer compiler to ensure compatibility.
    append!(ptxas_opts, [
        "--verbose",
        "--gpu-name", arch,
        "--output-file", ptxas_output,
        job.config.params.ptxas_flags...,
        ptx_input
    ])
    proc, log = run_and_collect(`$(CUDA_Compiler.ptxas()::Cmd) $ptxas_opts`)
    if !success(proc)
        reason = proc.termsignal > 0 ? "ptxas received signal $(proc.termsignal)" :
                                       "ptxas exited with code $(proc.exitcode)"
        msg = "Failed to compile PTX code ($reason)"
        msg *= "\nInvocation arguments: $(join(ptxas_opts, ' '))"
        if !isempty(log)
            msg *= "\n" * log
        end
        msg *= "\nIf you think this is a bug, please file an issue and attach $(ptx_input)"
        if parse(Bool, get(ENV, "BUILDKITE", "false"))
            run(`buildkite-agent artifact upload $(ptx_input)`)
        end
        error(msg)
    elseif !isempty(log)
        @debug "PTX compiler log:\n" * log _group=:CUDA
    end
    rm(ptx_input)

    # link device libraries, if necessary
    #
    # this requires relocatable device code, which prevents certain optimizations and
    # usually hurts performance. as such, we only do so when absolutely necessary, or when
    # requested with `rdc=true`.
    # TODO: try LTO, `--link-time-opt --nvvmpath /opt/cuda/nvvm`.
    #       fails with `Ignoring -lto option because no LTO objects found`
    if !rdc
        image = read(ptxas_output)
        rm(ptxas_output)
        return image
    end
    nvlink_output = tempname(cleanup=false) * ".cubin"
    append!(nvlink_opts, [
        "--verbose", "--extra-warnings",
        "--arch", arch,
        "--library-path", dirname(CUDA_Compiler.libcudadevrt),
        "--library", "cudadevrt",
        "--output-file", nvlink_output,
        ptxas_output
    ])
    proc, log = run_and_collect(`$(CUDA_Compiler.nvlink()::Cmd) $nvlink_opts`)
    if !success(proc)
        reason = proc.termsignal > 0 ? "nvlink received signal $(proc.termsignal)" :
                                       "nvlink exited with code $(proc.exitcode)"
        msg = "Failed to link PTX code ($reason)"
        msg *= "\nInvocation arguments: $(join(nvlink_opts, ' '))"
        if !isempty(log)
            msg *= "\n" * log
        end
        msg *= "\nIf you think this is a bug, please file an issue and attach $(ptxas_output)"
        error(msg)
    elseif !isempty(log)
        @debug "PTX linker info log:\n" * log _group=:CUDA
    end
    rm(ptxas_output)

    image = read(nvlink_output)
    rm(nvlink_output)
    return image
end

# link a kernel with the code of the libraries of device code it calls into, using nvJitLink
function link_libraries(@nospecialize(job::CompilerJob), asm, needs_cudadevrt::Bool,
                        libraries::Vector{Any})
    isdefined(CUDA_Compiler, :libnvJitLink) ||
        error("Calling functions from libraries of device code requires nvJitLink, which the selected CUDA toolkit does not provide.")
    sm = job.config.params.sm
    codes = map(libraries) do lib
        code = device_code(lib, sm)
        code isa DeviceCode ||
            error("`device_code` for $lib returned a $(typeof(code)), not a `DeviceCode`")
        code => string(lib)
    end
    options = ["-arch=$(cpu_name(sm))"]
    # LTO-IR from libNVVM for architectures before Blackwell uses its latest reader (see
    # GPUCompiler's `nvvm_options`), which the linker has to be told about. it also reads
    # LTO-IR from NVRTC and nvcc that way. (only CUDA 13.5 knows the option, and libNVVM
    # is only used from that version on.)
    lto_options = ["-lto"]
    if base_version(sm) < v"10.0" && compiler_version() >= v"13.5"
        push!(lto_options, "-nvvm-latest")
    end

    # optimize LTO-IR from libNVVM together with the LTO-IR of libraries, and lower it to
    # PTX, leaving calls to the other libraries unresolved. we assemble that PTX like any
    # other, because nvJitLink compiles code with debug info as with `-G`.
    #
    # libraries can define a lot of data that the kernel doesn't use, e.g. megabytes of
    # template constants for MathDx, which is only removed on request.
    #
    # NOTE: functions and variables in the LTO-IR that only code from the other libraries
    #       uses are removed, so that the final link fails.
    if asm isa Vector{UInt8}
        lto_inputs = [DeviceCode(:ltoir, asm) => "kernel";
                      filter(code -> first(code).format === :ltoir, codes)]
        asm = String(nvjitlink([options; lto_options; "-optimize-unused-variables"; "-ptx"],
                               lto_inputs; output=:ptx))
        if job.config.debug_level < 2
            # (see `mcgen`)
            asm = replace(asm, r"(\.target .+), debug" => s"\1")
        end
        filter!(code -> first(code).format !== :ltoir, codes)
        # the LTO-IR of libraries may need the device runtime too
        needs_cudadevrt |= uses_cudadevrt(asm)
        isempty(codes) && return assemble(job, asm, needs_cudadevrt)
    end

    # link the PTX code of the kernel with the code of the libraries, as relocatable device
    # code
    any(code -> first(code).format === :ltoir, codes) && append!(options, lto_options)
    if job.config.debug_level == 1
        push!(options, "-lineinfo")
    elseif job.config.debug_level >= 2
        push!(options, "-g")
    end
    for flag in job.config.params.ptxas_flags
        push!(options, "-Xptxas=$flag")
    end
    inputs = [DeviceCode(:ptx, asm) => "kernel"; codes]
    # we can only tell when code in PTX needs the device runtime; `rdc=true` links it too,
    # as when assembling relocatable device code
    needs_cudadevrt |= job.config.params.rdc || any(codes) do (code, _)
        code.format === :ptx && uses_cudadevrt(String(copy(code.data)))
    end
    files = needs_cudadevrt ? [CUDA_Compiler.libcudadevrt] : String[]
    return nvjitlink(options, inputs, files)
end

# does PTX code call functions from the device runtime?
uses_cudadevrt(ptx::String) = occursin(r"\.extern\s+\.func[^;]*?\b_*cuda\w*\s*\("s, ptx)

# input types of nvJitLink
const nvjitlink_input_types = Dict(:cubin => 1, :ptx => 2, :ltoir => 3, :fatbin => 4)
const NVJITLINK_INPUT_LIBRARY = 6

# link device code into a cubin with nvJitLink, adding `files` as libraries
function nvjitlink(options::Vector{String}, inputs::Vector{Pair{DeviceCode,String}},
                   files::Vector{String}=String[]; output::Symbol=:cubin)
    handle = Ref{Ptr{Cvoid}}(C_NULL)
    function errorlog()
        size = Ref{Csize_t}(0)
        @ccall CUDA_Compiler.libnvJitLink.nvJitLinkGetErrorLogSize(handle[]::Ptr{Cvoid},
                                                                  size::Ptr{Csize_t})::Cint
        size[] <= 1 && return ""
        buf = Vector{UInt8}(undef, size[])
        @ccall CUDA_Compiler.libnvJitLink.nvJitLinkGetErrorLog(handle[]::Ptr{Cvoid},
                                                              buf::Ptr{UInt8})::Cint
        return String(buf[1:end-1])
    end
    function infolog()
        size = Ref{Csize_t}(0)
        @ccall CUDA_Compiler.libnvJitLink.nvJitLinkGetInfoLogSize(handle[]::Ptr{Cvoid},
                                                                 size::Ptr{Csize_t})::Cint
        size[] <= 1 && return ""
        buf = Vector{UInt8}(undef, size[])
        @ccall CUDA_Compiler.libnvJitLink.nvJitLinkGetInfoLog(handle[]::Ptr{Cvoid},
                                                             buf::Ptr{UInt8})::Cint
        return String(buf[1:end-1])
    end
    function check(res, what)
        res == 0 && return
        msg = "Failed to link device code: $what failed with code $res"
        err = errorlog()
        isempty(err) || (msg *= "\n" * err)
        msg *= "\nInvocation arguments: $(join(options, ' '))"
        error(msg)
    end

    check(@ccall(CUDA_Compiler.libnvJitLink.nvJitLinkCreate(handle::Ptr{Ptr{Cvoid}}, length(options)::UInt32,
                                     options::Ptr{Cstring})::Cint),
          "nvJitLinkCreate")
    try
        for (code, name) in inputs
            data = code.data
            # PTX is a C string
            if code.format === :ptx && (isempty(data) || last(data) != 0x00)
                data = [data; 0x00]
            end
            check(@ccall(CUDA_Compiler.libnvJitLink.nvJitLinkAddData(handle[]::Ptr{Cvoid},
                                              nvjitlink_input_types[code.format]::Cint,
                                              data::Ptr{UInt8}, length(data)::Csize_t,
                                              name::Cstring)::Cint),
                  "adding $name")
        end
        for file in files
            check(@ccall(CUDA_Compiler.libnvJitLink.nvJitLinkAddFile(handle[]::Ptr{Cvoid},
                                              NVJITLINK_INPUT_LIBRARY::Cint,
                                              file::Cstring)::Cint),
                  "adding $file")
        end
        check(@ccall(CUDA_Compiler.libnvJitLink.nvJitLinkComplete(handle[]::Ptr{Cvoid})::Cint), "linking")
        info = infolog()
        isempty(info) || @debug "Device code linker info log:\n" * info _group=:CUDA

        size = Ref{Csize_t}()
        if output === :ptx
            check(@ccall(CUDA_Compiler.libnvJitLink.nvJitLinkGetLinkedPtxSize(
                             handle[]::Ptr{Cvoid}, size::Ptr{Csize_t})::Cint),
                  "nvJitLinkGetLinkedPtxSize")
            ptx = Vector{UInt8}(undef, size[])
            check(@ccall(CUDA_Compiler.libnvJitLink.nvJitLinkGetLinkedPtx(
                             handle[]::Ptr{Cvoid}, ptx::Ptr{UInt8})::Cint),
                  "nvJitLinkGetLinkedPtx")
            return resize!(ptx, size[] - 1)    # (without the terminating NUL)
        end
        check(@ccall(CUDA_Compiler.libnvJitLink.nvJitLinkGetLinkedCubinSize(handle[]::Ptr{Cvoid},
                                                     size::Ptr{Csize_t})::Cint),
              "nvJitLinkGetLinkedCubinSize")
        image = Vector{UInt8}(undef, size[])
        check(@ccall(CUDA_Compiler.libnvJitLink.nvJitLinkGetLinkedCubin(handle[]::Ptr{Cvoid},
                                                 image::Ptr{UInt8})::Cint),
              "nvJitLinkGetLinkedCubin")
        return image
    finally
        handle[] == C_NULL ||
            @ccall CUDA_Compiler.libnvJitLink.nvJitLinkDestroy(handle::Ptr{Ptr{Cvoid}})::Cint
    end
end

# link a compiled image into a session-local `CuFunction` on the active context
function link_kernel(image::Vector{UInt8}, entry::String,
                     relocs::GPUCompiler.Relocations)
    # load as an executable kernel object on the current context
    mod = try
        CuModule(image)
    catch err
        # loading synchronizes the device first, which reports exceptions of kernels that
        # ran before; that isn't a problem with the image.
        err isa CuError || rethrow()

        # Module loading during capture is unsupported by older drivers. Let the
        # capture caller handle the original error without reporting a bad image.
        if ERROR_STREAM_CAPTURE_UNSUPPORTED <= err.code <= ERROR_STREAM_CAPTURE_IMPLICIT
            rethrow()
        end

        # the driver rejected our compiled image (e.g. ERROR_NOT_SUPPORTED). dump the cubin
        # so the failure can be reported with a reproducer, mirroring how we keep the PTX
        # around when `ptxas` fails above.
        cubin = tempname(cleanup=false) * ".cubin"
        write(cubin, image)
        @error "Failed to load compiled kernel image.\nIf you think this is a bug, please file an issue and attach $(cubin)"
        if parse(Bool, get(ENV, "BUILDKITE", "false"))
            run(`buildkite-agent artifact upload $(cubin)`)
        end
        rethrow()
    end
    # patch every relocation record with its session-resolved word. resolution permanently
    # roots the referenced Julia values, so no per-kernel root bookkeeping is needed.
    strings = Pair{UInt,String}[]
    for (rec, word) in GPUCompiler.resolved_relocations(relocs)
        ptr_ref = Ref{CuPtr{Cvoid}}()
        size_ref = Ref{Csize_t}()
        cuModuleGetGlobal_v2(ptr_ref, size_ref, mod, rec.name)
        rec.offset + sizeof(UInt) <= size_ref[] ||
            error("Relocation '$(rec.name)+$(rec.offset)' is outside its " *
                  "$(size_ref[])-byte global")
        word_ref = Ref(word)
        cuMemcpyHtoD_v2(ptr_ref[] + rec.offset, word_ref, sizeof(UInt))
        target = rec.target
        if target isa GPUCompiler.JuliaValueRef && target.value isa String
            push!(strings, word => target.value)
        end
    end
    # the host prints String constants by these words (see `HostString`). they are addresses
    # in this process, so they don't belong in a package image
    ccall(:jl_generating_output, Cint, ()) != 0 || register_host_strings!(strings)
    return CuFunction(mod, entry)
end

# look up the cached compilation artifacts for `job`, running the compiler on a miss.
#
# Storage is managed by `GPUCompiler.cached_results`: Julia's integrated code cache on 1.11+
# (which also persists artifacts through precompilation), or a session-local store on 1.10.
# `image === nothing` identifies a freshly-created `CUDACompilerResults` that hasn't been
# compiled yet. Every lookup is reported to the `@device_code_*` hook, so reflection
# observes cached kernels without recompiling them.
#
# Must be called with `cufunction_lock` held. Code generation happens under that lock, but
# it is released while `ptxas` and `nvlink` run, so that other tasks can generate or look
# up other kernels in the meantime. Concurrent requests for a job that is being assembled
# wait for that result instead of compiling the job again.
#
# Specialize on the target/parameter types so callers can avoid boxing CompilerJob.
# Keep the body out of callers that specialize per kernel.
@noinline function compile_or_lookup(job::CompilerJob)::CUDACompilerResults
    GPUCompiler.run_compile_hook(job)
    while true
        res = GPUCompiler.cached_results(CUDACompilerResults, job)
        if res !== nothing && res.image !== nothing
            return res
        end
        assembled = get(assembling_jobs, job, nothing)
        assembled === nothing && return compile_and_store(job)
        # the other task may fail, in which case we compile the job ourselves
        Base.wait(assembled)
    end
end

# kept separate so that the cache-hit path above stays cheap
@noinline function compile_and_store(job::CompilerJob)::CUDACompilerResults
    t0 = time_ns()
    ptx = emit_ptx(job)
    compile_time = time_ns() - t0
    assembled = Threads.Condition(cufunction_lock)
    assembling_jobs[job] = assembled
    try
        # when the lock is held reentrantly, this keeps it held and assembles under it
        unlock(cufunction_lock)
        t0 = time_ns()
        image = try
            link(job, ptx)
        finally
            # (not counting the wait for the lock)
            compile_time += time_ns() - t0
            # an interrupt here would leave us without the lock, unable to wake waiters
            Base.disable_sigint(() -> lock(cufunction_lock))
        end
        record_compilation!(compile_time / 1e9)

        # GPUCompiler selects persistent or session-local storage from the relocation
        # strategy and the Julia runtime's relocation support.
        res = GPUCompiler.cached_results(CUDACompilerResults, job)::CUDACompilerResults
        res.entry = ptx.entry
        res.relocations = ptx.relocations
        res.exception_sites = ptx.exception_sites
        # (kernels that fit their parameter budget take all arguments by value)
        plan = ptx.param_spill
        res.param_spill = plan === nothing || isempty(plan.spilled) ? nothing : plan
        res.param_spill === nothing || log_param_spill(job, res.param_spill)
        res.hostcall_targets = ptx.hostcall_targets
        res.image = image
        return res
    finally
        delete!(assembling_jobs, job)
        notify(assembled)
    end
end

# jobs whose PTX code is being assembled, see `compile_or_lookup`
const assembling_jobs = Dict{CompilerJob,Threads.Condition}()


## compilation statistics, reported by `CUDA.@timed` and `CUDA.@time`

mutable struct CompileStats
    # kernels compiled to a device image, and the time that took
    Base.@atomic compile_count::Int
    Base.@atomic compile_time::Float64

    # kernel images loaded into a context
    Base.@atomic link_count::Int
end

CompileStats() = CompileStats(0, 0.0, 0)

Base.copy(stats::CompileStats) =
    CompileStats(stats.compile_count, stats.compile_time, stats.link_count)

Base.:(-)(a::CompileStats, b::CompileStats) = (;
    compile_count = a.compile_count - b.compile_count,
    compile_time  = a.compile_time  - b.compile_time,
    link_count    = a.link_count    - b.link_count)

const compile_stats = CompileStats()

# (not while generating output, which would persist the counts in the package image)
function record_compilation!(time::Float64)
    ccall(:jl_generating_output, Cint, ()) == 1 && return
    Base.@atomic compile_stats.compile_count += 1
    Base.@atomic compile_stats.compile_time += time
    return
end

function record_link!()
    ccall(:jl_generating_output, Cint, ()) == 1 && return
    Base.@atomic compile_stats.link_count += 1
    return
end


## helpers

# run a binary and collect all relevant output
function run_and_collect(cmd)
    stdout = Pipe()
    proc = run(pipeline(ignorestatus(cmd); stdout, stderr=stdout), wait=false)
    close(stdout.in)

    # (not on another task, which would inherit the caller's scoped values, like a graph
    # capture, and could keep them alive)
    log = strip(String(read(stdout)))
    Base.wait(proc)

    return proc, log
end
