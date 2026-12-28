# kernels of programs that `juliac --trim` builds, which don't include the compiler.
# GPUCompiler finds the launches, compiles their kernels with `prebuild` during the build,
# and makes `cached_lookup` use `load_prebuilt` instead of `KernelLinker`.

# there is no device to compile for during the build, so kernels target a fixed baseline:
# sm_75 (the oldest architecture CUDA 13 supports) with PTX ISA 8.0 (valid from CUDA 12.0
# on). that is a policy, so that programs don't depend on the system they were built on. the
# driver compiles the PTX for the actual device, but code that queries the target sees this
# one. projects can override it with the `prebuilt_arch` and `prebuilt_ptx` preferences.
function prebuilt_target(;
    arch = Preferences.load_preference(@__MODULE__, "prebuilt_arch", "sm_75"),
    ptx = Preferences.load_preference(@__MODULE__, "prebuilt_ptx", "8.0"),
)
    arch isa String ||
        throw(ArgumentError("invalid `prebuilt_arch` preference $(repr(arch)): expected a string such as \"sm_75\""))
    ptx isa String ||
        throw(ArgumentError("invalid `prebuilt_ptx` preference $(repr(ptx)): expected a string such as \"8.0\""))
    return (; arch=SMVersion(arch), ptx=VersionNumber(ptx), codegen=:nvptx)
end

function check_prebuilt_preferences(codegen=default_codegen, ptxas_flags=default_ptxas_flags)
    codegen === :nvptx ||
        throw(ArgumentError("trimmed programs don't support the `codegen` preference $(repr(codegen)); clear it or set it to \"nvptx\""))
    isempty(ptxas_flags) ||
        throw(ArgumentError("trimmed programs don't support the `ptxas_flags` preference $(repr(ptxas_flags)); clear it"))
    return nothing
end

# the build only knows the types of the compiler options, so each has to be handled for all
# values of its type. other options, or other types, make the build fail.
const PREBUILT_OPTIONS = (;
    # these change the generated code, so there is a variant of the kernel for every value
    always_inline=Bool, fastmath=Bool,
    # these are directives of the kernel, inserted in its PTX when loading it. LLVM doesn't
    # see them, so it can't optimize for them, e.g., using the maximum value of `threadIdx`.
    minthreads=Union{Nothing,CuDim}, maxthreads=Union{Nothing,CuDim},
    blocks_per_sm=Union{Nothing,Integer}, maxregs=Union{Nothing,Integer},
    # these only support their default. KernelAbstractions always passes `name` and `rdc`; the
    # value of the latter is checked when loading.
    name=Nothing, arch=Nothing, cap=Nothing, ptx=Nothing, rdc=Bool)

struct PrebuiltKernel
    always_inline::Bool
    fastmath::Bool

    ptx::Vector{UInt8}      # shared by variants with the same code
    header_end::Int         # the offset at which to insert directives
    entry::String
    relocations::GPUCompiler.Relocations
    exception_sites::Vector{GPUCompiler.ExceptionSite}
    param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan}

    # what has been loaded, by context and directives, protected by `cufunction_lock`. the
    # lookup cache only keeps a few results, and loading a module is expensive
    kernels::Vector{Tuple{CuContext,String,LinkedKernel}}
end

GPUCompiler.prebuilt_type(::Type{<:KernelLinker}) = Vector{PrebuiltKernel}

function GPUCompiler.prebuild(::Type{<:KernelLinker}, ft::Type, tt::Type,
                              ::Type{Tuple{CuContext,NamedTuple{names,types}}}) where {names,types}
    check_prebuilt_preferences()
    target = prebuilt_target()
    for (name, T) in zip(names, fieldtypes(types))
        T <: get(PREBUILT_OPTIONS, name, Union{}) ||
            throw(ArgumentError("trimmed programs don't support the compiler option `$name::$T`"))
    end

    # (options that aren't passed keep their default)
    variants = [(;)]
    for name in (:always_inline, :fastmath)
        name in names || continue
        variants = [merge(kw, NamedTuple{(name,)}((value,))) for kw in variants
                                                             for value in (false, true)]
    end
    # most kernels don't depend on every option, and PTX is most of what a program stores
    ptx = Dict{Vector{UInt8},Vector{UInt8}}()
    return PrebuiltKernel[prebuild_variant(ft, tt, target, ptx; kw...) for kw in variants]
end

function prebuild_variant(ft::Type, tt::Type, target::NamedTuple, ptx::Dict; kwargs...)
    config = _compiler_config(nothing; target..., kwargs...)
    res = emit_ptx(CompilerJob(methodinstance(ft, tt), config))
    res.needs_cudadevrt &&
        throw(ArgumentError("trimmed programs don't support the CUDA device runtime"))
    res.hostcall_targets === nothing ||
        throw(ArgumentError("trimmed programs don't support kernels that call host functions"))
    isempty(res.libraries) ||
        throw(ArgumentError("trimmed programs don't support `@devicecall` yet: the library's code would have to be linked while building the program"))

    header = findfirst(".entry $(res.entry)(", res.asm)
    header === nothing && error("could not find kernel $(res.entry) in its PTX code")
    header_end = findnext(')', res.asm, last(header))::Int
    code = Vector{UInt8}(res.asm * '\0')
    plan = res.param_spill
    return PrebuiltKernel(config.always_inline, config.target.fastmath,
                          get!(ptx, code, code), header_end,
                          res.entry, res.relocations, res.exception_sites,
                          plan === nothing || isempty(plan.spilled) ? nothing : plan, [])
end

function GPUCompiler.load_prebuilt(variants::Vector{PrebuiltKernel},
                                   (ctx, kw)::Tuple{CuContext,NamedTuple})
    get(kw, :rdc, false) &&
        throw(ArgumentError("trimmed programs don't support relocatable device code"))
    directives = directive(".reqntid", thread_dims(get(kw, :minthreads, nothing))) *
                 directive(".maxntid", thread_dims(get(kw, :maxthreads, nothing))) *
                 directive(".minnctapersm", get(kw, :blocks_per_sm, nothing)) *
                 directive(".maxnreg", get(kw, :maxregs, nothing))
    for kernel in variants
        # (if an option isn't passed, all variants use its default)
        get(kw, :always_inline, kernel.always_inline) == kernel.always_inline || continue
        get(kw, :fastmath, kernel.fastmath) == kernel.fastmath || continue
        return load_variant(kernel, ctx, directives)
    end
    error("unreachable: `prebuild` compiles every variant")
end

directive(name::String, ::Nothing) = ""
directive(name::String, value::Integer) = string("\n", name, " ", Int(value))
directive(name::String, dims::CuDim3) =
    string("\n", name, " ", dims.x, ", ", dims.y, ", ", dims.z)

# missing dimensions are 1, like when GPUCompiler emits these directives
thread_dims(::Nothing) = nothing
thread_dims(value::Integer) = CuDim3(value)
thread_dims(value::Tuple) = CuDim3(map(Int, value))     # (which can have different types)

# (not specialized on the options, so only compiled once)
function load_variant(kernel::PrebuiltKernel, ctx::CuContext, directives::String)
    Base.@lock cufunction_lock begin
        for (cached_ctx, cached_directives, linked) in kernel.kernels
            cached_ctx === ctx && cached_directives == directives && return linked
        end
        ptx = kernel.ptx[1:kernel.header_end]
        append!(ptx, codeunits(directives))
        append!(ptx, @view kernel.ptx[kernel.header_end+1:end])
        linked = link_results(CuModule(ptx), kernel, nothing)
        push!(kernel.kernels, (ctx, directives, linked))
        return linked
    end
end
