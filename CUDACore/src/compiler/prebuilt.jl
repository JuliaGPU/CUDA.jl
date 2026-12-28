# kernels of programs that `juliac --trim` builds, which don't include the compiler.
# GPUCompiler finds the launches, compiles their kernels with `prebuild` during the build,
# and makes `cached_lookup` use `load_prebuilt` instead of `KernelLinker`.

# there is no device to compile for during the build, so kernels target a fixed baseline: the
# oldest architecture that CUDA 13 supports, with the PTX ISA of CUDA 12.0. that is a policy,
# so that programs don't depend on the system they were built on. the driver compiles the PTX
# for the actual device, but code that queries the target sees this one.
const prebuilt_target = (; arch=sm"75", ptx=v"8.0", codegen=:nvptx)

# the build only knows the types of the compiler options, so each has to be handled for all
# values of its type. other options, or other types, make the build fail.
const ThreadCount = Union{Nothing,Integer,Tuple{Vararg{Integer}}}
const PREBUILT_OPTIONS = (;
    # these change the generated code, so there is a variant of the kernel for every value
    always_inline=Bool, fastmath=Bool,
    # these are directives of the kernel, inserted in its PTX when loading it. LLVM doesn't
    # see them, so it can't optimize for them, e.g., using the maximum value of `threadIdx`.
    minthreads=ThreadCount, maxthreads=ThreadCount,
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

function GPUCompiler.prebuild(::Type{<:KernelLinker}, ft::Type, tt::Type,
                              ::Type{Tuple{CuContext,NamedTuple{names,types}}}) where {names,types}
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
    return PrebuiltKernel[prebuild_variant(ft, tt, ptx; kw...) for kw in variants]
end

function prebuild_variant(ft::Type, tt::Type, ptx::Dict; kwargs...)
    config = _compiler_config(nothing; prebuilt_target..., kwargs...)
    res = emit_ptx(CompilerJob(methodinstance(ft, tt), config))
    res.needs_cudadevrt &&
        throw(ArgumentError("trimmed programs don't support the CUDA device runtime"))
    res.hostcall_targets === nothing ||
        throw(ArgumentError("trimmed programs don't support kernels that call host functions"))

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
    directives = directive(".reqntid", thread_count(get(kw, :minthreads, nothing))) *
                 directive(".maxntid", thread_count(get(kw, :maxthreads, nothing))) *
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
directive(name::String, (x, y, z)::Dims{3}) = string("\n", name, " ", x, ", ", y, ", ", z)

# missing dimensions are 1, like when GPUCompiler emits these directives
thread_count(::Nothing) = nothing
thread_count(value::Integer) = thread_count((value,))
thread_count(value::Tuple{Vararg{Integer,N}}) where {N} =
    ntuple(i -> i <= N ? Int(value[i]) : 1, Val(3))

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
