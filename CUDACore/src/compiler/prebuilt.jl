# kernels of programs that `juliac --trim` builds, which don't include the compiler.
# GPUCompiler finds the launches, compiles their kernels with `prebuild` during the build,
# and makes `cached_lookup` use `load_prebuilt` instead of `KernelLinker`.

# there is no device, so target the oldest that CUDA 13 supports, with the PTX ISA of CUDA
# 12.0; the driver compiles the PTX for the actual device
const prebuilt_target = (; arch=sm"75", ptx=v"8.0", codegen=:nvptx)

# options that only end up as directives of the kernel are inserted when loading it, so
# their values don't have to be known when building
const PTX_DIRECTIVES = (; minthreads=".reqntid", maxthreads=".maxntid",
                          blocks_per_sm=".minnctapersm", maxregs=".maxnreg")
const PTXDirectives = NTuple{4,Dims{3}}    # their values, or zeros to leave them out
directive_value(::Nothing) = (0, 0, 0)
directive_value(value::Integer) = (Int(value), 1, 1)
directive_value(value::Tuple{Vararg{Integer,N}}) where {N} =
    ntuple(i -> i <= N ? Int(value[i]) : 1, Val(3))
ptx_directives(kw::NamedTuple) =
    (directive_value(get(kw, :minthreads, nothing)),
     directive_value(get(kw, :maxthreads, nothing)),
     directive_value(get(kw, :blocks_per_sm, nothing)),
     directive_value(get(kw, :maxregs, nothing)))::PTXDirectives

struct PrebuiltKernel
    always_inline::Bool
    fastmath::Bool

    ptx::Vector{UInt8}
    header_end::Int         # the offset at which to insert directives
    entry::String
    relocations::GPUCompiler.Relocations
    exception_sites::Vector{GPUCompiler.ExceptionSite}
    param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan}

    # what has been loaded, protected by `cufunction_lock`. the lookup cache only keeps a few
    # results, and loading a module is expensive
    kernels::Vector{Tuple{CuContext,PTXDirectives,LinkedKernel}}
end

function GPUCompiler.prebuild(::Type{<:KernelLinker}, ft::Type, tt::Type,
                              ::Type{Tuple{CuContext,NamedTuple{names,types}}}) where {names,types}
    for (name, T) in zip(names, fieldtypes(types))
        supported = name in (:always_inline, :fastmath, :rdc) ? T === Bool :
                    name in (:minthreads, :maxthreads) ?
                        T <: Union{Nothing,Integer,Tuple{Vararg{Integer}}} :
                    name in (:blocks_per_sm, :maxregs) ? T <: Union{Nothing,Integer} :
                    name in (:name, :arch, :cap, :ptx) && T === Nothing
        supported || throw(ArgumentError("trimmed programs don't support the compiler option `$name::$T`"))
    end

    values(name) = name in names ? (false, true) : (false,)
    return PrebuiltKernel[prebuild_kernel(ft, tt; always_inline, fastmath)
                          for always_inline in values(:always_inline)
                          for fastmath in values(:fastmath)]
end

function prebuild_kernel(ft::Type, tt::Type; always_inline::Bool, fastmath::Bool)
    config = _compiler_config(nothing; prebuilt_target..., always_inline, fastmath)
    res = emit_ptx(CompilerJob(methodinstance(ft, tt), config))
    res.needs_cudadevrt &&
        throw(ArgumentError("trimmed programs don't support the CUDA device runtime"))
    res.hostcall_targets === nothing ||
        throw(ArgumentError("trimmed programs don't support kernels that call host functions"))

    header = findfirst(".entry $(res.entry)(", res.asm)
    header === nothing && error("could not find kernel $(res.entry) in its PTX code")
    header_end = findnext(')', res.asm, last(header))::Int
    plan = res.param_spill
    return PrebuiltKernel(always_inline, fastmath, Vector{UInt8}(res.asm * '\0'), header_end,
                          res.entry, res.relocations, res.exception_sites,
                          plan === nothing || isempty(plan.spilled) ? nothing : plan, [])
end

function GPUCompiler.load_prebuilt(images::Vector{PrebuiltKernel},
                                   (ctx, kw)::Tuple{CuContext,NamedTuple})
    get(kw, :rdc, false) === true &&
        throw(ArgumentError("trimmed programs don't support relocatable device code"))
    return load_prebuilt_kernel(images, ctx, get(kw, :always_inline, false)::Bool,
                                get(kw, :fastmath, false)::Bool, ptx_directives(kw))
end

function load_prebuilt_kernel(images::Vector{PrebuiltKernel}, ctx::CuContext,
                              always_inline::Bool, fastmath::Bool,
                              directives::PTXDirectives)
    for image in images
        image.always_inline == always_inline && image.fastmath == fastmath || continue
        return Base.@lock cufunction_lock begin
            for (cached_ctx, cached_directives, linked) in image.kernels
                cached_ctx === ctx && cached_directives == directives && return linked
            end
            linked = link_results(CuModule(add_directives(image, directives)), image, nothing)
            push!(image.kernels, (ctx, directives, linked))
            linked
        end
    end
    error("this kernel was not compiled for these options")
end

function add_directives(image::PrebuiltKernel, directives::PTXDirectives)
    ptx = image.ptx[1:image.header_end]
    for i in 1:length(directives)
        x, y, z = directives[i]
        x == 0 && continue
        append!(ptx, codeunits(string("\n", PTX_DIRECTIVES[i], " ", x)))
        # (the other directives take a single value)
        i <= 2 && append!(ptx, codeunits(string(", ", y, ", ", z)))
    end
    return append!(ptx, @view image.ptx[image.header_end+1:end])
end
