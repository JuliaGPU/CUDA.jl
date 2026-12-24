# kernels of programs that `juliac --trim` builds: GPUCompiler compiles the kernels that
# `cufunction` looks up with `prebuilt_kernel` while building, with `prebuilt_image`

# options that can't be type parameters are represented by their type, which is refused
struct PrebuiltOptions{K} end
prebuilt_options(kw::NamedTuple) =
    all(x -> isbits(x) || x isa Symbol, kw) ? PrebuiltOptions{kw} : PrebuiltOptions{typeof(kw)}

# (defined before `lookup_prebuilt`, whose generator calls it)
function prebuilt_branches(bools, values)
    if isempty(bools)
        fixed = Expr(:tuple, Expr(:parameters, values...))
        return :(GPUCompiler.prebuilt_kernel(F, tt, prebuilt_options(merge(kw, $fixed))))
    end
    name, rest = bools[1], bools[2:end]
    return :(kw.$name ? $(prebuilt_branches(rest, [values; Expr(:kw, name, true)])) :
                        $(prebuilt_branches(rest, [values; Expr(:kw, name, false)])))
end

# `nothing` in a session. Booleans that are only known at run time (e.g. those of the
# KernelAbstractions back-end) are branched on, so that the build compiles both values.
@generated function lookup_prebuilt(::Type{F}, tt::Type,
                                     kw::NamedTuple{names,types}) where {F,names,types}
    bools = [names[i] for i in 1:length(names) if fieldtype(types, i) === Bool]
    return Expr(:block, Expr(:meta, :inline), prebuilt_branches(bools, Expr[]))
end

# there is no device, so target the oldest that CUDA 13 supports, with the PTX ISA of CUDA
# 12.0; the driver compiles the PTX for the actual device
const prebuilt_target = (; arch=sm"75", ptx=v"8.0")

function GPUCompiler.prebuilt_image(::Type{PrebuiltOptions{kw}}, ft::Type,
                                    tt::Type) where {kw}
    kw isa NamedTuple ||
        throw(ArgumentError("the compiler options of a kernel in a trimmed program must be numbers, booleans or symbols, not $(fieldtypes(kw))"))
    # (an error when launching, as the other value of the Boolean is compiled too)
    get(kw, :rdc, false) && return "trimmed programs don't support relocatable device code"
    config = _compiler_config(nothing; prebuilt_target..., kw...)
    ptx = emit_ptx(CompilerJob(methodinstance(ft, tt), config))
    ptx.needs_cudadevrt &&
        throw(ArgumentError("trimmed programs don't support the CUDA device runtime"))
    ptx.hostcall_targets === nothing ||
        throw(ArgumentError("trimmed programs don't support kernels that call host functions"))

    res = CUDACompilerResults()
    res.image = Vector{UInt8}(ptx.asm * '\0')
    res.entry = ptx.entry
    res.relocations = ptx.relocations
    res.exception_sites = ptx.exception_sites
    plan = ptx.param_spill
    res.param_spill = plan === nothing || isempty(plan.spilled) ? nothing : plan
    return res
end
