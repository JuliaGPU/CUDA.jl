# compatibility with EnzymeCore
module EnzymeCoreExt

using CUDACore
import CUDACore: GPUCompiler, CUDABackend

using EnzymeCore
using EnzymeCore.EnzymeRules

function EnzymeCore.EnzymeRules.inactive_noinl(::typeof(CUDACore.context!), args...)
    return nothing
end
function EnzymeCore.EnzymeRules.inactive_noinl(::typeof(CUDACore.is_pinned), args...)
    return nothing
end
function EnzymeCore.EnzymeRules.inactive_noinl(::typeof(CUDACore.device_synchronize), args...)
    return nothing
end
function EnzymeCore.EnzymeRules.inactive(::typeof(CUDACore.launch_configuration), args...; kwargs...)
    return nothing
end
function EnzymeCore.EnzymeRules.inactive(::typeof(synchronize), args...; kwargs...)
    return nothing
end
# compiling a kernel has no derivative; launching the resulting kernel object is
# differentiated by the `HostKernel` rules below
function EnzymeCore.EnzymeRules.inactive(::typeof(cufunction), args...; kwargs...)
    return nothing
end

function EnzymeCore.compiler_job_from_backend(backend::CUDABackend, @nospecialize(F::Type), @nospecialize(TT::Type))
    mi = GPUCompiler.methodinstance(F, TT)
    return GPUCompiler.CompilerJob(mi, CUDACore.compiler_config(CUDACore.device();
                                                               fastmath=backend.fastmath,
                                                               rdc=backend.rdc))
end

function metaf(config, fn, args::Vararg{Any, N}) where N
    EnzymeCore.autodiff_deferred(EnzymeCore.set_runtime_activity(Forward, config), Const(fn), Const, args...)
    nothing
end


## rule results

# Most rules below return a primal and a shadow for each batch lane, of which the config
# says which are needed. These helpers assemble the return value of a rule from a thunk
# computing the primal and a function computing the shadow of lane `i`.

@inline function forward_return(config, primal::P, shadow::S) where {P, S}
    width = EnzymeRules.width(config)
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        if width == 1
            Duplicated(primal(), shadow(1))
        else
            BatchDuplicated(primal(), ntuple(shadow, Val(width)))
        end
    elseif EnzymeRules.needs_shadow(config)
        width == 1 ? shadow(1) : ntuple(shadow, Val(width))
    elseif EnzymeRules.needs_primal(config)
        primal()
    else
        nothing
    end
end

@inline function augmented_return(config, ::Type{RT}, primal::P, shadow::S,
                                  tape=nothing) where {RT, P, S}
    width = EnzymeRules.width(config)
    p = EnzymeRules.needs_primal(config) ? primal() : nothing
    s = if EnzymeRules.needs_shadow(config)
        width == 1 ? shadow(1) : ntuple(shadow, Val(width))
    else
        nothing
    end
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       typeof(tape)}(p, s, tape)
end

# the shadow of an annotated argument in batch lane `i`
@inline shadow_lane(config, x, i) = EnzymeRules.width(config) == 1 ? x.dval : x.dval[i]


## argument conversion

# the shadow of a constant argument is a zero of the same shape
@inline converted_shadow(config, x::Const, i) = cudaconvert(EnzymeCore.make_zero(x.val))
# a mixed-activity argument boxes its shadow in a `Ref`, which `cudaconvert` would otherwise
# convert to a `KernelRefValue` instead of converting the shadow itself
@inline converted_shadow(config, x::Union{MixedDuplicated, BatchMixedDuplicated}, i) =
    cudaconvert(shadow_lane(config, x, i)[])
@inline converted_shadow(config, x, i) = cudaconvert(shadow_lane(config, x, i))

function EnzymeCore.EnzymeRules.forward(config, ofn::Const{typeof(cudaconvert)},
                                        ::Type{RT}, x::IT) where {RT, IT}
    forward_return(config, () -> ofn.val(x.val), i -> converted_shadow(config, x, i))
end

function EnzymeCore.EnzymeRules.augmented_primal(config, ofn::Const{typeof(cudaconvert)}, ::Type{RT}, x::IT) where {RT, IT}
    augmented_return(config, RT, () -> ofn.val(x.val), i -> converted_shadow(config, x, i))
end

function EnzymeCore.EnzymeRules.reverse(config, ofn::Const{typeof(cudaconvert)}, ::Type{RT}, tape, x::IT) where {RT, IT}
    (nothing,)
end


## array construction

# The shadow of a freshly allocated array is zeroed bytewise, like Enzyme zeroes the
# shadows of CPU allocations: `zero(T)` is not defined for an arbitrary isbits struct.
@inline function zeroed_shadow(::Type{CT}, ctor, uval, primargs) where {CT}
    shadow = ctor(uval.val, primargs...)::CT
    fill!(reinterpret(UInt8, vec(shadow)), 0x00)
    return shadow
end

function EnzymeCore.EnzymeRules.forward(config, ofn::Const{<:Type{CT}},
        ::Type{RT}, uval::EnzymeCore.Annotation{UndefInitializer}, args...) where {CT <: CuArray, RT}
    primargs = map(arg -> arg.val, args)
    forward_return(config, () -> ofn.val(uval.val, primargs...),
                   i -> zeroed_shadow(CT, ofn.val, uval, primargs))
end

# an array wrapping existing memory has the array wrapping the shadow memory as its shadow
function EnzymeCore.EnzymeRules.forward(config, ofn::Const{<:Type{CT}},
        ::Type{RT}, uval::EnzymeCore.Annotation{DR}, args...; kwargs...) where {CT <: CuArray, DR <: CUDACore.DataRef, RT}
    primargs = map(arg -> arg.val, args)
    forward_return(config, () -> ofn.val(uval.val, primargs...; kwargs...),
                   i -> ofn.val(shadow_lane(config, uval, i), primargs...; kwargs...))
end

## kernel launches

# A kernel launch is differentiated by launching a meta-kernel instead, which differentiates
# the kernel function on the device. For reverse mode, the forward meta-kernel stores one
# tape entry per thread in a `CuArray`, which the reverse meta-kernel then consumes.
#
# The meta-kernels take the annotated arguments as they are passed to the rule; the
# host-to-device conversion of `KernelCall` recurses into the annotations, so both the
# primal and the shadow arrays are tracked by the launch's managed-memory bookkeeping.

function meta_augf(config, f, ::Val{ModifiedBetween}, tape::CuDeviceArray{TapeType},
                   args::Vararg{Any, N}) where {ModifiedBetween, TapeType, N}
    forward, _ = EnzymeCore.autodiff_deferred_thunk(
        ReverseSplitModified(EnzymeCore.set_runtime_activity(ReverseSplitWithPrimal, config), Val(ModifiedBetween)),
        TapeType,
        Const{Core.Typeof(f)},
        Const{Nothing},
        map(typeof, args)...,
    )

    @inbounds tape[thread_index()] = forward(Const(f), args...)[1]
    nothing
end

function meta_revf(config, f, ::Val{ModifiedBetween}, tape::CuDeviceArray{TapeType},
                   args::Vararg{Any, N}) where {ModifiedBetween, TapeType, N}
    _, reverse = EnzymeCore.autodiff_deferred_thunk(
        ReverseSplitModified(EnzymeCore.set_runtime_activity(ReverseSplitWithPrimal, config), Val(ModifiedBetween)),
        TapeType,
        Const{Core.Typeof(f)},
        Const{Nothing},
        map(typeof, args)...,
    )

    reverse(Const(f), args..., @inbounds tape[thread_index()])
    nothing
end

# linear index of the current thread across the whole grid, starting at 1
@inline function thread_index()
    idx = 0
    # idx *= gridDim().x
    idx += blockIdx().x-1

    idx *= gridDim().y
    idx += blockIdx().y-1

    idx *= gridDim().z
    idx += blockIdx().z-1

    idx *= blockDim().x
    idx += threadIdx().x-1

    idx *= blockDim().y
    idx += threadIdx().y-1

    idx *= blockDim().z
    idx += threadIdx().z-1
    return idx + 1
end

# kernel argument types after host-to-device conversion
@inline device_types(args...) = map(arg -> typeof(cudaconvert(arg)), args)

@inline function launch_meta(meta, launch_kwargs, compiler_kwargs, args...)
    call = CUDACore.KernelCall(meta, args...)
    kernel = CUDACore.kernel_compile(call; compiler_kwargs...)
    CUDACore.kernel_launch(kernel, call; launch_kwargs...)
    return
end

function forward_launch(config, f::F, launch_kwargs, compiler_kwargs,
                        args::Vararg{Any, N}) where {F, N}
    launch_meta(metaf, launch_kwargs, compiler_kwargs, config, f, args...)
end

# `ModifiedBetween` describes `(f, args...)`, matching the meta-kernel's differentiated call
function augmented_launch(config, f::F, ::Val{ModifiedBetween}, launch_kwargs, compiler_kwargs,
                          args::Vararg{Any, N}) where {F, ModifiedBetween, N}
    TapeType = EnzymeCore.tape_type(
        EnzymeCore.compiler_job_from_backend(CUDABackend(), typeof(Base.identity), Tuple{Float64}),
        ReverseSplitModified(EnzymeCore.set_runtime_activity(ReverseSplitWithPrimal, config), Val(ModifiedBetween)),
        Const{F},
        Const{Nothing},
        device_types(args...)...,
    )
    threads = CuDim3(get(launch_kwargs, :threads, 1))
    blocks = CuDim3(get(launch_kwargs, :blocks, 1))
    subtape = CuArray{TapeType}(undef, blocks.x*blocks.y*blocks.z*threads.x*threads.y*threads.z)

    launch_meta(meta_augf, launch_kwargs, compiler_kwargs,
                config, f, Val(ModifiedBetween), subtape, args...)
    return subtape
end

function reverse_launch(config, f::F, ::Val{ModifiedBetween}, subtape, launch_kwargs, compiler_kwargs,
                        args::Vararg{Any, N}) where {F, ModifiedBetween, N}
    launch_meta(meta_revf, launch_kwargs, compiler_kwargs,
                config, f, Val(ModifiedBetween), subtape, args...)
end

# the kernel object returned by a launch is inactive; hand it back as primal and/or shadow
@inline kernel_result(compile, config, ::Type{RT}) where {RT} =
    forward_return(config, compile, _ -> compile())

@inline kernel_augmented_result(compile, config, ::Type{RT}, tape) where {RT} =
    augmented_return(config, RT, compile, _ -> compile(), tape)


### `@cuda`

# `@cuda` expands to `kernel_pipeline`, which receives the host function and the
# un-converted host arguments as individual positional arguments. Hooking it keeps
# Enzyme out of argument conversion, compilation, and the managed-memory bookkeeping
# of the launch, none of which is differentiable.

const KernelPipeline = typeof(CUDACore.kernel_pipeline)

# `overwritten(config)` covers `(kernel_pipeline, backend, f, Val(launch), args...)`,
# whereas the meta-kernels differentiate `f(args...)`
@inline function pipeline_overwritten(config)
    ow = EnzymeRules.overwritten(config)
    return (ow[3], ow[5:end]...)
end

@inline function primal_kernel(backend, f, compiler_kwargs, args...)
    tt = Tuple{map(arg -> Core.Typeof(cudaconvert(arg.val)), args)...}
    return CUDACore.kernel_compile(backend, f, tt; compiler_kwargs...)
end

function EnzymeCore.EnzymeRules.forward(config, ofn::Const{KernelPipeline}, ::Type{RT},
                                        backend::Const{CUDACore.LLVMBackend},
                                        f::EnzymeCore.Annotation{F}, ::Const{Val{launch}},
                                        args::Vararg{EnzymeCore.Annotation, N};
                                        launch_kwargs::NamedTuple=(;),
                                        compiler_kwargs...) where {RT, F, launch, N}
    if launch
        forward_launch(config, f.val, launch_kwargs, compiler_kwargs, args...)
    end
    return kernel_result(config, RT) do
        primal_kernel(backend.val, f.val, compiler_kwargs, args...)
    end
end

function EnzymeCore.EnzymeRules.augmented_primal(config, ofn::Const{KernelPipeline}, ::Type{RT},
                                                 backend::Const{CUDACore.LLVMBackend},
                                                 f::EnzymeCore.Annotation{F}, ::Const{Val{launch}},
                                                 args::Vararg{EnzymeCore.Annotation, N};
                                                 launch_kwargs::NamedTuple=(;),
                                                 compiler_kwargs...) where {RT, F, launch, N}
    tape = if launch
        augmented_launch(config, f.val, Val(pipeline_overwritten(config)),
                         launch_kwargs, compiler_kwargs, args...)
    else
        nothing
    end
    return kernel_augmented_result(config, RT, tape) do
        primal_kernel(backend.val, f.val, compiler_kwargs, args...)
    end
end

function EnzymeCore.EnzymeRules.reverse(config, ofn::Const{KernelPipeline}, ::Type{RT}, tape,
                                        backend::Const{CUDACore.LLVMBackend},
                                        f::EnzymeCore.Annotation{F}, ::Const{Val{launch}},
                                        args::Vararg{EnzymeCore.Annotation, N};
                                        launch_kwargs::NamedTuple=(;),
                                        compiler_kwargs...) where {RT, F, launch, N}
    if launch
        reverse_launch(config, f.val, Val(pipeline_overwritten(config)), tape,
                       launch_kwargs, compiler_kwargs, args...)
    end
    return ntuple(_ -> nothing, Val(N + 3))
end


### compiled kernel objects

# a kernel object obtained from `@cuda launch=false` or `cufunction` is launched by
# calling it with host arguments, converting them along the way

function EnzymeCore.EnzymeRules.forward(config, ofn::EnzymeCore.Annotation{CUDACore.HostKernel{F,TT}},
                                        ::Type{Const{Nothing}},
                                        args::Vararg{EnzymeCore.Annotation, N};
                                        kwargs...) where {F, TT, N}
    forward_launch(config, ofn.val.f, (; kwargs...), (;), args...)
    return nothing
end

function EnzymeCore.EnzymeRules.augmented_primal(config, ofn::EnzymeCore.Annotation{CUDACore.HostKernel{F,TT}},
                                                 ::Type{Const{Nothing}},
                                                 args::Vararg{EnzymeCore.Annotation, N};
                                                 kwargs...) where {F, TT, N}
    # `overwritten(config)` covers `(kernel, args...)`, matching `(f, args...)`
    subtape = augmented_launch(config, ofn.val.f, Val(EnzymeRules.overwritten(config)),
                               (; kwargs...), (;), args...)
    return AugmentedReturn{Nothing,Nothing,CuArray}(nothing, nothing, subtape)
end

function EnzymeCore.EnzymeRules.reverse(config, ofn::EnzymeCore.Annotation{CUDACore.HostKernel{F,TT}},
                                        ::Type{Const{Nothing}}, subtape,
                                        args::Vararg{EnzymeCore.Annotation, N};
                                        kwargs...) where {F, TT, N}
    reverse_launch(config, ofn.val.f, Val(EnzymeRules.overwritten(config)), subtape,
                   (; kwargs...), (;), args...)
    return ntuple(_ -> nothing, Val(N))
end


### kernel calls

# `KernelCall`, `kernel_compile` and `kernel_launch` split a launch in steps, so neither
# rule above sees it. Constructing the call converts the arguments with the same
# bookkeeping as `@cuda`, so give it a rule that keeps Enzyme out of that, and whose shadow
# is the call converted from the shadows of the host arguments.
#
# The launch rule recovers the activity of each argument from the call and its shadow.
# An argument that refers to memory, like an array or a device array, is constant when it
# is its own shadow, as Enzyme marks constant memory with runtime activity. Any other
# argument is plain data, like a scalar, and has its tangent in the shadow, which is zero
# when it is constant. A shadow call built some other way has to follow the same
# conventions.

refers_to_memory(::Type{T}) where {T} =
    !isbitstype(T) || T <: Union{Ptr, Core.LLVMPtr, CuPtr} || any(refers_to_memory, fieldtypes(T))

passed_by_value(x) = !refers_to_memory(typeof(x))

@inline constant_shadow(x) = passed_by_value(x) ? EnzymeCore.make_zero(x) : x

# the shadow of a mixed-activity value, like a call holding a scalar in reverse mode, is
# boxed in a `Ref`. as for `cudaconvert`, the kernel launch differentiates the memory such a
# value refers to, not its active fields.
@inline unboxed_shadow(config, x::Union{MixedDuplicated, BatchMixedDuplicated}, i) =
    shadow_lane(config, x, i)[]
@inline unboxed_shadow(config, x, i) = shadow_lane(config, x, i)

@inline shadow_argument(config, arg::Union{Const, Active}, i) = constant_shadow(arg.val)
@inline shadow_argument(config, arg, i) = unboxed_shadow(config, arg, i)

@inline function shadow_call(config, call::C, f, args, i; kwargs...) where {C}
    shadow_args = map(arg -> shadow_argument(config, arg, i), args)
    return CUDACore.KernelCall(f.val, shadow_args...; kwargs...)::C
end

function EnzymeCore.EnzymeRules.forward(config, ofn::Const{<:Type{CUDACore.KernelCall}},
                                        ::Type{RT}, f::EnzymeCore.Annotation,
                                        args::Vararg{EnzymeCore.Annotation, N};
                                        kwargs...) where {RT, N}
    call = ofn.val(f.val, map(arg -> arg.val, args)...; kwargs...)
    forward_return(config, () -> call, i -> shadow_call(config, call, f, args, i; kwargs...))
end

function EnzymeCore.EnzymeRules.augmented_primal(config, ofn::Const{<:Type{CUDACore.KernelCall}},
                                                 ::Type{RT}, f::EnzymeCore.Annotation,
                                                 args::Vararg{EnzymeCore.Annotation, N};
                                                 kwargs...) where {RT, N}
    call = ofn.val(f.val, map(arg -> arg.val, args)...; kwargs...)
    augmented_return(config, RT, () -> call,
                     i -> shadow_call(config, call, f, args, i; kwargs...))
end

function EnzymeCore.EnzymeRules.reverse(config, ofn::Const{<:Type{CUDACore.KernelCall}},
                                        ::Type{RT}, tape, f::EnzymeCore.Annotation,
                                        args::Vararg{EnzymeCore.Annotation, N};
                                        kwargs...) where {RT, N}
    # like the kernel launch rules, return no adjoint for the arguments: in reverse mode,
    # gradients only flow through the memory the arguments refer to
    return (nothing, map(arg -> arg isa Active ? EnzymeCore.make_zero(arg.val) : nothing, args)...)
end

# the annotated host arguments of a call, recovered from the call and its shadow. in reverse
# mode, an argument passed by value is constant, as the kernel rules do not return adjoints
# for arguments.
@inline function call_arguments(config, call::EnzymeCore.Annotation{<:CUDACore.KernelCall{B,F,A}},
                                ::Val{forward}) where {B,F,A,forward}
    ntuple(Val(fieldcount(A))) do j
        Base.@_inline_meta
        primal = call.val.source.arguments[j]
        call isa Const && return Const(primal)
        width = EnzymeRules.width(config)
        shadows = ntuple(i -> unboxed_shadow(config, call, i).source.arguments[j], Val(width))
        constant = if passed_by_value(primal)
            !forward
        else
            all(shadow -> shadow === primal, shadows)
        end
        if constant
            Const(primal)
        elseif width == 1
            Duplicated(primal, shadows[1])
        else
            BatchDuplicated(primal, shadows)
        end
    end
end

# `overwritten(config)` covers `(kernel_launch, kernel, call)`, whereas the meta-kernels
# differentiate `f(args...)` with the callable and arguments of the call. like the
# `HostKernel` rules, which pass on what Enzyme reports for each host argument, take what it
# reports for the call for each of them.
@inline function call_overwritten(config, ::Val{N}) where {N}
    ow = EnzymeRules.overwritten(config)[3]
    return ntuple(_ -> ow, Val(N + 1))
end

# The meta-kernels are compiled for the host callable and arguments of the call, with the
# default compiler options, like those of the `HostKernel` rules. `kernel_launch` launches the
# callable of the kernel, and converts the arguments of the call to the signature the kernel
# was compiled for, so reject a call that does not match the kernel. As the meta-kernels
# convert the host arguments again, they see host state that changed after the call was
# constructed, like a `Ref` that was assigned to in between.
function check_call(kernel::CUDACore.HostKernel{F,TT}, call::CUDACore.KernelCall) where {F,TT}
    if call.f !== kernel.f || CUDACore.argument_types(call.arguments) != TT
        throw(ArgumentError("Enzyme cannot differentiate the launch of a kernel with a call that it was not compiled for"))
    end
end

function EnzymeCore.EnzymeRules.forward(config, ofn::Const{typeof(CUDACore.kernel_launch)},
                                        ::Type{RT}, kernel::EnzymeCore.Annotation{<:CUDACore.HostKernel},
                                        call::EnzymeCore.Annotation{<:CUDACore.KernelCall};
                                        kwargs...) where {RT}
    check_call(kernel.val, call.val)
    forward_launch(config, call.val.source.f, (; kwargs...), (;),
                   call_arguments(config, call, Val(true))...)
    return forward_return(config, () -> nothing, _ -> nothing)
end

function EnzymeCore.EnzymeRules.augmented_primal(config, ofn::Const{typeof(CUDACore.kernel_launch)},
                                                 ::Type{RT}, kernel::EnzymeCore.Annotation{<:CUDACore.HostKernel},
                                                 call::EnzymeCore.Annotation{<:CUDACore.KernelCall{B,F,A}};
                                                 kwargs...) where {RT, B, F, A}
    check_call(kernel.val, call.val)
    subtape = augmented_launch(config, call.val.source.f,
                               Val(call_overwritten(config, Val(fieldcount(A)))),
                               (; kwargs...), (;), call_arguments(config, call, Val(false))...)
    return augmented_return(config, RT, () -> nothing, _ -> nothing, subtape)
end

function EnzymeCore.EnzymeRules.reverse(config, ofn::Const{typeof(CUDACore.kernel_launch)},
                                        ::Type{RT}, subtape,
                                        kernel::EnzymeCore.Annotation{<:CUDACore.HostKernel},
                                        call::EnzymeCore.Annotation{<:CUDACore.KernelCall{B,F,A}};
                                        kwargs...) where {RT, B, F, A}
    reverse_launch(config, call.val.source.f, Val(call_overwritten(config, Val(fieldcount(A)))),
                   subtape, (; kwargs...), (;), call_arguments(config, call, Val(false))...)
    return (nothing, nothing)
end

function EnzymeCore.EnzymeRules.augmented_primal(config, ofn::Const{<:Type{CT}}, ::Type{RT}, uval::EnzymeCore.Annotation{UndefInitializer}, args...) where {CT <: CuArray, RT}
    primargs = map(arg -> arg.val, args)
    augmented_return(config, RT, () -> ofn.val(uval.val, primargs...)::CT,
                     i -> zeroed_shadow(CT, ofn.val, uval, primargs))
end

function EnzymeCore.EnzymeRules.reverse(config, ofn::Const{<:Type{CT}}, ::Type{RT}, tape, A::EnzymeCore.Annotation{UndefInitializer}, args::Vararg{EnzymeCore.Annotation, N}) where {CT <: CuArray, RT, N}
    ntuple(Val(N+1)) do i
          Base.@_inline_meta
          nothing
    end
end

function EnzymeCore.EnzymeRules.augmented_primal(config, ofn::Const{<:Type{CT}}, ::Type{RT}, uval::EnzymeCore.Annotation{DR}, args...; kwargs...) where {CT <: CuArray, DR <: CUDACore.DataRef, RT}
    primargs = map(arg -> arg.val, args)
    augmented_return(config, RT, () -> ofn.val(uval.val, primargs...; kwargs...),
                     i -> ofn.val(shadow_lane(config, uval, i), primargs...; kwargs...))
end

function EnzymeCore.EnzymeRules.reverse(config, ofn::Const{<:Type{CT}}, ::Type{RT}, tape, A::EnzymeCore.Annotation{DR}, args::Vararg{EnzymeCore.Annotation, N}; kwargs...) where {CT <: CuArray, DR <: CUDACore.DataRef, RT, N}
    ntuple(Val(N+1)) do i
          Base.@_inline_meta
          nothing
    end
end

### reference boxes

# `CuRefValue{T}()` allocates its buffer through `pool_alloc`, which also updates the
# global allocation statistics using atomic operations on `Float64` fields that Enzyme
# cannot differentiate. Allocating a box has no derivative of its own, but the box may later
# hold an active value, so we cannot mark the constructor inactive: give it a zero-initialized
# shadow box instead, like the `CuArray(undef, ...)` constructor rules above.

function zero_curef!(ref::CUDACore.CuRefValue)
    GC.@preserve ref CUDACore.memset(convert(CuPtr{UInt8}, ref.buf), 0x00, sizeof(ref.buf))
    return ref
end

zeroed_curef(::Type{CT}) where {CT <: CUDACore.CuRefValue} = zero_curef!(CT())

function EnzymeCore.EnzymeRules.forward(config, ofn::Const{<:Type{CT}}, ::Type{RT}) where {CT <: CUDACore.CuRefValue, RT}
    forward_return(config, () -> ofn.val(), _ -> zeroed_curef(CT))
end

function EnzymeCore.EnzymeRules.augmented_primal(config, ofn::Const{<:Type{CT}}, ::Type{RT}) where {CT <: CUDACore.CuRefValue, RT}
    augmented_return(config, RT, () -> ofn.val(), _ -> zeroed_curef(CT))
end

function EnzymeCore.EnzymeRules.reverse(config, ofn::Const{<:Type{CT}}, ::Type{RT}, tape) where {CT <: CUDACore.CuRefValue, RT}
    return ()
end

# Enzyme loses the shadow when taking the device address of a buffer (which also takes
# stream ownership of it), so return the address of the shadow buffer explicitly. Copies
# from and to that address are then differentiated by the `unsafe_copyto!` rules in
# Enzyme.jl, e.g. when reading or writing a `CuRefValue`.

managed_shadow_ptr(config, ::Type{P}, managed::Const, i) where {P} = convert(P, managed.val)
managed_shadow_ptr(config, ::Type{P}, managed, i) where {P} =
    convert(P, shadow_lane(config, managed, i))

function EnzymeCore.EnzymeRules.forward(config, ofn::Const{typeof(Base.convert)}, ::Type{RT},
                                        ::Const{<:Type{P}}, managed::EnzymeCore.Annotation{<:CUDACore.Managed}) where {RT, P <: CuPtr}
    forward_return(config, () -> convert(P, managed.val),
                   i -> managed_shadow_ptr(config, P, managed, i))
end

function EnzymeCore.EnzymeRules.augmented_primal(config, ofn::Const{typeof(Base.convert)}, ::Type{RT},
                                                 ::Const{<:Type{P}}, managed::EnzymeCore.Annotation{<:CUDACore.Managed}) where {RT, P <: CuPtr}
    augmented_return(config, RT, () -> convert(P, managed.val),
                     i -> managed_shadow_ptr(config, P, managed, i))
end

function EnzymeCore.EnzymeRules.reverse(config, ofn::Const{typeof(Base.convert)}, ::Type{RT}, tape,
                                        ::Const{<:Type{P}}, managed::EnzymeCore.Annotation{<:CUDACore.Managed}) where {RT, P <: CuPtr}
    return (nothing, nothing)
end

function EnzymeCore.EnzymeRules.noalias(::Type{CT}, ::UndefInitializer, args...) where {CT <: CuArray}
    return nothing
end


end # module

