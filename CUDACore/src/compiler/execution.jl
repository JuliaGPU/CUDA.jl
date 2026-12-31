# Native execution support

export @cuda, cudaconvert, cufunction, dynamic_cufunction, nextwarp, prevwarp
@public maxthreads, registers, memory, version, KernelAdaptor
@public AbstractBackend, LLVMBackend, DefaultBackend
@public kernel_convert, kernel_compile, kernel_launch
@public KernelCall, rebind
@public with_managed
@public kernel_pipeline
@public AbstractKernel, HostKernel, DeviceKernel


## backend dispatch

"""
    AbstractBackend

Abstract supertype for `@cuda` backend dispatch. The default backend is
[`LLVMBackend`](@ref), which compiles SIMT/PTX kernels via
[`cufunction`](@ref). Other backends (e.g. Tile IR via cuTile.jl) register
a subtype and define methods for [`kernel_convert`](@ref) and
[`kernel_compile`](@ref); `@cuda backend=...` then routes through them.

`@cuda backend=...` accepts either an `AbstractBackend` instance or a
module that defines `DefaultBackend()` returning one (e.g.
`@cuda backend=cuTile ...` resolves to `cuTile.DefaultBackend()`).
"""
abstract type AbstractBackend end

"""
    LLVMBackend()

Default `@cuda` backend. Compiles SIMT/PTX kernels via [`cufunction`](@ref)
and converts arguments via [`cudaconvert`](@ref).
"""
struct LLVMBackend <: AbstractBackend end

"""
    DefaultBackend()

Returns the default `@cuda` backend for this module ([`LLVMBackend`](@ref)).
This makes `@cuda backend=CUDA ...` (or `backend=CUDACore`) resolve to
[`LLVMBackend`](@ref), mirroring the convention used by other backend
packages (e.g. `@cuda backend=cuTile ...` resolves to `cuTile.DefaultBackend()`).
"""
DefaultBackend() = LLVMBackend()

"""
    kernel_convert(backend, x)

Convert a host-side launch argument to its kernel-side form. The default
implementation for [`LLVMBackend`](@ref) forwards to [`cudaconvert`](@ref);
other backends override to produce backend-specific argument types.
"""
kernel_convert(::LLVMBackend, x) = cudaconvert(x)
kernel_convert(::LLVMBackend, x, managed::Vector{Managed}) = cudaconvert(x, managed)
kernel_convert(backend::AbstractBackend, x, ::Vector{Managed}) = kernel_convert(backend, x)

"""
    kernel_compile(backend, f, tt::Type{<:Tuple}; kwargs...) -> AbstractKernel

Compile a function for the given backend. Returns an [`AbstractKernel`](@ref)
callable as `kernel(args...; launch_kwargs...)` to launch on the GPU. The
default implementation for [`LLVMBackend`](@ref) is [`cufunction`](@ref).
"""
kernel_compile(::LLVMBackend, f::F, tt::TT=Tuple{}; kwargs...) where {F,TT} =
    cufunction(f, tt; kwargs...)


## kernel calls

"""
    KernelCall

A description of a kernel call, for launching a kernel right after inspecting it, e.g., to
determine how many threads to use. It contains a backend-specific converted function and
arguments, together with the source objects that own them.

Don't keep calls to launch them later, or again: the converted arguments point to the memory
that arrays had when the call was created, and resizing or freeing an array before the launch
makes the kernel access memory that may belong to another array by then. A call is also tied to
the device, context, and task that were current when it was created, and keeps its host arguments
alive. Instead, keep the kernel, which you can also get from `@cuda launch=false`, and call it
with the host arguments. That converts them for each launch.

The calls that `@cuda` creates for launching a kernel only live for the duration of
the launch, so hooks that convert or compile them must not retain them (or the
`KernelAdaptor` used for converting them).
"""
struct KernelCall{B,F,A,S}
    backend::B
    f::F
    arguments::A
    source::S
    managed::Vector{Managed}

    KernelCall{B,F,A,S}(backend::B, f::F, arguments::A, source::S,
                        managed::Vector{Managed}) where {B,F,A,S} =
        new(backend, f, arguments, source, managed)
end

@inline kernel_call(backend::B, f::F, arguments::A, source::S,
                    managed::Vector{Managed}) where {B,F,A,S} =
    KernelCall{B,F,A,S}(backend, f, arguments, source, managed)

@inline function kernel_call(backend::B, f::F, args::A,
                             managed::Vector{Managed}=Managed[]) where {B,F,A<:Tuple}
    roots = (f=f, arguments=args)
    GC.@preserve roots begin
        kernel_f = kernel_convert(backend, f, managed)
        f_range = 1:length(managed)
        arguments, argument_ranges = kernel_convert_arguments(backend, args, managed)
        managed_ranges = (f=f_range, arguments=argument_ranges)
        source = (f=roots.f, arguments=roots.arguments, managed=managed_ranges)
        kernel_call(backend, kernel_f, arguments, source, managed)
    end
end

# convert the arguments, returning them along with the range of `managed` that each one
# added. not inlined, so that kernels taking the same arguments share this code.
@noinline @generated function kernel_convert_arguments(backend, args::A,
                                                       managed::Vector{Managed}) where {A<:Tuple}
    converted = [gensym(:converted) for _ in 1:fieldcount(A)]
    ranges = [gensym(:managed_range) for _ in 1:fieldcount(A)]
    conversions = Any[]
    for i in 1:fieldcount(A)
        push!(conversions, quote
            start = length(managed) + 1
            $(converted[i]) = kernel_convert(backend, args[$i], managed)
            $(ranges[i]) = start:length(managed)
        end)
    end
    quote
        $(conversions...)
        return ($(converted...),), ($(ranges...),)
    end
end

# forwards the arguments as a tuple, see `launch_tuple(::CuFunction, ...)`
"""
    KernelCall(f, args...; backend=LLVMBackend())

Convert `f` and `args` once and retain the host objects that own the converted
values. Use [`kernel_compile`](@ref) to compile the call and
[`kernel_launch`](@ref) to launch the resulting kernel without converting the
arguments again.
"""
@inline KernelCall(f, args::Vararg{Any,N}) where {N} = kernel_call(f, args)
@inline Core.kwcall(kwargs::NamedTuple{(:backend,)}, ::Type{KernelCall}, f,
                    args::Vararg{Any,N}) where {N} =
    kernel_call(f, args, kwargs.backend)

@inline function kernel_call(f, args::Tuple, backend=LLVMBackend())
    backend = backend isa AbstractBackend ? backend : backend.DefaultBackend()
    kernel_call(backend, f, args)
end

"""
    kernel_compile(call::KernelCall; compiler_kwargs...) -> AbstractKernel

Compile a call for its backend. A call may be compiled more than once
with different compiler options.
"""
@inline function kernel_compile(call::KernelCall; kwargs...)
    tt = argument_types(call.arguments)
    kernel_compile(call.backend, call.f, tt; kwargs...)
end

# `Tuple{map(Core.Typeof, args)...}`, without mapping or splatting
@inline @generated function argument_types(args::Tuple)
    :(Tuple{$((:(Core.Typeof(args[$i])) for i in 1:fieldcount(args))...)})
end

# (the kernel also keeps the host function, to be called with other arguments later)
@inline function kernel_compile(call::KernelCall{LLVMBackend}; kwargs...)
    tt = argument_types(call.arguments)
    with_source(kernel_compile(call.backend, call.f, tt; kwargs...), call.source.f)
end

"""
    rebind(call::KernelCall, value, i)

Return a call with host argument `i` rebound and converted for the same backend. The
new converted argument may have a different type; [`kernel_launch`](@ref) coerces arguments
to the compiled kernel signature.
"""
@inline rebind(call::KernelCall, value, i::Integer) = rebind_argument(call, value, Val(i))

@inline @generated function rebind_argument(call::KernelCall{B,F,A,S}, value,
                                            ::Val{I}) where {B,F,A,S,I}
    if !(1 <= I <= fieldcount(A))
        return :(throw(BoundsError(call, $I)))
    end

    host_arguments = Expr(:tuple, [i == I ? :value : :(@inbounds call.source.arguments[$i])
                                   for i in 1:fieldcount(A)]...)
    arguments = Expr(:tuple, [i == I ? :converted : :(@inbounds call.arguments[$i])
                              for i in 1:fieldcount(A)]...)
    managed_ranges = [gensym(:managed_range) for _ in 1:fieldcount(A)+1]
    append_managed = Any[
        quote
            start = 1
            append!(all_managed, @view call.managed[call.source.managed.f])
            $(managed_ranges[1]) = start:length(all_managed)
        end
    ]
    for i in 1:fieldcount(A)
        source = i == I ? :managed : :(@view call.managed[call.source.managed.arguments[$i]])
        push!(append_managed, quote
            start = length(all_managed) + 1
            append!(all_managed, $source)
            $(managed_ranges[i+1]) = start:length(all_managed)
        end)
    end
    quote
        managed = Managed[]
        GC.@preserve value begin
            converted = kernel_convert(call.backend, value, managed)
        end
        host_arguments = $host_arguments
        arguments = $arguments
        all_managed = Managed[]
        $(append_managed...)
        managed_ranges = (f=$(managed_ranges[1]), arguments=($(managed_ranges[2:end]...),))
        source = (f=call.source.f, arguments=host_arguments, managed=managed_ranges)
        kernel_call(call.backend, call.f, arguments, source, all_managed)
    end
end


# Keep the pipeline behind one function barrier for type-unstable argument tuples.
# Generated, to pass the arguments to `kernel_pipeline` without splatting them.
@inline @generated function compile_and_launch(backend, f::F, args::Tuple, ::Val{launch},
                                               kwargs::NamedTuple) where {F,launch}
    argexprs = [:(args[$i]) for i in 1:fieldcount(args)]
    quote
        launch_kwargs, compiler_kwargs = route_kwargs(kwargs, Val(launch))
        kernel_pipeline(backend, f, Val(launch), $(argexprs...);
                        launch_kwargs, compiler_kwargs...)
    end
end

# split the keyword arguments of a host-side `@cuda` launch into launch and compiler keyword
# arguments, validating them. for a `NamedTuple` this folds away at compile time. it isn't
# done when expanding the macro, as the names of splatted keyword arguments aren't known.
@inline function route_kwargs(kwargs::NamedTuple, ::Val{launch}) where {launch}
    options, launch_kwargs, compiler_kwargs =
        partition_kwargs(kwargs, MACRO_KWARGS, LAUNCH_KWARGS)
    isempty(options) ||
        throw(ArgumentError("@cuda keyword argument '$(first(keys(options)))' cannot be splatted"))
    if !launch && !isempty(launch_kwargs)
        throw(ArgumentError("@cuda with launch=false does not support launch-time keyword arguments; use them when calling the kernel"))
    end
    return launch_kwargs, compiler_kwargs
end

# forwards the arguments as a tuple, see `launch_tuple(::CuFunction, ...)`
"""
    kernel_pipeline(backend, f, Val(launch), args...; launch_kwargs=(;), compiler_kwargs...)

The pipeline behind `@cuda`: convert the host arguments once, compile the kernel for the
backend, and launch it with the `launch_kwargs` unless `launch` is `false`. Returns the
compiled [`AbstractKernel`](@ref).

It receives the host function and the un-converted host arguments as individual positional
arguments, before any conversion or managed-memory bookkeeping has happened. Packages
that need to intercept a launch as a whole, such as automatic-differentiation rules,
should hook this function rather than the conversion or launch steps below it.
"""
@inline kernel_pipeline(backend, f::F, launch::Val, args::Vararg{Any,N}) where {F,N} =
    kernel_pipeline_tuple(backend, f, launch, args)
@inline Core.kwcall(kwargs::NamedTuple, ::typeof(kernel_pipeline), backend, f::F, launch::Val,
                    args::Vararg{Any,N}) where {F,N} =
    kernel_pipeline_tuple(backend, f, launch, args; kwargs...)

@inline function kernel_pipeline_tuple(backend, f::F, ::Val{launch}, args::Tuple;
                                       launch_kwargs::NamedTuple=(;),
                                       compiler_kwargs...) where {F,launch}
    if launch && backend isa LLVMBackend
        # (the call doesn't outlive the launch, see `convert_and_launch`)
        tls, managed = take_managed_buffer!()
        call = kernel_call(backend, f, args, managed)
        kernel = kernel_compile(call; compiler_kwargs...)
        kernel_launch(kernel, call; launch_kwargs...)
        recycle_managed_buffer!(tls, managed)
        return kernel
    end
    call = kernel_call(backend, f, args)
    kernel = kernel_compile(call; compiler_kwargs...)
    if launch
        kernel_launch(kernel, call; launch_kwargs...)
    end
    return kernel
end


## high-level @cuda interface

const MACRO_KWARGS = (:dynamic, :launch, :backend)
const COMPILER_KWARGS = [:kernel, :name, :always_inline, :debug_level, :minthreads, :maxthreads, :blocks_per_sm, :maxregs, :fastmath, :arch, :cap, :ptx, :codegen, :rdc, :ptxas_flags]
const LAUNCH_KWARGS = (:cooperative, :dependent, :blocks, :threads, :clustersize, :shmem,
                       :stream)


"""
    @cuda [kwargs...] func(args...)

High-level interface for executing code on a GPU. The `@cuda` macro should prefix a call,
with `func` a callable function or object that should return nothing. It will be compiled to
a CUDA function upon first use, and to a certain extent arguments will be converted and
managed automatically using `cudaconvert`. Finally, a call to `cudacall` is
performed, scheduling a kernel launch on the current CUDA context.

A direct launch converts each argument once. Use [`KernelCall`](@ref),
[`kernel_compile`](@ref), and [`kernel_launch`](@ref) directly when compilation and launch
need to be separated by occupancy queries or other configuration work.

Several keyword arguments are supported that influence the behavior of `@cuda`.
- `launch`: whether to launch this kernel, defaults to `true`. If `false` the returned
  kernel object should be launched by calling it and passing arguments again. That later
  call converts the supplied host arguments independently.
- `dynamic`: use dynamic parallelism to launch device-side kernels, defaults to `false`.
- `backend`: which compiler backend to use, defaults to [`LLVMBackend`](@ref). Either an
  [`AbstractBackend`](@ref) instance or a module that defines `DefaultBackend()` (e.g.
  `backend=CUDA` resolves to `CUDA.DefaultBackend()`). Backend-specific compiler kwargs
  not recognized by `@cuda` itself are forwarded to [`kernel_compile`](@ref).
- arguments that influence kernel compilation: see [`cufunction`](@ref) and
  [`dynamic_cufunction`](@ref)
- arguments that influence kernel launch: see [`CUDACore.HostKernel`](@ref) and
  [`CUDACore.DeviceKernel`](@ref)

Compiler and launch keyword arguments can also be splatted from a `NamedTuple` (or any
other collection of keyword arguments), as in a function call:

```julia
config = (; threads=256, maxregs=32)
@cuda blocks=4 config... kernel(a)
```

As in a function call, a keyword argument can only be written out once, and when a splat
supplies one that also occurs elsewhere, the rightmost occurrence takes precedence. The
`launch`, `dynamic` and `backend` keyword arguments cannot be splatted, and splatting is not
supported with `dynamic=true`.
"""
macro cuda(ex...)
    p = parse_launch_macro(ex; name="@cuda", options=MACRO_KWARGS)

    # handle keyword arguments that influence the macro's behavior
    dynamic = get(p.options, :dynamic, false)
    isa(dynamic, Bool) || throw(ArgumentError("`dynamic` keyword argument to @cuda should be a constant value"))
    should_launch = get(p.options, :launch, true)
    isa(should_launch, Bool) || throw(ArgumentError("`launch` keyword argument to @cuda should be a constant value"))
    backend_expr = get(p.options, :backend, :($LLVMBackend()))

    # FIXME: macro hygiene wrt. escaping kwarg values (this broke with 1.5)
    #        we esc() the whole thing now, necessitating gensyms...
    @gensym f_var kernel_args kernel_tt kernel backend backend_raw
    if dynamic
        # FIXME: we could probably somehow support kwargs with constant values by either
        #        saving them in a global Dict here, or trying to pick them up from the Julia
        #        IR when processing the dynamic parallelism marker
        for kwarg in p.kwargs
            Meta.isexpr(kwarg, :(...)) &&
                error("@cuda dynamic parallelism does not support splatted keyword arguments")
            key = kwarg.args[1]
            key in COMPILER_KWARGS &&
                error("@cuda dynamic parallelism does not support compiler keyword arguments")
            key in LAUNCH_KWARGS ||
                error("@cuda dynamic parallelism does not support backend-specific compiler keyword arguments")
        end
        if !should_launch && !isempty(p.kwargs)
            error("@cuda with launch=false does not support launch-time keyword arguments; use them when calling the kernel")
        end

        # dynamic, device-side kernel launch
        code = quote
            # we're in kernel land already, so no need to cudaconvert arguments
            $kernel_args = ($(p.args...),)
            $kernel_tt = $argument_types($kernel_args)
            $kernel = $dynamic_cufunction($(p.callee), $kernel_tt)
            if $should_launch
                $launch_converted($kernel, $kernel_args; $(p.kwargs...))
            end
            $kernel
        end
    else
        # regular, host-side kernel launch. the keyword arguments are evaluated together,
        # as in a function call, and routed to the launch or the compiler at compile time.
        # backend-specific compiler keyword arguments are forwarded to `kernel_compile`;
        # the backend validates them.
        code = quote
            # Accept either an `AbstractBackend` instance or a module
            # providing `DefaultBackend()` (e.g. `backend=cuTile`).
            # Inference folds the branch away on concretely-typed inputs.
            $backend = let $backend_raw = $backend_expr
                $backend_raw isa $AbstractBackend ? $backend_raw : $backend_raw.DefaultBackend()
            end
            $f_var = $(p.callee)
            $kernel = $compile_and_launch($backend, $f_var, ($(p.args...),),
                                          $(Val(should_launch)), (; $(p.kwargs...)))
            $kernel
        end
    end

    # wrap everything in a let block so that temporary variables don't leak in the REPL
    return esc(quote
        let
            $(p.bindings)
            $code
        end
    end)
end


## host to device value conversion

struct KernelAdaptor
    managed::Vector{Managed}
end
KernelAdaptor() = KernelAdaptor(Managed[])

function Adapt.adapt_storage(to::KernelAdaptor, managed::Managed)
    push!(to.managed, managed)
    return managed
end

# the order in which to lock managed memory, which needs to be the same everywhere to avoid
# deadlocks. every memory has its own lock, and objects don't move, so its address will do.
lock_rank(memory::Managed) = UInt(pointer_from_objref(memory))

# managed memory sorted in locking order, with duplicates removed
locking_order(managed::AbstractVector{<:Managed}) = locking_order!(collect(managed))
function locking_order!(ordered::Vector{<:Managed})
    # (unlike the default algorithm, quicksort doesn't allocate. it isn't stable, but
    # memories only have the same rank as themselves)
    sort!(ordered; by=lock_rank, alg=QuickSort)
    n = 0
    prev = nothing
    for memory in ordered
        memory === prev && continue
        n += 1
        @inbounds ordered[n] = memory
        prev = memory
    end
    resize!(ordered, n)
    return ordered
end

"""
    with_managed(f, managed::AbstractVector{<:Managed}; stream=stream())

Submit an operation on `managed` memory to `stream` by calling `f`. The memory is made
ready for use on `stream`, and locked so that it can't move to another stream before the
operation has been submitted. Pointers to memory that are taken within `f` (e.g., by
converting an array) are assumed to be used by an operation on `stream` too, so they don't
wait for other streams that used the memory before.
"""
function with_managed(f::F, managed::AbstractVector{<:Managed};
                      stream::CuStream=stream()) where {F}
    with_ordered_managed(f, ordered_managed(managed); stream)
end

# (a single memory is trivially in locking order)
ordered_managed(managed::AbstractVector{<:Managed}) =
    length(managed) == 1 ? managed : locking_order(managed)

# like `with_managed`, but for memory that's already in locking order
function with_ordered_managed(f::F, ordered::Union{AbstractVector{<:Managed},
                                                   Tuple{Vararg{Managed}}};
                              stream::CuStream=stream()) where {F}
    acquired = acquire_managed(ordered, stream)
    try
        return f()
    finally
        release_managed(acquired)
    end
end

# (concretely typed, as `release_managed` is called out of line too)
struct AcquiredManaged{T}
    scope::Union{Nothing,CaptureScope}
    tls::TaskLocalState
    ordered::T
    stream::CuStream
    capturing::Bool
    old_stream::Union{Nothing,CuStream}
    old_capturing::Bool
end

# lock the managed memory, transfer its ownership to `stream`, and make `stream` the
# operation stream, returning what to pass to `release_managed`. kept out of line, as the
# kernel launch code that uses it is compiled for every kernel.
@noinline function acquire_managed(ordered, stream::CuStream)
    # taking ownership of the memory and using it is a single submission of a capture. this
    # doesn't use `capture_submission`, as a closure that launches the kernel would be
    # compiled for every kernel.
    scope = current_capture_scope()
    scope === nothing && return acquire_managed(ordered, stream, scope)
    enter_submission(scope, stream)
    try
        return acquire_managed(ordered, stream, scope)
    catch
        unlock(scope.lock)
        rethrow()
    end
end

function acquire_managed(ordered, stream::CuStream, scope::Union{Nothing,CaptureScope})
    tls = task_local_state!()
    state = active_state(tls)
    capturing = is_capturing(stream)
    foreach_managed(memory -> lock(memory.lock), ordered)
    try
        foreach_managed(ordered) do memory
            take_ownership!(memory; state, stream, capturing)
        end
    catch
        unlock_managed(ordered, stream, capturing)
        rethrow()
    end
    # pointers taken while the memory is acquired are used by an operation that CUDA.jl
    # submits to `stream` (see `convert(::Type{CuPtr}, ::Managed)`)
    old_stream, old_capturing = tls.operation_stream, tls.operation_capturing
    tls.operation_stream, tls.operation_capturing = stream, capturing
    return AcquiredManaged(scope, tls, ordered, stream, capturing, old_stream, old_capturing)
end

@noinline function release_managed(acquired::AcquiredManaged)
    (; scope, tls, ordered, stream, capturing, old_stream, old_capturing) = acquired
    try
        tls.operation_stream, tls.operation_capturing = old_stream, old_capturing
        unlock_managed(ordered, stream, capturing)
    finally
        scope === nothing || unlock(scope.lock)
    end
end

# memory is stamped with the epoch of its stream once the operation using it has been
# submitted, also when it throws, as it may have submitted work first (see `StreamOrder`).
# only memory that `take_ownership!` actually moved to `stream` is stamped, which captured
# operations don't do (they execute when the graph is launched, which stamps the memory).
function unlock_managed(ordered, stream::CuStream, capturing::Bool)
    if !capturing
        epoch = stream_epoch(stream)
        foreach_managed(memory -> restamp!(memory, stream, epoch), ordered)
    end
    foreach_managed(memory -> unlock(memory.lock), Iterators.reverse(ordered))
    return
end

# managed memory is usually collected in a vector with an abstract element type (e.g., the
# memory of a graph or of a kernel's arguments), so split on the kind of memory to avoid
# dispatching dynamically for every memory
@inline function foreach_managed(f::F, managed) where {F}
    for memory in managed
        f(memory::Union{Managed{DeviceMemory},Managed{UnifiedMemory},Managed{HostMemory}})
    end
end

restamp!(memory::Managed, stream::CuStream, epoch::UInt64) =
    (memory.stream == stream && (memory.epoch = epoch); return)

function managed_kernel_launch(backend, kernel, arguments, managed; kwargs...)
    # (tasks that are part of a capture always need to enter its scope)
    isempty(managed) && current_capture_scope() === nothing &&
        return kernel_launch(backend, kernel, arguments; kwargs...)
    target_stream = haskey(kwargs, :stream) ? kwargs[:stream] : stream()
    acquired = acquire_kernel_managed(managed, target_stream)
    try
        kernel_launch(backend, kernel, arguments; kwargs...)
    finally
        release_kernel_managed(acquired)
    end
end

# like `acquire_managed`, for the memory of a kernel's arguments in any order. it's ordered
# in a buffer from the task's pool, so that launching a kernel doesn't allocate.
@noinline function acquire_kernel_managed(managed::Vector{Managed}, stream::CuStream)
    _, ordered = take_managed_buffer!()
    acquire_managed(locking_order!(append!(ordered, managed)), stream)
end

@noinline function release_kernel_managed(acquired::AcquiredManaged{Vector{Managed}})
    release_managed(acquired)
    recycle_managed_buffer!(acquired.tls, acquired.ordered)
end

# take a vector to collect managed memory in from the task's pool. it is returned along
# with the task's state, for `recycle_managed_buffer!` to put it back once it isn't used
# anymore. a buffer that isn't put back, e.g., because the launch threw, is just collected.
@noinline function take_managed_buffer!()
    tls = task_local_state!()
    buffers = tls.managed_buffers
    buffer = isempty(buffers) ? Managed[] : pop!(buffers)::Vector{Managed}
    return tls, buffer
end

@noinline function recycle_managed_buffer!(tls::TaskLocalState, buffer::Vector{Managed})
    empty!(buffer)  # (not to keep the memory alive)
    buffers = tls.managed_buffers
    # the pool doesn't grow, so that putting a buffer back doesn't allocate. that would
    # run finalizers, which may launch kernels that use the pool while it's being updated.
    length(buffers) < MANAGED_BUFFERS && push!(buffers, buffer)
    return
end

# convert CUDA host pointers to device pointers
# TODO: use ordinary ptr?
Adapt.adapt_storage(to::KernelAdaptor, p::CuPtr{T}) where {T} =
    reinterpret(LLVMPtr{T,AS.Generic}, p)

# convert CUDA host arrays to device arrays
function Adapt.adapt_storage(to::KernelAdaptor, xs::DenseCuArray{T,N}) where {T,N}
  managed = check_capture(xs.data)[]
  push!(to.managed, managed)
  ptr = convert(CuPtr{T}, managed.mem) + xs.offset
  check_alignment(xs, ptr)
  CuDeviceArray{T,N,AS.Global}(reinterpret(LLVMPtr{T,AS.Global}, ptr), size(xs),
                               xs.maxsize - xs.offset)
end

# CPU arrays would otherwise only be rejected by the compiler, with an error that dumps the
# full argument type
Adapt.adapt_storage(::KernelAdaptor, xs::Array) =
    throw(ArgumentError("""cannot use a CPU array ($(typeof(xs))) in a CUDA kernel.
                           Convert it to a GPU array first, e.g. using `CuArray(x)`."""))

# kernels can write to `stdout` and `stderr` (see `CuDeviceIO`)
function Adapt.adapt_storage(::KernelAdaptor, io::IO)
    # (by identity: other IO objects, like an `IOContext` around `stdout`, can't be shipped.
    # when `stderr` is redirected to `stdout`, both become the device stdout.)
    io === stdout && return CuDeviceIO(STDOUT_HANDLE)
    io === stderr && return CuDeviceIO(STDERR_HANDLE)
    throw(ArgumentError("cannot use $(typeof(io)) in a CUDA kernel; kernels can only write to `stdout` and `stderr`"))
end

# Base.RefValue isn't GPU compatible, so provide a compatible alternative.
# Note that it isn't safe to use unified or heterogeneous memory to support a
# mutable Ref, because there's no guarantee that the memory would be kept alive
# long enough (especially with broadcast using ephemeral Refs for scalar args).
struct KernelRefValue{T} <: Ref{T}
    val::T
end
Base.getindex(r::KernelRefValue{T}) where T = r.val
Adapt.adapt_structure(to::KernelAdaptor, ref::Base.RefValue) =
    KernelRefValue(adapt(to, ref[]))

# broadcast sometimes passes a ref(type), resulting in a GPU-incompatible DataType box.
# avoid that by using a special kind of ref that knows about the boxed type.
struct CuRefType{T} <: Ref{DataType} end
Base.getindex(r::CuRefType{T}) where T = T
Adapt.adapt_structure(to::KernelAdaptor, r::Base.RefValue{<:Union{DataType,Type}}) =
    CuRefType{r[]}()

# case where type is the function being broadcasted
# (on Julia 1.14, the function type parameter is `Core.TypeEgal{T} <: Type{T}`)
Adapt.adapt_structure(to::KernelAdaptor,
                      bc::Broadcast.Broadcasted{Style, <:Any, <:Type{T}}) where {Style, T} =
    Broadcast.Broadcasted{Style}((x...) -> T(x...), adapt(to, bc.args), bc.axes)

# functions that capture a type, e.g., `Base.Fix1(convert, T)` as used by LinearAlgebra,
# which isn't a valid kernel argument either
Adapt.adapt_structure(to::KernelAdaptor, f::Base.Fix1{<:Any, <:Type{T}}) where {T} =
    let g = adapt(to, f.f); (x...) -> g(T, x...) end
Adapt.adapt_structure(to::KernelAdaptor, f::Base.Fix2{<:Any, <:Type{T}}) where {T} =
    let g = adapt(to, f.f); (x...) -> g(x..., T) end

"""
    cudaconvert(x)

This function is called for every argument to be passed to a kernel, allowing it to be
converted to a GPU-friendly format. By default, the function does nothing and returns the
input object `x` as-is.

Do not add methods to this function, but instead extend the underlying Adapt.jl package and
register methods for the the `CUDA.KernelAdaptor` type.
"""
cudaconvert(arg, managed::Vector{Managed}=Managed[]) = adapt(KernelAdaptor(managed), arg)


## abstract kernel functionality

abstract type AbstractKernel{F,TT} end

# FIXME: there doesn't seem to be a way to access the documentation for the call-syntax,
#        so attach it to the type -- https://github.com/JuliaDocs/Documenter.jl/issues/558

"""
    (::HostKernel)(args...; kwargs...)
    (::DeviceKernel)(args...; kwargs...)

Low-level interface to call a compiled kernel. A `HostKernel` converts the supplied host
arguments before launching; a `DeviceKernel` accepts GPU-compatible arguments directly. To
reuse values already converted by [`KernelCall`](@ref), call
[`kernel_launch`](@ref) instead.

A `HostKernel` is callable on the host, and a `DeviceKernel` is callable on the
device (created by `@cuda` with `dynamic=true`).

The following keyword arguments are supported:
- `threads` (default: `1`): Number of threads per block, or a 1-, 2- or 3-tuple of dimensions
  (e.g. `threads=(32, 32)` for a 2D block of 32×32 threads).
  Use [`threadIdx()`](@ref) and [`blockDim()`](@ref) to query from within the kernel.
- `blocks` (default: `1`): Number of thread blocks to launch, or a 1-, 2- or 3-tuple of
  dimensions (e.g. `blocks=(2, 4, 2)` for a 3D grid of blocks).
  Use [`blockIdx()`](@ref) and [`gridDim()`](@ref) to query from within the kernel.
- `clustersize` (default: `1`): Number of thread blocks to launch as a cooperative cluster,
  or a 1-, 2- or 3-tuple of dimensions (e.g. `clustersize=(2, 2, 2)` for a 3D grid).
  Use [`clusterIdx()`](@ref) and [`clusterDim()`](@ref) to query from within the kernel.
  Only supported on compute capability 9.0 and above. If `clustersize=1`, no clusters are launched.
- `shmem`(default: `0`): Amount of dynamic shared memory in bytes to allocate per thread block;
  used by [`CuDynamicSharedArray`](@ref).
- `stream` (default: [`stream()`](@ref)): [`CuStream`](@ref) to launch the kernel on.
- `cooperative` (default: `false`): whether to launch a cooperative kernel that supports
  grid synchronization (see [`CG.this_grid`](@ref) and [`CG.sync`](@ref)).
  Note that this requires care wrt. the number of blocks launched.
- `dependent` (default: `false`): whether this kernel is programmatically dependent on the
  preceding kernel in the same stream. This can enable overlap between the two kernels on
  devices with compute capability 9.0 or higher; see
  [`trigger_programmatic_launch_completion`](@ref) and
  [`grid_dependency_synchronize`](@ref).
"""
AbstractKernel

function Base.show(io::IO, k::AbstractKernel{F,TT}) where {F,TT}
    T = typeof(k)
    print(io, "$(parentmodule(T)).$(nameof(T))($(k.f))")
end
function Base.show(io::IO, ::MIME"text/plain", k::AbstractKernel{F,TT}) where {F,TT}
    T = typeof(k)
    print(io, "$(parentmodule(T)).$(nameof(T)) for $(k.f)($(join(TT.parameters, ", ")))")
end

"""
    kernel_launch(kernel::AbstractKernel, call::KernelCall; launch_kwargs...)

Launch a compiled kernel with converted arguments. The call retains the host roots for
the duration of the backend launch. Converted values are coerced to the kernel's compiled
signature at the calling boundary.

A [`HostKernel`](@ref) can also be launched with another call than the one it was compiled
for. The launch then uses the values that the function of `call` captures, which has to be
of the same type.
"""
@inline @generated function kernel_launch(kernel::AbstractKernel,
                                          call::KernelCall{B,F,A,S}; kwargs...) where {B,F,A,S}
    root_vars = [gensym(:root) for _ in 1:fieldcount(A)+1]
    assignments = Any[:($(root_vars[1]) = call.source.f)]
    append!(assignments,
            [:($(root_vars[i+1]) = @inbounds call.source.arguments[$i])
             for i in 1:fieldcount(A)])
    launch = :(managed_kernel_launch(call.backend, with_function(kernel, call.f),
                                     call.arguments, call.managed; kwargs...))
    preserve = Expr(:gc_preserve, launch, root_vars...)
    Expr(:block, assignments..., preserve)
end

@inline kernel_launch(::AbstractBackend, kernel, arguments::Tuple; kwargs...) =
    kernel(arguments...; kwargs...)

@inline @generated function launch_converted(kernel::AbstractKernel{F,TT},
                                              args::A; call_kwargs...) where {F,TT,A<:Tuple}
    sig = Tuple{F, TT.parameters...}    # Base.signature_type with a function type

    # determine argument expressions
    argexprs = [:(kernel.f)]
    for i in 1:length(A.parameters)
        push!(argexprs, :(args[$i]))
    end

    # filter out arguments that shouldn't be passed
    predicate = dt -> isghosttype(dt) || Core.Compiler.isconstType(dt)
    to_pass = map(!predicate, sig.parameters)
    call_t =                  Type[x[1] for x in zip(sig.parameters,  to_pass) if x[2]]
    call_args = Union{Expr,Symbol}[x[1] for x in zip(argexprs,        to_pass) if x[2]]

    # add the kernel state, passing an instance with a unique seed
    pushfirst!(call_t, KernelState)
    pushfirst!(call_args, :(KernelState(kernel.state.exception_info, kernel.state.hostcall,
                                        kernel.state.exception_sites, make_seed(kernel))))

    # finalize types
    call_tt = Base.to_tuple_type(call_t)

    launch = :(cudacall_tuple(kernel.fun, $call_tt, ($(call_args...),); call_kwargs...))
    kernel <: HostKernel || return launch

    # kernels may take some arguments as a pointer to a copy in device memory. the spill
    # plan identifies those by their position in `sig`, so map that to their parameter
    # (and its size, to check the plan against).
    slots = Tuple{Int,Int}[]
    slot = 1    # (the kernel state)
    for passed in to_pass
        if passed
            slot += 1
            T = call_t[slot]
            push!(slots, (slot, isbitstype(T) ? sizeof(T) : -1))
        else
            push!(slots, (0, -1))
        end
    end
    slots = Tuple(slots)
    quote
        plan = kernel.param_spill
        if plan === nothing
            $launch
        else
            cudacall_spilled(kernel.fun, $call_tt, ($(call_args...),), plan, $slots;
                             call_kwargs...)
        end
    end
end


## arguments passed through device memory
#
# arguments that don't fit in the parameter space of a kernel launch are passed as a pointer
# to a copy in device memory (see `GPUCompiler.ParamSpillPlan`). every launch uploads its
# own copy: the kernel assumes it is immutable for the duration of the launch, so it can't
# be reused or modified while the kernel runs.

# like `cudacall_tuple`, converting and packing the arguments the same way
function cudacall_spilled(f::CuFunction, types::Type, args::Tuple,
                          plan::GPUCompiler.ParamSpillPlan, slots::Tuple; kwargs...)
    convert_arguments(types, args) do converted
        pack_arguments(converted) do kernelParams
            GC.@preserve kernelParams begin
                params = Base.unsafe_convert(Ptr{Ptr{Cvoid}}, kernelParams)
                launch_spilled(f, params, length(args), plan, slots; kwargs...)
            end
        end
    end
end

# launch `f` with the packed parameters `params`, after replacing the spilled ones with a
# pointer to a copy in device memory. kept out of line and not specialized, as this doesn't
# depend on the argument types.
@noinline function launch_spilled(f::CuFunction, params::Ptr{Ptr{Cvoid}}, nparams::Int,
                                  plan::GPUCompiler.ParamSpillPlan,
                                  @nospecialize(slots::Tuple{Vararg{Tuple{Int,Int}}});
                                  stream::CuStream=stream(), kwargs...)
    # lay out the copies in a single allocation
    offsets = Vector{Int}(undef, length(plan.spilled))
    nbytes = 0
    for (i, param) in enumerate(plan.spilled)
        slot, size = slots[param.position]
        size == param.size || error("Kernel parameter $slot takes $size bytes, " *
                                    "but its spill plan expects $(param.size) bytes")
        nbytes = cld(nbytes, param.align) * param.align
        offsets[i] = nbytes
        nbytes += param.size
    end
    host = Vector{UInt8}(undef, nbytes)
    GC.@preserve host for (i, param) in enumerate(plan.spilled)
        src = convert(Ptr{UInt8}, unsafe_load(params, slots[param.position][1]))
        unsafe_copyto!(pointer(host, offsets[i] + 1), src, param.size)
    end

    # a graph that CUDA.jl captures keeps the copy alive, and copies a snapshot of the host
    # memory to it whenever the graph is launched (see `stage_host_memory`)
    capturing = is_capturing(stream)
    if capturing && current_capture(stream) === nothing
        throw(CaptureError("cannot launch a kernel that takes arguments through memory while capturing a graph using the driver API"))
    end

    check_owned(stream)
    buf = pool_alloc(DeviceMemory, nbytes, (; active_state()..., stream))
    try
        base = convert(CuPtr{UInt8}, buf.mem)
        # (allocations are aligned to at least 256 bytes)
        for (i, param) in enumerate(plan.spilled)
            UInt(base + offsets[i]) % param.align == 0 ||
                error("Cannot align an argument to $(param.align) bytes")
        end
        pointers = Vector{Ptr{Cvoid}}(undef, nparams)
        unsafe_copyto!(pointer(pointers), params, nparams)
        copies = Vector{CuPtr{Cvoid}}(undef, length(plan.spilled))
        for (i, param) in enumerate(plan.spilled)
            copies[i] = base + offsets[i]
            pointers[slots[param.position][1]] = pointer(copies, i)
        end
        # (the closure only captures what is inferred: not `slots`, nor the reassigned `nbytes`)
        with_ordered_managed((buf,); stream) do
            # (the driver stages pageable memory before the copy returns, as the copy of
            # an `Array` to a `CuArray` relies on, so `host` doesn't need to outlive this)
            GC.@preserve host unsafe_copyto!(base, pointer(host), length(host); stream, async=true)
            GC.@preserve pointers copies begin
                launch_packed(f, pointer(pointers); stream, kwargs...)
            end
        end
    finally
        pool_free(buf)
    end
    return
end


## host-side kernels

struct HostKernel{F,TT,S} <: AbstractKernel{F,TT}
    f::F
    # the function that `f` was converted from. launches convert it again, like their
    # arguments, to acquire the memory of the arrays it captures. it also keeps them alive.
    # `nothing` for a kernel that `cufunction` compiled from an already converted function.
    source::S
    fun::CuFunction
    state::KernelState
    # the arguments the kernel takes as a pointer to a copy in device memory, if any
    param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan}
end
HostKernel{F,TT}(f, fun::CuFunction, state::KernelState, param_spill=nothing) where {F,TT} =
    HostKernel{F,TT,Nothing}(f, nothing, fun, state, param_spill)

@inline with_source(k::HostKernel{F,TT}, source::S) where {F,TT,S} =
    HostKernel{F,TT,S}(k.f, source, k.fun, k.state, k.param_spill)

# the kernel to launch for a call with the converted function `f`, which may capture other
# values than the function the kernel was compiled for. kernels of other back-ends launch
# the function they were compiled for, as does calling a kernel that has no `source`.
@inline with_function(kernel::AbstractKernel, f) = kernel
@inline function with_function(k::HostKernel{F,TT,S}, f) where {F,TT,S}
    S === Nothing && f === nothing && return k
    f isa F || throw_function_mismatch(F, typeof(f))
    return HostKernel{F,TT,S}(f, k.source, k.fun, k.state, k.param_spill)
end
@noinline throw_function_mismatch(expected, got) =
    throw(ArgumentError("cannot launch a kernel compiled for a $expected with a call to a $got"))

@doc (@doc AbstractKernel) HostKernel

# convert the arguments and launch a kernel. the call doesn't outlive the launch, so it can
# collect its managed memory in a buffer from the task's pool. (only for kernels of the
# LLVM back-end, as other back-ends may retain the call, e.g., when compiling it.)
@inline function convert_and_launch(kernel::HostKernel, f::F, args::Tuple;
                                    kwargs...) where {F}
    tls, managed = take_managed_buffer!()
    kernel_launch(kernel, kernel_call(LLVMBackend(), f, args, managed); kwargs...)
    recycle_managed_buffer!(tls, managed)
    return
end

# forwards the arguments as a tuple, see `launch_tuple(::CuFunction, ...)`
@inline (kernel::HostKernel)(args::Vararg{Any,N}) where {N} =
    convert_and_launch(kernel, kernel.source, args)
@inline Core.kwcall(kwargs::NamedTuple, kernel::HostKernel, args::Vararg{Any,N}) where {N} =
    convert_and_launch(kernel, kernel.source, args; kwargs...)

@inline kernel_launch(::LLVMBackend, kernel::HostKernel, arguments::Tuple; kwargs...) =
    launch_converted(kernel, arguments; kwargs...)

"""
    version(k::HostKernel)

Queries the PTX and SM versions a kernel was compiled for.
Returns a named tuple.
"""
function version(k::HostKernel)
    attr = attributes(k.fun)
    binary_ver = VersionNumber(divrem(attr[FUNC_ATTRIBUTE_BINARY_VERSION],10)...)
    ptx_ver = VersionNumber(divrem(attr[FUNC_ATTRIBUTE_PTX_VERSION],10)...)
    return (ptx=ptx_ver, binary=binary_ver)
end

"""
    memory(k::HostKernel)

Queries the local, shared and constant memory usage of a compiled kernel in bytes.
Returns a named tuple.
"""
function memory(k::HostKernel)
    attr = attributes(k.fun)
    local_mem = attr[FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES]
    shared_mem = attr[FUNC_ATTRIBUTE_SHARED_SIZE_BYTES]
    constant_mem = attr[FUNC_ATTRIBUTE_CONST_SIZE_BYTES]
    return (:local=>local_mem, shared=shared_mem, constant=constant_mem)
end

"""
    registers(k::HostKernel)

Queries the register usage of a kernel.
"""
function registers(k::HostKernel)
    attr = attributes(k.fun)
    return attr[FUNC_ATTRIBUTE_NUM_REGS]
end

"""
    maxthreads(k::HostKernel)

Queries the maximum amount of threads a kernel can use in a single block.
"""
function maxthreads(k::HostKernel)
    attr = attributes(k.fun)
    return attr[FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK]
end


## host-side API

const cufunction_lock = ReentrantLock()

"""
    cufunction(f, tt=Tuple{}; kwargs...)

Low-level interface to compile a function invocation for the currently-active GPU, returning
a callable kernel object. For a higher-level interface, use [`@cuda`](@ref).

The following keyword arguments are supported:
- `minthreads`: the required number of threads in a thread block
- `maxthreads`: the maximum number of threads in a thread block
- `blocks_per_sm`: a minimum number of thread blocks to be scheduled on a single
  multiprocessor
- `maxregs`: the maximum number of registers to be allocated to a single thread (only
  supported on LLVM 4.0+)
- `name`: override the name that the kernel will have in the generated code
- `always_inline`: inline all function calls in the kernel
- `debug_level`: the debug level to compile the kernel at, defaulting to the session's
  `-g` level. At `0`, the `KernelException` that reports an exception only names the
  thread that threw it, `1` also identifies the exception and emits line number
  information, and `2` also gives a device-side stack trace and emits full debug info
  (like `nvcc -G`).
- `fastmath`: use less precise square roots and math functions, and flush denormals
- `arch` and `ptx`: override the GPU architecture (matching nvcc/ptxas `-arch`) and the
  PTX ISA version to compile for. `arch` accepts either an [`SMVersion`](@ref) via the
  `sm"..."` string macro (e.g. `arch=sm"103a"` for architecture-accelerated codegen on
  CC 10.3, or `arch=sm"100f"` for family-portable Blackwell codegen) or a `VersionNumber`
  (e.g. `arch=v"10.3"`, treated as baseline / forward-compatible). The old kwarg name
  `cap=` is accepted as a deprecated alias.
- `codegen`: the code generator turning LLVM IR into PTX, either `:nvptx` (LLVM's NVPTX
  back-end) or `:nvvm` (NVIDIA's libNVVM, which requires CUDA 13.5). Defaults to the
  `codegen` preference, or `:nvptx`. `:nvvm` does not support `ptx`, as it always targets
  the newest PTX ISA.
- `rdc`: compile the kernel as relocatable device code (like `nvcc -rdc=true`) and link it
  with `nvlink`. Functions that are not inlined can then get their own register
  allocation instead of sharing the kernel's. This can avoid spills in a register-heavy
  callee, at the cost of saving registers around each call, but the kernel's register
  count can also increase, which can reduce occupancy. Defaults to `false`.
- `ptxas_flags`: extra command-line flags for `ptxas`, as a `Cmd` (e.g.
  ``ptxas_flags=`--warn-on-spills` ``) or a vector of strings. Defaults to the
  `ptxas_flags` preference, or no flags. Meant for experimenting: flags that conflict
  with the ones CUDA.jl passes itself are not supported.

The output of this function is automatically cached, i.e. you can simply call `cufunction`
in a hot path without degrading performance. New code will be generated automatically, when
when function changes, or when different types or keyword arguments are provided.
"""
function cufunction(f::F, tt::TT=Tuple{}; kwargs...) where {F,TT}
    kw = values(kwargs)
    # (the cache keeps the keywords as its key, so it can't hold on to a mutable flag vector)
    if haskey(kw, :ptxas_flags)
        kw = merge(kw, (; ptxas_flags=ptxas_flags_tuple(kw.ptxas_flags)))
    end
    linked = GPUCompiler.cached_lookup(KernelLinker(F, tt, kw), LinkedKernel, F, tt,
                                       (context(), kw))
    return HostKernel{F,tt}(f, linked.fun, linked.state, linked.param_spill)
end

# a kernel loaded in a context, as `cufunction` caches it
struct LinkedKernel
    fun::CuFunction
    state::KernelState
    param_spill::Union{Nothing,GPUCompiler.ParamSpillPlan}
end

# what `cufunction` calls when the kernel isn't cached: a callable struct rather than a
# closure, whose type would depend on the kernel's, compiling it (and the inlined
# `methodinstance`) again for every kernel.
struct KernelLinker{K}
    ft::Type
    tt::Type
    kw::K
end
(l::KernelLinker)() = cufunction_link(methodinstance(l.ft, l.tt); l.kw...)

# the parts of `cufunction` that don't depend on the type of the function, kept separate so
# that they are compiled once rather than for every kernel
function cufunction_link(source::Core.MethodInstance; kwargs...)
    cuda = active_state()
    config = compiler_config(cuda.device; kwargs...)::CUDACompilerConfig
    # Target selection may retain a PTX-compatible target for reflection, but
    # executing a kernel requires a cubin that loads on this device.
    sm = config.params.sm
    cubin_compatible(sm, capability(cuda.device)) ||
        error("Cannot execute code compiled for $(cpu_name(sm)) on $(cuda.device): " *
              "the cubin would not load on compute capability " *
              "$(capability(cuda.device)). Use a CUDA toolkit that supports " *
              "this device, or select a compatible target with `arch=`.")
    job = CompilerJob(source, config)

    Base.@lock cufunction_lock begin
        # look up (or generate) the compilation artifacts for this function
        res = compile_or_lookup(job)::CUDACompilerResults

        # resolve the `CuFunction` and its state for the active context. these are
        # session-local, so they live in the results struct's linear cache rather than being
        # persisted; the scan is almost always over a single entry (one `===` comparison).
        ctx = cuda.context
        for (cached_ctx, fun, state) in res.kernels
            cached_ctx === ctx && return LinkedKernel(fun, state, res.param_spill)
        end
        linked = link_results(load_image(res.image::Vector{UInt8}), res,
                              res.hostcall_targets)
        # don't cache session-local handles while generating output: the results struct
        # is serialized into the package image along with its CodeInstance, and the
        # handles would come back dangling.
        if ccall(:jl_generating_output, Cint, ()) != 1
            push!(res.kernels, (ctx, linked.fun, linked.state))
        end
        return linked
    end
end

# link a kernel from a loaded image, and set up its state. `res` is a `CUDACompilerResults`,
# or a `PrebuiltKernel`, which can't have hostcalls.
function link_results(mod::CuModule, res, hostcall_targets)
    fun = link_kernel(mod, res.entry::String, res.relocations)
    record_link!()
    exception_info, exception_sites = create_exceptions!(fun.mod, res.exception_sites)
    hostcall = hostcall_targets === nothing ? null_hostcall_client :
                                              hostcall_link!(fun, hostcall_targets)
    state = KernelState(exception_info, hostcall, exception_sites, UInt32(0))
    return LinkedKernel(fun, state, res.param_spill)
end

# task-local RNG for kernel launch seeds, so that launching a kernel does not
# perturb the user-visible `rand()` stream
launch_rng() = get!(Random.Xoshiro, task_local_storage(),
                    :CUDACore_launch_rng)::Random.Xoshiro

make_seed(::HostKernel) = launch_seed()
@noinline launch_seed() = rand(launch_rng(), UInt32)


## device-side kernels

struct DeviceKernel{F,TT} <: AbstractKernel{F,TT}
    f::F
    fun::CuDeviceFunction
    state::KernelState
end

@doc (@doc AbstractKernel) DeviceKernel

# forwards the arguments as a tuple, see `launch_tuple(::CuFunction, ...)`
@inline (kernel::DeviceKernel)(args::Vararg{Any,N}) where {N} =
    launch_converted(kernel, args)
@inline Core.kwcall(kwargs::NamedTuple, kernel::DeviceKernel, args::Vararg{Any,N}) where {N} =
    launch_converted(kernel, args; kwargs...)


## device-side API

"""
    dynamic_cufunction(f, tt=Tuple{})

Low-level interface to compile a function invocation for the currently-active GPU, returning
a callable kernel object. Device-side equivalent of [`CUDACore.cufunction`](@ref).

No keyword arguments are supported.
"""
@inline function dynamic_cufunction(f::F, tt::Type=Tuple{}) where {F <: Function}
    fptr = GPUCompiler.deferred_codegen(Val(F), Val(tt))
    fun = CuDeviceFunction(fptr)
    DeviceKernel{F,tt}(f, fun, kernel_state())
end

# re-use the parent kernel's seed to avoid need for the RNG
make_seed(::DeviceKernel) = kernel_state().random_seed


## other

"""
    nextwarp(dev, threads)
    prevwarp(dev, threads)

Returns the next or previous nearest number of threads that is a multiple of the warp size
of a device `dev`. This is a common requirement when using intra-warp communication.
"""
function nextwarp(dev::CuDevice, threads::Integer)
    ws = warpsize(dev)
    return threads + (ws - threads % ws) % ws
end

@doc (@doc nextwarp) function prevwarp(dev::CuDevice, threads::Integer)
    ws = warpsize(dev)
    return threads - Base.rem(threads, ws)
end
