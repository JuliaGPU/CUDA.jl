# Module-related types and auxiliary functions

export CuModule, CuModuleFile

include(joinpath("module", "jit.jl"))

function checked_cuModuleLoadDataEx(_module, image, numOptions, options, optionValues)
    # XXX: cuModuleLoadData is sensitive to memory pressure, and can segfault when
    #      running close to OOM on CUDA 11.2 / driver 460 (NVIDIA bug #3284677).
    #
    #      this happens often when using the stream-ordered memory allocator, because
    #      the reserve of available memory we try to maintain is often not actually
    #      available, but cached by the allocator. by configuring the allocator with a
    #      release threshold, we have it actually free up that memory, but that requires
    #      synchronizing all streams to make sure pending frees are actually executed.
    #
    #      that would invalidate graphs that are being captured, so `releasing` skips it
    #      then. like reclaiming memory, this makes captures that start meanwhile fail, as
    #      waiting for the GPU could deadlock if a kernel depends on the capturing task.
    #      (not checking the task's stream, as a task that only loads code shouldn't need
    #      one: creating it can wait for running kernels too)
    releasing(wait_for_device; blocking=true)

    # FIXME: maybe all CUDA API calls need to run under retry_reclaim?
    #        that would require a redesign of the memory pool,
    #        so maybe do so when we replace it with CUDA 11.2's pool.
    res = retry_reclaim(isequal(ERROR_OUT_OF_MEMORY)) do
        status = unchecked_cuModuleLoadDataEx(_module, image, numOptions, options, optionValues)
        if status == ERROR_OUT_OF_MEMORY
            # OOM is self-explanatory, whether retried here or returned below.
            discard_driver_log()
        end
        status
    end
    if res != SUCCESS
        throw(CuError(res, driver_log()))
    end

    return
end

# whether a module that can print using CUDA's `printf` has been loaded, in which case
# synchronizing has to flush its output (see `synchronize_completed`). never reset, as output
# can outlive the module. modules that aren't loaded or wrapped as a `CuModule`, e.g. by a
# library, aren't covered: their output may only appear at the next launch or blocking
# synchronization.
const printf_loaded = Threads.Atomic{Bool}(false)

# the symbol table of a CUBIN, which is what kernels are compiled to, names the functions that
# print. PTX names them in its text as well. other images aren't inspected (FATBINs can be
# compressed), but assumed to print.
function can_print(image::AbstractVector{UInt8})
    contains(needle) = findfirst(codeunits(needle), image) !== nothing
    is_cubin = length(image) >= 4 && view(image, 1:4) == codeunits("\x7fELF")
    is_fatbin = length(image) >= 4 && view(image, 1:4) == b"\x50\xed\x55\xba"
    is_ptx = !is_cubin && !is_fatbin && contains(".version ") && contains(".target ")
    return (!is_cubin && !is_ptx) || contains("vprintf") || contains("__assertfail")
end
can_print(image::AbstractString) = can_print(codeunits(image))
can_print(@nospecialize(image)) = true

"""
    CuModule(data, options::Dict{CUjit_option,Any})
    CuModuleFile(path, options::Dict{CUjit_option,Any})

Create a CUDA module from a data, or a file containing data. The data may be PTX code, a
CUBIN, or a FATBIN.

The `options` is an optional dictionary of JIT options and their respective value.
"""
mutable struct CuModule
    handle::CUmodule
    ctx::CuContext

    # whether CUDA.jl unloads the module (see `unsafe_wrap`)
    const owned::Bool

    CuModule(data) = CuModule(data, CUjit_option[], Ptr{Cvoid}[], isdebug())
    function CuModule(data, options::Dict{CUjit_option,Any})
        # leave out the options that are set below
        debug = isdebug()
        internal = [JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE_BYTES]
        debug && push!(internal, JIT_INFO_LOG_BUFFER, JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                                 JIT_LOG_VERBOSE)
        options = filter(((opt, _),) -> !(opt in internal), options)
        GC.@preserve options CuModule(data, encode(options)..., debug)
    end

    # (separate from encoding the options, which takes dynamic calls that can't be trimmed)
    function CuModule(data, optionKeys::Vector{CUjit_option}, optionVals::Vector{Ptr{Cvoid}},
                      debug::Bool)
        handle_ref = Ref{CUmodule}()

        printf_loaded[] || !can_print(data) || (printf_loaded[] = true)

        error_log = Vector{UInt8}(undef, 1024*1024)
        error_log[1] = 0
        push!(optionKeys, JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE_BYTES)
        push!(optionVals, pointer(error_log), Ptr{Cvoid}(sizeof(error_log)))
        info_log = UInt8[0]
        if debug
            resize!(info_log, 1024*1024)
            push!(optionKeys, JIT_INFO_LOG_BUFFER, JIT_INFO_LOG_BUFFER_SIZE_BYTES,
                              JIT_LOG_VERBOSE)
            push!(optionVals, pointer(info_log), Ptr{Cvoid}(sizeof(info_log)), Ptr{Cvoid}(1))
        end

        try
            GC.@preserve data error_log info_log begin
                checked_cuModuleLoadDataEx(handle_ref, pointer(data),
                                           length(optionKeys),
                                           optionKeys, optionVals)
            end
        catch err
            if isa(err, CuError) && err.code in (ERROR_NO_BINARY_FOR_GPU,
                                                 ERROR_INVALID_IMAGE,
                                                 ERROR_INVALID_PTX)
                log = GC.@preserve error_log unsafe_string(pointer(error_log))
                # the JIT log is only populated when compiling or linking; if the driver
                # rejected the image outright, the CuError (and its driver log) is all we have
                isempty(log) && rethrow()
                error(log)
            else
                rethrow()
            end
        end

        log = GC.@preserve info_log unsafe_string(pointer(info_log))
        if !isempty(log)
            @debug """JIT info log:
                      $log""" _group=:CUDA
        end

        ctx = current_context()
        obj = new(handle_ref[], ctx, true)
        # unloading a module waits for running kernels to finish
        resource_finalizer(unsafe_unload!, obj; ctx)
        return obj
    end

    global function Base.unsafe_wrap(::Type{CuModule}, handle::CUmodule; ctx::CuContext,
                                     own::Bool=false)
        printf_loaded[] = true  # can't tell
        obj = new(handle, ctx, own)
        own && resource_finalizer(unsafe_unload!, obj; ctx)
        return obj
    end
end

"""
    unsafe_wrap(CuModule, handle::CUmodule; ctx::CuContext, own=false)

Wrap a module that was loaded outside of CUDA.jl, in context `ctx`. With `own=true`, CUDA.jl
takes ownership of the module and unloads it when the returned object is garbage
collected; that is not possible for modules that belong to a library or to the CUDA
runtime. Otherwise, the handle needs to remain valid for as long as the returned object,
or a function obtained from it, is used.
"""
unsafe_wrap(::Type{CuModule}, ::CUmodule)

function unsafe_unload!(mod::CuModule)
    mod.owned || throw(ArgumentError("Cannot unload a module that CUDA.jl doesn't own"))
    context!(mod.ctx) do
        cuModuleUnload(mod)
    end
end

Base.unsafe_convert(::Type{CUmodule}, mod::CuModule) = mod.handle

Base.:(==)(a::CuModule, b::CuModule) = a.handle == b.handle
Base.hash(mod::CuModule, h::UInt) = hash(mod.handle, h)

CuModuleFile(path) = CuModule(read(path, String))

include(joinpath("module", "function.jl"))
include(joinpath("module", "global.jl"))
include(joinpath("module", "linker.jl"))
