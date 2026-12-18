# Hostcall: host-side service
#
# The device-side protocol lives in `device/intrinsics/hostcall.jl`. This file provides the
# memory area that backs it (one per context, created when the first kernel that calls host
# functions is linked), the registry of host functions that kernels call, and the server: a
# single foreign thread that services the areas of all contexts. Being independent of
# Julia's scheduler, it keeps servicing calls while the thread that launched the kernel is
# blocked in a CUDA call.
#
# Blocking calls are handled on the server thread. Asynchronous calls are only queued there,
# and handled on a Julia task, or by the next synchronization.

@public HostcallException


## area

mutable struct HostcallArea
    const ctx::CuContext
    const dev::CuDevice
    const nports::Int
    const mem::HostMemory               # doorbell, mailboxes, headers and packets
    const base::Ptr{UInt8}
    const layout::@NamedTuple{doorbell::Int, inbox::Int, outbox::Int, header::Int,
                              packet::Int, total::Int}
    const state::DeviceMemory           # the client descriptor, followed by the port locks
    const client::HostcallClientPtr

    # sweep state, only accessed by the server thread
    const shadow::Vector{UInt32}        # the inbox words we last wrote
    const outbox::Vector{UInt32}        # view of the pinned outbox array
    const abandoned::Vector{Bool}       # ports whose call we gave up on (see `service_port!`)
    cursor::Int                         # sweeps resume after the last serviced port
end

const HOSTCALL_SWEEP_CHUNK = 64
const HOSTCALL_MAX_PORTS = 16384        # also LLVM libc RPC's protocol maximum

# enough ports for every resident warp, so that a warp never has to wait for another warp to
# release a port (GPUs have no forward-progress guarantee)
function hostcall_ports(dev::CuDevice)
    sms = attribute(dev, DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    warps = attribute(dev, DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR) ÷ 32
    ports = clamp(sms * warps, HOSTCALL_SWEEP_CHUNK, HOSTCALL_MAX_PORTS)
    return cld(ports, HOSTCALL_SWEEP_CHUNK) * HOSTCALL_SWEEP_CHUNK
end

function HostcallArea(ctx::CuContext)
    dev = device(ctx)
    context!(ctx) do
        nports = hostcall_ports(dev)
        layout = hostcall_packet_layout(nports)
        mem = alloc(HostMemory, layout.total, MEMHOSTALLOC_DEVICEMAP | MEMHOSTALLOC_PORTABLE)
        base = convert(Ptr{UInt8}, mem)
        # the protocol assumes a unified address space: the same pointer on both sides
        UInt(base) == UInt(convert(CuPtr{UInt8}, mem)) ||
            error("Hostcalls require unified addressing")
        ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), base, 0, layout.total)

        nlocks = cld(nports, 32)
        lock_offset = cld(sizeof(HostcallClient), 4) * 4
        state = alloc(DeviceMemory, lock_offset + 4 * nlocks)
        state_ptr = convert(CuPtr{UInt8}, state)
        dp(off, T) = reinterpret(LLVMPtr{T,AS.Global}, base + off)
        client = HostcallClient(nports, dp(layout.doorbell, UInt32), dp(layout.inbox, UInt32),
                                dp(layout.outbox, UInt32), dp(layout.header, HostcallHeader),
                                dp(layout.packet, UInt8),
                                reinterpret(LLVMPtr{UInt32,AS.Global}, state_ptr + lock_offset))
        # initialize the device memory on a stream of our own, and wait for it: kernels on
        # other streams don't wait for the legacy stream, and may run before this completes
        s = CuStream(; flags=STREAM_NON_BLOCKING)
        client_ref = Ref(client)
        GC.@preserve client_ref begin
            cuMemcpyHtoDAsync_v2(state_ptr, client_ref, sizeof(HostcallClient), s)
            cuMemsetD32Async(state_ptr + lock_offset, 0, nlocks, s)
            cuStreamSynchronize(s)
        end
        unsafe_destroy!(s)

        shadow = Base.zeros(UInt32, nports)
        outbox = unsafe_wrap(Array, convert(Ptr{UInt32}, base + layout.outbox), nports)
        HostcallArea(ctx, dev, nports, mem, base, layout, state,
                     reinterpret(HostcallClientPtr, state_ptr), shadow, outbox,
                     Base.zeros(Bool, nports), 0)
    end
end

doorbell_ptr(a::HostcallArea) = convert(Ptr{UInt32}, a.base + a.layout.doorbell)
inbox_ptr(a::HostcallArea, i) = convert(Ptr{UInt32}, a.base + a.layout.inbox) + 4i
outbox_ptr(a::HostcallArea, i) = convert(Ptr{UInt32}, a.base + a.layout.outbox) + 4i
header_ptr(a::HostcallArea, i) =
    convert(Ptr{HostcallHeader}, a.base + a.layout.header) + sizeof(HostcallHeader) * i
packet_ptr(a::HostcallArea, i, lane) =
    a.base + a.layout.packet + (i * HOSTCALL_LANES + lane) * HOSTCALL_PACKET_SIZE

mailbox_load(p::Ptr{UInt32}) = Core.Intrinsics.atomic_pointerref(p, :acquire)
mailbox_store!(p::Ptr{UInt32}, v::UInt32) = Core.Intrinsics.atomic_pointerset(p, v, :release)

# all areas, as an immutable snapshot that the server thread can read without locking
mutable struct HostcallAreas
    Base.@atomic list::Vector{HostcallArea}
end
const hostcall_areas = HostcallAreas(HostcallArea[])
const hostcall_areas_lock = ReentrantLock()

# the area of the context, created (and the server started) on first use
function hostcall_area(ctx::CuContext)
    @lock hostcall_areas_lock begin
        areas = Base.@atomic hostcall_areas.list
        i = findfirst(a -> a.ctx == ctx, areas)
        i === nothing || return areas[i]
        # (the first kernel that calls host functions may be linked while capturing a graph)
        area = relaxed_capture_mode(() -> HostcallArea(ctx))
        hostcall_server_start()
        Base.@atomic hostcall_areas.list = [areas..., area]
        return area
    end
end

# set up the hostcalls of a function that was just linked: register the host functions it
# calls, and return the client the kernel finds its area through
function hostcall_link!(fun::CuFunction, targets::Vector{Type})
    fun.hostcall = true
    # don't start the server thread in a process that generates a package image: the kernel
    # can't be launched there (see `hostcall_launch`)
    ccall(:jl_generating_output, Cint, ()) != 0 && return null_hostcall_client
    register_hostcall_targets!(targets)
    return hostcall_area(fun.mod.ctx).client
end

# forget the area of a context that is about to be destroyed. like other uses of the
# context, its kernels must have finished, and nothing (hostcall handlers included) may
# submit new work to it.
function hostcall_forget!(ctx::CuContext)
    srv = hostcall_server[]
    srv === nothing && return
    any(a -> a.ctx == ctx, Base.@atomic hostcall_areas.list) || return
    # handlers would have to wait for themselves
    (on_hostcall_server() || hostcall_handler_lock.locked_by === current_task()) &&
        error("Cannot destroy a context with kernels that make hostcalls from a hostcall handler")
    area = nothing
    while area === nothing
        # let the kernels that may still make calls finish while they're serviced (without
        # holding the handler lock, as they may wait for asynchronous handlers)
        context!(unchecked_cuCtxSynchronize, ctx)
        # handle the calls those kernels queued, while the context is still alive; or, once
        # there are none, stop servicing the context (holding the handler lock, so that no
        # handler queues anything in the meantime)
        area = @lock hostcall_handler_lock begin
            pending = @lock hostcall_queue_lock any(item -> item[1].ctx == ctx,
                                                    hostcall_queue[])
            if pending
                handle_queued_hostcalls_locked(hostcall_queued[])
                nothing
            else
                @lock hostcall_areas_lock begin
                    areas = Base.@atomic hostcall_areas.list
                    i = findfirst(a -> a.ctx == ctx, areas)
                    # (another task may have forgotten it in the meantime)
                    i === nothing && return
                    Base.@atomic hostcall_areas.list = deleteat!(copy(areas), i)
                    areas[i]
                end
            end
        end
    end
    # don't free memory that the server may be looking at
    wait_for_passes(srv)
    context!(ctx) do
        # a failure (e.g., a sticky error from one of its kernels) shouldn't keep us from
        # freeing the rest; destroying the context reclaims what's left
        for mem in (area.state, area.mem)
            try
                free(mem)
            catch
            end
        end
    end
    return
end


## target registry

# a host function that kernels call, and how its arguments and result are encoded
struct HostcallTarget
    f::Any
    RT::Type            # return type (`Nothing` for calls without a reply)
    AT::Type            # payload tuple type; includes `f` when it is not a singleton
    stored::Bool        # whether `f` is stored here, rather than included in the payload
end

# targets keyed by the address of their rooted key type `Tuple{F,RT,AT}`: the word the
# kernel's relocated literal holds. an immutable snapshot is swapped on registration, so the
# server thread reads it without locking.
mutable struct HostcallTargets
    Base.@atomic table::Dict{UInt64,HostcallTarget}
end
const hostcall_targets = HostcallTargets(Dict{UInt64,HostcallTarget}())
const hostcall_targets_lock = ReentrantLock()

# The relocation resolver permanently roots and canonicalizes the key type, and returns its
# address. This matches the word in the image whether codegen baked the literal directly or
# `link_kernel` re-resolved a cached image's relocation.
hostcall_target_word(@nospecialize(K::Type)) =
    UInt64(GPUCompiler.resolve_relocation_target(GPUCompiler.JuliaValueRef(K)))

function register_hostcall_targets!(keys::Vector{Type})
    for K in keys
        id = hostcall_target_word(K)
        haskey(Base.@atomic(hostcall_targets.table), id) && continue
        F, RT, AT = K.parameters
        stored = Base.issingletontype(F)
        target = HostcallTarget(stored ? F.instance : nothing, RT, AT, stored)

        # compile the handler here: the server thread shouldn't have to
        sig = Tuple{(stored ? (F, AT.parameters...) : AT.parameters)...}
        Base.isdispatchtuple(sig) && precompile(sig)

        @lock hostcall_targets_lock begin
            table = Base.@atomic hostcall_targets.table
            if !haskey(table, id)
                table = copy(table)
                table[id] = target
                Base.@atomic hostcall_targets.table = table
            end
        end
    end
    return
end

hostcall_target(id::UInt64) = get(Base.@atomic(hostcall_targets.table), id, nothing)


## errors

"""
    HostcallException

Thrown by `synchronize()` when a host function called from a kernel threw, or when a call
could not be serviced. A device thread that made a blocking call has been stopped. The
original error and backtrace are available in the `error` and `backtrace` fields.
"""
struct HostcallException <: Exception
    target::Any
    error::Any
    backtrace::Any
    device::Union{Nothing,CuDevice}
end

function Base.showerror(io::IO, err::HostcallException)
    print(io, "HostcallException: error while servicing a hostcall to ", err.target)
    err.device === nothing || print(io, " on device ", name(err.device))
    print(io, ":\n")
    showerror(io, err.error)
    if err.backtrace !== nothing
        println(io)
        Base.show_backtrace(io, err.backtrace)
    end
end

# errors to throw at the next synchronization
const hostcall_errors = HostcallException[]
const hostcall_errors_lock = Threads.SpinLock()
const hostcall_errors_pending = Threads.Atomic{Int}(0)

function record_hostcall_exception!(dev::Union{Nothing,CuDevice}, target, err, bt=nothing)
    @lock hostcall_errors_lock begin
        push!(hostcall_errors, HostcallException(target, err, bt, dev))
        Threads.atomic_add!(hostcall_errors_pending, 1)
    end
    return
end

function check_hostcall_exceptions()
    hostcall_errors_pending[] == 0 && return
    err = @lock hostcall_errors_lock begin
        isempty(hostcall_errors) && return
        Threads.atomic_sub!(hostcall_errors_pending, 1)
        popfirst!(hostcall_errors)
    end
    throw(err)
end


## asynchronous calls

# Asynchronous calls are queued by the server, in the order they were serviced, and handled
# on a Julia task. Unlike blocking handlers, these may therefore do I/O, take locks or
# synchronize. A thread's next call waits until its previous one has been queued, so each
# thread's calls are handled in the order it made them.
const HostcallQueue = Vector{Tuple{HostcallArea,HostcallTarget,Any}}   # area, target, payload
const hostcall_queue = Ref(HostcallQueue())
const hostcall_queue_lock = Threads.SpinLock()     # also taken by the server thread
const hostcall_queued = Threads.Atomic{Int}(0)     # calls queued so far
const hostcall_handled = Threads.Atomic{Int}(0)    # calls handled so far

# held while handling queued calls, so that a synchronization waits for a call that the
# handler task is in the middle of
const hostcall_handler_lock = ReentrantLock()

# wakes up the task that handles queued calls (`uv_async_send` is safe to call from the
# foreign server thread)
const hostcall_queue_cond = Ref{Union{Nothing,Base.AsyncCondition}}(nothing)

# the server only copies the payload: unpacking it involves code specific to the target
function queue_hostcall!(area::HostcallArea, target::HostcallTarget, @nospecialize(payload))
    @lock hostcall_queue_lock push!(hostcall_queue[], (area, target, payload))
    Threads.atomic_add!(hostcall_queued, 1)
    return
end

# handle the calls that were queued before this, in order
function handle_queued_hostcalls()
    queued = hostcall_queued[]
    hostcall_handled[] >= queued && return
    # a handler that synchronizes can't wait for itself, or for the calls queued after it
    hostcall_handler_lock.locked_by === current_task() && return
    @lock hostcall_handler_lock handle_queued_hostcalls_locked(queued)
    return
end

# handle the calls queued before the `queued`th, with the handler lock held
function handle_queued_hostcalls_locked(queued::Int)
    # handlers may switch contexts, which also resets the task's stream; restore both, like
    # `context!(f, ctx)` does
    state = task_local_state()
    caller_ctx = state === nothing ? nothing : state.context
    caller_devidx = state === nothing ? 0 : deviceid(state.device) + 1
    caller_stream = state === nothing ? nothing : state.streams[caller_devidx]
    try
        while hostcall_handled[] < queued
            # the calls queued before this (as they're handled in order, these come first)
            batch = @lock hostcall_queue_lock begin
                q = hostcall_queue[]
                n = min(length(q), queued - hostcall_handled[])
                if n == length(q)
                    hostcall_queue[] = HostcallQueue()
                    q
                else
                    batch = q[1:n]
                    deleteat!(q, 1:n)
                    batch
                end
            end
            # in the latest world, like `invokelatest`
            Base.invokelatest(handle_hostcalls, batch)
        end
    finally
        if caller_ctx !== nothing
            state.context == caller_ctx || context!(caller_ctx)
            state.streams[caller_devidx] = caller_stream
        end
    end
    return
end

function handle_hostcalls(batch::HostcallQueue)
    lo = 1
    while lo <= length(batch)
        # the calls of one area
        area = batch[lo][1]
        hi = lo
        while hi < length(batch) && batch[hi + 1][1] === area
            hi += 1
        end
        try
            handle_hostcalls(batch, lo, hi)
        catch err
            # (the context was destroyed)
            record_hostcall_exception!(area.dev, :queue, err, catch_backtrace())
        finally
            Threads.atomic_add!(hostcall_handled, hi - lo + 1)
        end
        lo = hi + 1
    end
    return
end

function handle_hostcalls(batch::HostcallQueue, lo::Int, hi::Int)
    ctx = batch[lo][1].ctx
    # (outside of the loop's exception handler: an invalid context fails the whole group)
    context!(ctx)
    state = task_local_state()::TaskLocalState
    for i in lo:hi
        area, target, payload = batch[i]
        f = target.stored ? target.f : payload[1]
        args = target.stored ? payload : Base.tail(payload)
        try
            # (a previous handler may have switched contexts)
            state.context == ctx || context!(ctx)
            f(args...)
        catch err
            record_hostcall_exception!(area.dev, f, err, catch_backtrace())
        end
    end
    return
end


## servicing a port

# the server's view of a call in progress on a port: the server owns the buffer whenever the
# outbox differs from the inbox it last wrote
mutable struct HostPort
    area::HostcallArea
    index::Int
    out::UInt32         # last observed outbox value
    in::UInt32          # last written inbox value (bit 0 is the ownership bit)
end

# give the buffer to the device (optionally with data written to the packets) and report a
# status; the next device flip makes it ours again
function hport_flip!(p::HostPort, status::UInt32=HOSTCALL_STATUS_OK)
    p.in = p.out | (status << 1)
    @inbounds p.area.shadow[p.index + 1] = p.in
    mailbox_store!(inbox_ptr(p.area, p.index), p.in)
    return
end

# whether the server owns the buffer of the port
hport_owned(p::HostPort) =
    (mailbox_load(outbox_ptr(p.area, p.index)) & UInt32(1)) != (p.in & UInt32(1))

# wait for the device to flip its outbox after we handed the buffer back. the device is
# waiting for us when this is called, so this should be quick; time out in case the kernel
# died (see `service_port!` for how the call is then ended).
function hport_wait!(p::HostPort; timeout=10.0)
    t0 = time()
    while true
        out = mailbox_load(outbox_ptr(p.area, p.index))
        if out != (p.in & UInt32(1))
            p.out = out
            return
        end
        ccall(:jl_cpu_pause, Cvoid, ())
        ccall(:jl_gc_safepoint, Cvoid, ())
        hostcall_server[].stop[] && error("the hostcall server is stopping")
        time() - t0 > timeout && error("timed out waiting for the device")
    end
end

lane_packet(p::HostPort, lane) = packet_ptr(p.area, p.index, lane)

# everything below is type-erased (`@nospecialize`, `jl_new_bits`, `jl_value_ptr`): the
# server thread must not have to compile code for every new target type, only the
# handlers themselves, which are precompiled on registration.

@inline load_bits(@nospecialize(T::Type), ptr::Ptr{UInt8}) =
    ccall(:jl_new_bits, Any, (Any, Ptr{Cvoid}), T, ptr)

@inline function store_bits!(ptr::Ptr{UInt8}, @nospecialize(x))
    n = Core.sizeof(typeof(x))
    n == 0 && return
    src = ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x)
    ccall(:memcpy, Ptr{Cvoid}, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), ptr, src, n)
    return
end

# read every live lane's value of type `T`, receiving additional chunks if needed
function read_lanes(p::HostPort, @nospecialize(T::Type), mask::UInt32)
    values = Vector{Any}(undef, 32)
    nbytes = Core.sizeof(T)
    if nbytes <= HOSTCALL_PACKET_SIZE
        for lane in 0:31
            (mask >> lane) & 1 == 0 && continue
            @inbounds values[lane + 1] = load_bits(T, lane_packet(p, lane))
        end
    else
        nchunks = cld(nbytes, HOSTCALL_PACKET_SIZE)
        bufs = [Vector{UInt8}(undef, nchunks * HOSTCALL_PACKET_SIZE) for _ in 1:32]
        GC.@preserve bufs begin
            for chunk in 0:nchunks-1
                if chunk > 0
                    hport_flip!(p)
                    hport_wait!(p)
                end
                for lane in 0:31
                    (mask >> lane) & 1 == 0 && continue
                    unsafe_copyto!(pointer(bufs[lane + 1]) + chunk * HOSTCALL_PACKET_SIZE,
                                   lane_packet(p, lane), HOSTCALL_PACKET_SIZE)
                end
            end
            for lane in 0:31
                (mask >> lane) & 1 == 0 && continue
                @inbounds values[lane + 1] = load_bits(T, pointer(bufs[lane + 1]))
            end
        end
    end
    return values
end

# write each lane's value (of type `T`) to its packets and hand the buffer back; for large
# values this involves multiple flips, for which the device must be receiving.
function write_lanes!(p::HostPort, @nospecialize(T::Type), values::Vector{Any}, mask::UInt32)
    nbytes = Core.sizeof(T)
    if nbytes <= HOSTCALL_PACKET_SIZE
        for lane in 0:31
            (mask >> lane) & 1 == 0 && continue
            @inbounds store_bits!(lane_packet(p, lane), values[lane + 1])
        end
        hport_flip!(p)
    else
        nchunks = cld(nbytes, HOSTCALL_PACKET_SIZE)
        bufs = [Vector{UInt8}(undef, nchunks * HOSTCALL_PACKET_SIZE) for _ in 1:32]
        GC.@preserve bufs begin
            for lane in 0:31
                (mask >> lane) & 1 == 0 && continue
                @inbounds store_bits!(pointer(bufs[lane + 1]), values[lane + 1])
            end
            for chunk in 0:nchunks-1
                chunk > 0 && hport_wait!(p)
                for lane in 0:31
                    (mask >> lane) & 1 == 0 && continue
                    unsafe_copyto!(lane_packet(p, lane),
                                   pointer(bufs[lane + 1]) + chunk * HOSTCALL_PACKET_SIZE,
                                   HOSTCALL_PACKET_SIZE)
                end
                hport_flip!(p)
            end
        end
    end
    return
end

# the callable and arguments of a lane's call
function call_arguments(target::HostcallTarget, @nospecialize(payload))
    skip = target.stored ? 0 : 1
    f = target.stored ? target.f : getfield(payload, 1)
    args = Vector{Any}(undef, nfields(payload) - skip)
    for i in eachindex(args)
        @inbounds args[i] = getfield(payload, i + skip)
    end
    return f, args
end

# handle a blocking call, for every live lane of a port
function call_target!(p::HostPort, target::HostcallTarget, payloads::Vector{Any}, mask::UInt32)
    RT = target.RT
    results = Vector{Any}(undef, 32)
    status = HOSTCALL_STATUS_OK
    ctx = p.area.ctx
    state = task_local_state()::TaskLocalState
    for lane in 0:31
        (mask >> lane) & 1 == 0 && continue
        f, args = call_arguments(target, @inbounds payloads[lane + 1])
        try
            # (a previous handler may have switched contexts)
            state.context == ctx || context!(ctx)
            rv = f(args...)
            if RT !== Nothing
                # (the type determines how many bytes are written to the packets)
                rv isa RT || (rv = convert(RT, rv)::RT)
                @inbounds results[lane + 1] = rv
            end
        catch err
            record_hostcall_exception!(p.area.dev, f, err, catch_backtrace())
            status = HOSTCALL_STATUS_ERROR
        end
    end
    if status != HOSTCALL_STATUS_OK || RT === Nothing
        hport_flip!(p, status)
    else
        write_lanes!(p, RT, results, mask)
    end
    return
end

function service_port!(a::HostcallArea, i::Int, out::UInt32)
    hdr = unsafe_load(header_ptr(a, i))
    p = HostPort(a, i, out, @inbounds a.shadow[i + 1])
    if @inbounds a.abandoned[i + 1]
        # the device continues a call we gave up on (see below): end it
        @inbounds a.abandoned[i + 1] = false
        hport_flip!(p, HOSTCALL_STATUS_ERROR)
        return
    end
    target = hostcall_target(hdr.target)
    if target === nothing
        record_hostcall_exception!(a.dev, hdr.target, ErrorException("unknown hostcall target"))
        hport_flip!(p, HOSTCALL_STATUS_ERROR)
        return
    end
    try
        payloads = read_lanes(p, target.AT, hdr.mask)
        if (hdr.flags & HOSTCALL_FLAG_ASYNC) != 0
            for lane in 0:31
                (hdr.mask >> lane) & 1 == 0 && continue
                queue_hostcall!(a, target, @inbounds payloads[lane + 1])
            end
            hport_flip!(p)
            cond = hostcall_queue_cond[]
            cond === nothing || ccall(:uv_async_send, Cint, (Ptr{Cvoid},), cond)
        else
            # handlers run in the latest world, like `invokelatest`: the server thread's own
            # world never advances
            context!(a.ctx) do
                Base.invoke_in_world(Base.get_world_counter(), call_target!, p, target,
                                     payloads, hdr.mask)
            end
        end
    catch err
        record_hostcall_exception!(a.dev, hdr.target, err, catch_backtrace())
        # an error status ends the call. if it isn't our turn, the device didn't respond in
        # time (see `hport_wait!`); end the call when it does.
        if hport_owned(p)
            p.out = mailbox_load(outbox_ptr(a, i))
            hport_flip!(p, HOSTCALL_STATUS_ERROR)
        else
            @inbounds a.abandoned[i + 1] = true
        end
    end
    return
end

# whether a port has a call for the host, i.e. the outbox differs from our inbox
@inline pending(outbox, shadow, j) = @inbounds ((outbox[j] ⊻ shadow[j]) & UInt32(1)) != 0

# one sweep over the ports of an area; returns the number of ports serviced. the outbox
# words are compared against our shadow of the inbox in chunks, which vectorizes and keeps
# the cost of scanning idle ports negligible.
function sweep!(a::HostcallArea)
    n = 0
    nports = a.nports
    outbox = a.outbox
    shadow = a.shadow
    start = (a.cursor ÷ HOSTCALL_SWEEP_CHUNK) * HOSTCALL_SWEEP_CHUNK
    @inbounds for c0 in 0:HOSTCALL_SWEEP_CHUNK:nports-1
        cbase = (start + c0) % nports
        d = false
        @simd for j in cbase+1:cbase+HOSTCALL_SWEEP_CHUNK
            d |= pending(outbox, shadow, j)
        end
        d || continue
        for j in cbase:cbase+HOSTCALL_SWEEP_CHUNK-1
            out = mailbox_load(outbox_ptr(a, j))
            out == (shadow[j+1] & UInt32(1)) && continue
            service_port!(a, j, out)
            n += 1
            a.cursor = j + 1 >= nports ? 0 : j + 1
        end
    end
    return n
end


## server thread

mutable struct HostcallServer
    const mutex::Ptr{Cvoid}             # uv_mutex_t, guards `cond`
    const cond::Ptr{Cvoid}              # uv_cond_t, signalled to wake up the server
    const kicked::Threads.Atomic{Bool}  # a kernel that calls host functions was launched
    const sleeping::Threads.Atomic{Bool}
    const passes::Threads.Atomic{Int}   # completed passes over the areas
    const stop::Threads.Atomic{Bool}
    const stopped::Threads.Atomic{Bool}
    const thread::Threads.Atomic{Int}   # Julia's thread id of the server thread
    const tid::Base.RefValue{NTuple{32, UInt8}}  # uv_thread_t, joined when stopping
end

const hostcall_server = Ref{Union{Nothing,HostcallServer}}(nothing)
const hostcall_server_lock = ReentrantLock()

# whether the calling task is the server, i.e., a blocking handler
@inline function on_hostcall_server()
    srv = hostcall_server[]
    return srv !== nothing && srv.thread[] == Threads.threadid()
end

# a pass over the areas, servicing those whose doorbell has been rung, or all of them
function hostcall_pass!(srv::HostcallServer, all::Bool)
    n = 0
    for area in Base.@atomic hostcall_areas.list
        doorbell = doorbell_ptr(area)
        # clear the doorbell before looking at the ports: the device rings it after handing
        # a port over, so a port handed over after this point rings it again, and one handed
        # over before it is seen by the sweep below. this is a load and a store, not a swap:
        # where pinned memory is mapped uncached (Tegra without I/O coherency), an atomic
        # read-modify-write from the CPU raises an external abort. the fence keeps the
        # sweep's loads after the store.
        rung = mailbox_load(doorbell) != 0
        if rung
            mailbox_store!(doorbell, UInt32(0))
            Threads.atomic_fence()
        end
        (rung || all) && (n += sweep!(area))
    end
    Threads.atomic_add!(srv.passes, 1)
    return n
end

# wait for the server to have made a complete pass that started after this call
function wait_for_passes(srv::HostcallServer)
    target = srv.passes[] + 2
    hostcall_kick(srv)
    while srv.passes[] < target
        srv.stopped[] && return
        ccall(:jl_cpu_pause, Cvoid, ())
        ccall(:jl_gc_safepoint, Cvoid, ())
    end
    return
end

# The mutex is only held briefly, but a thread waiting for it must not hold up garbage
# collection: the server may hold it while waiting for a collection to finish.
lock_server(srv::HostcallServer) = @gcsafe_ccall uv_mutex_lock(srv.mutex::Ptr{Cvoid})::Cvoid
unlock_server(srv::HostcallServer) = @ccall uv_mutex_unlock(srv.mutex::Ptr{Cvoid})::Cvoid

# make the server poll actively
function hostcall_kick(srv::HostcallServer)
    srv.kicked[] = true
    if srv.sleeping[]
        lock_server(srv)
        @ccall uv_cond_signal(srv.cond::Ptr{Cvoid})::Cvoid
        unlock_server(srv)
    end
    return
end

# wait to be kicked, for at most `timeout` nanoseconds. a thread blocked in a plain ccall
# holds up garbage collection, so the wait is GC-safe.
function hostcall_server_wait(srv::HostcallServer, timeout::UInt64)
    lock_server(srv)
    srv.sleeping[] = true
    if !srv.kicked[] && !srv.stop[]
        @gcsafe_ccall uv_cond_timedwait(srv.cond::Ptr{Cvoid}, srv.mutex::Ptr{Cvoid},
                                        timeout::UInt64)::Cint
    end
    srv.sleeping[] = false
    unlock_server(srv)
    return
end

# After finding work, or being kicked by a launch, the server polls continuously. When that
# stays fruitless it backs off to short naps, and then to a heartbeat, which still services
# calls from kernels that weren't launched through `launch` (e.g., replayed graphs).
const HOSTCALL_SPIN_PASSES = 1 << 14
const HOSTCALL_NAP_PASSES = 1 << 12
const HOSTCALL_NAP_NS = UInt64(20_000)
const HOSTCALL_HEARTBEAT_NS = UInt64(1_000_000)

function hostcall_server_main(srv::HostcallServer)
    idle = 0
    last_full = time_ns()
    while !srv.stop[]
        try
            Threads.atomic_xchg!(srv.kicked, false) && (idle = 0)
            # check every port now and then, regardless of the doorbells
            now = time_ns()
            all = now - last_full >= HOSTCALL_HEARTBEAT_NS
            all && (last_full = now)
            if hostcall_pass!(srv, all) > 0
                idle = 0
            elseif idle < HOSTCALL_SPIN_PASSES
                idle += 1
                ccall(:jl_cpu_pause, Cvoid, ())
            elseif idle < HOSTCALL_SPIN_PASSES + HOSTCALL_NAP_PASSES
                idle += 1
                hostcall_server_wait(srv, HOSTCALL_NAP_NS)
            else
                hostcall_server_wait(srv, HOSTCALL_HEARTBEAT_NS)
            end
        catch err
            # errors in the server itself, not in handlers (which are caught separately)
            record_hostcall_exception!(nothing, :server, err, catch_backtrace())
        end
        ccall(:jl_gc_safepoint, Cvoid, ())
    end
    srv.stopped[] = true
    return
end

# NOTE: the adopted thread's world age is fixed when it enters Julia and never advances (the
#       server never returns to top level), so later method definitions are only visible
#       through `invoke_in_world`, which is how handlers are invoked.
function hostcall_server_entry(::Ptr{Cvoid})
    srv = hostcall_server[]::HostcallServer
    # finalizers can do anything, so they shouldn't run here (e.g., when releasing a lock)
    GC.enable_finalizers(false)
    srv.thread[] = Threads.threadid()
    hostcall_server_main(srv)
    return nothing
end

# libuv's synchronization objects are opaque; this is larger than any of them
const UV_OBJECT_SIZE = 256

function hostcall_server_start()
    @lock hostcall_server_lock begin
        hostcall_server[] === nothing || return
        # libuv synchronization objects; never freed
        mutex = Libc.malloc(UV_OBJECT_SIZE)
        cond = Libc.malloc(UV_OBJECT_SIZE)
        @ccall(uv_mutex_init(mutex::Ptr{Cvoid})::Cint) == 0 || error("uv_mutex_init failed")
        @ccall(uv_cond_init(cond::Ptr{Cvoid})::Cint) == 0 || error("uv_cond_init failed")
        srv = HostcallServer(mutex, cond, Threads.Atomic{Bool}(false),
                             Threads.Atomic{Bool}(false), Threads.Atomic{Int}(0),
                             Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false),
                             Threads.Atomic{Int}(0), Ref(ntuple(i -> 0x0, 32)))

        # compile what the server runs here: the server thread shouldn't have to
        precompile(hostcall_server_main, (HostcallServer,))
        precompile(service_port!, (HostcallArea, Int, UInt32))
        precompile(call_target!, (HostPort, HostcallTarget, Vector{Any}, UInt32))

        # the task that handles asynchronous calls
        hostcall_queue_cond[] = Base.AsyncCondition() do _
            try
                handle_queued_hostcalls()
            catch err
                record_hostcall_exception!(nothing, :queue, err, catch_backtrace())
            end
        end

        # the thread is adopted by Julia when it first calls into the @cfunction
        hostcall_server[] = srv
        tid = srv.tid
        cb = @cfunction(hostcall_server_entry, Cvoid, (Ptr{Cvoid},))
        err = @ccall uv_thread_create(tid::Ptr{Cvoid}, cb::Ptr{Cvoid}, C_NULL::Ptr{Cvoid})::Cint
        if err != 0
            hostcall_server[] = nothing
            Base.uv_error("uv_thread_create", err)
        end
        while srv.thread[] == 0
            yield()
        end
    end
    return
end

# stop the server before Julia tears down the runtime it is running in. a server stuck in
# a handler isn't waited for. (registered when the package is loaded, so that exit hooks
# registered later, which may wait for kernels that make hostcalls, run before this.)
function hostcall_server_stop()
    srv = hostcall_server[]
    srv === nothing && return
    srv.stop[] = true
    hostcall_kick(srv)
    t0 = time()
    while !srv.stopped[] && time() - t0 < 1
        Libc.systemsleep(0.001)
    end
    # wait for the thread to be gone, not only out of its loop. on Windows, a thread that is
    # still exiting when Julia suspends all threads at exit is suspended in DllMain, holding
    # the loader lock, and ExitProcess then waits for that lock forever.
    srv.stopped[] && @gcsafe_ccall uv_thread_join(srv.tid::Ptr{Cvoid})::Cint
    return
end


## integration

# called before launching a kernel that calls host functions
function hostcall_launch()
    srv = hostcall_server[]
    srv === nothing &&
        error("Kernels that call host functions cannot be launched while generating a package image")
    hostcall_kick(srv)
    return
end

# Handle the asynchronous calls of kernels that have finished, and report errors. Called by
# every synchronization. A kernel only finishes once the server has queued its asynchronous
# calls and replied to its blocking ones, so there is no need to wait for the server.
function hostcall_synchronize()
    on_hostcall_server() && return
    handle_queued_hostcalls()
    check_hostcall_exceptions()
    return
end
