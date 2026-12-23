# Hostcall: calling host functions from device code.
#
# The protocol is a port of LLVM libc's GPU RPC ("mailbox"): a pinned, device-mapped host
# buffer holds, per port, an inbox word (written by the host), an outbox word (written by
# the device), a header, and one 64-byte packet per lane. Ownership of a port's buffer is
# encoded by the inbox and outbox bits: the device owns the port when they are equal, the
# host when they differ, and every send or receive is a single bit flip of the writer's own
# mailbox. The device only uses loads, stores and fences on the shared buffer (system-scope
# RMW atomics are not atomic across PCIe); intra-GPU arbitration uses a lock bitfield in
# device memory.
# Ports are claimed per warp: all lanes that reach a call site together share one port and
# each lane gets its own packet. Every hand-off to the host also sets a doorbell word, so
# that the host can tell whether an area needs servicing without scanning all its ports.

export @hostcall


## shared data structures

"""
    HostcallHeader

Per-port header written by the device when it opens a port: the mask of lanes that take
part in the call, a flag word, and the 64-bit target identifier.
"""
struct HostcallHeader
    mask::UInt32
    flags::UInt32
    target::UInt64
end

const HOSTCALL_PACKET_SIZE = 64      # bytes per lane
const HOSTCALL_LANES = 32            # packets per port
const HOSTCALL_PORT_BYTES = HOSTCALL_PACKET_SIZE * HOSTCALL_LANES

# Header flags used by the generic host service. Raw protocols may use the remaining bits.
const HOSTCALL_FLAG_ASYNC = UInt32(1)

# inbox words carry a status in the bits above the ownership bit; the host sets these
# when it replies to a port. bit 0 is the ownership bit.
const HOSTCALL_STATUS_OK = UInt32(0)
const HOSTCALL_STATUS_ERROR = UInt32(1)    # the handler threw, or the target is unknown

# Device-side descriptor of a hostcall area: the number of ports, pointers to the doorbell,
# mailboxes, headers and packets (all in pinned host memory), and the lock bitfield (in
# device memory). The descriptor itself lives in device memory; kernels that call host
# functions find it through their kernel state.
struct HostcallClient
    nports::UInt32
    doorbell::LLVMPtr{UInt32,AS.Global}         # set by the device on every hand-off
    inbox::LLVMPtr{UInt32,AS.Global}            # host-written, device-read
    outbox::LLVMPtr{UInt32,AS.Global}           # device-written, host-read
    header::LLVMPtr{HostcallHeader,AS.Global}
    packet::LLVMPtr{UInt8,AS.Global}            # nports * 32 lanes * 64 bytes
    lock::LLVMPtr{UInt32,AS.Global}             # device memory, nports/32 words
end

const HostcallClientPtr = LLVMPtr{HostcallClient,AS.Global}
const null_hostcall_client = reinterpret(HostcallClientPtr, C_NULL)

# The byte layout of the pinned part of a hostcall area with `nports` ports, shared between
# the device-side client and the host-side area. The doorbell gets a cache line of its own.
function hostcall_packet_layout(nports::Integer)
    nports > 0 || throw(ArgumentError("the number of hostcall ports must be positive"))
    nports = Int(nports)
    doorbell = 0
    inbox = 128
    outbox = inbox + 4 * nports
    header = outbox + 4 * nports
    packet = cld(header + sizeof(HostcallHeader) * nports, 128) * 128
    total = packet + nports * HOSTCALL_PORT_BYTES
    return (; doorbell, inbox, outbox, header, packet, total)
end

# A claimed hostcall port: the client it belongs to, the mask of participating lanes, the
# port index, the current value of the outbox bit and whether the device currently owns the
# buffer. Ports are immutable values; `hostcall_send!` and `hostcall_recv!` return the
# updated port.
struct HostcallPort
    client::HostcallClient
    mask::UInt32
    index::UInt32
    out::UInt32
    owns::Bool
end


## memory model primitives

# mailbox accesses are relaxed system-scope loads/stores (sm_70+), or volatile accesses on
# older hardware, which is what LLVM libc does as well. inline assembly keeps LLVM from
# hoisting or combining them.
@inline function mailbox_load(p::LLVMPtr{UInt32,AS.Global})
    if compute_capability() >= sv"7.0"
        @asmcall("ld.relaxed.sys.global.u32 \$0, [\$1];", "=r,l", true,
                 UInt32, Tuple{LLVMPtr{UInt32,AS.Global}}, p)
    else
        @asmcall("ld.volatile.global.u32 \$0, [\$1];", "=r,l", true,
                 UInt32, Tuple{LLVMPtr{UInt32,AS.Global}}, p)
    end
end

@inline function mailbox_store!(p::LLVMPtr{UInt32,AS.Global}, v::UInt32)
    if compute_capability() >= sv"7.0"
        @asmcall("st.relaxed.sys.global.u32 [\$0], \$1;", "l,r", true,
                 Cvoid, Tuple{LLVMPtr{UInt32,AS.Global},UInt32}, p, v)
    else
        @asmcall("st.volatile.global.u32 [\$0], \$1;", "l,r", true,
                 Cvoid, Tuple{LLVMPtr{UInt32,AS.Global},UInt32}, p, v)
    end
end

# a store that is ordered after the preceding mailbox stores
@inline function mailbox_store_release!(p::LLVMPtr{UInt32,AS.Global}, v::UInt32)
    if compute_capability() >= sv"7.0"
        @asmcall("st.release.sys.global.u32 [\$0], \$1;", "l,r", true,
                 Cvoid, Tuple{LLVMPtr{UInt32,AS.Global},UInt32}, p, v)
    else
        threadfence_system()
        @asmcall("st.volatile.global.u32 [\$0], \$1;", "l,r", true,
                 Cvoid, Tuple{LLVMPtr{UInt32,AS.Global},UInt32}, p, v)
    end
end

# system-scope fence (the PTX fence is acquire-release; before sm_70 use membar.sys)
@inline function fence_sys()
    if compute_capability() >= sv"7.0"
        @asmcall("fence.acq_rel.sys;", "~{memory}", true, Cvoid, Tuple{})
    else
        threadfence_system()
    end
end

# gpu-scope fence, for the lock bitfield in device memory
@inline function fence_gpu()
    if compute_capability() >= sv"7.0"
        @asmcall("fence.acq_rel.gpu;", "~{memory}", true, Cvoid, Tuple{})
    else
        threadfence()
    end
end

# exponential backoff between polls; sleeping is not available before sm_70, in which case
# we simply re-probe (the load itself takes a few hundred nanoseconds).
const HOSTCALL_BACKOFF_MIN = UInt32(8)
const HOSTCALL_BACKOFF_MAX = UInt32(256)
@inline function hostcall_backoff(ns::UInt32)
    if compute_capability() >= sv"7.0"
        # Do not call `nanosleep` here: its static capability check runs before this
        # target-dependent branch is eliminated on some Julia versions.
        @asmcall("nanosleep.u32 \$0;", "r", true, Cvoid, Tuple{UInt32}, ns)
    end
    return min(ns << 1, HOSTCALL_BACKOFF_MAX)
end


## warp helpers

@inline first_lane(mask::UInt32) = trailing_zeros(mask) % Int32 + Int32(1)   # 1-based
@inline is_first_lane(mask::UInt32) = laneid() == first_lane(mask)
@inline broadcast_value(mask::UInt32, v) = shfl_sync(mask, v, first_lane(mask))

# spread concurrently active warps over the port space; starting every warp at port 0
# heavily contends the first ports.
@inline function hostcall_start_index(nports::UInt32)
    block = (blockIdx().z - 1i32) * gridDim().y * gridDim().x +
            (blockIdx().y - 1i32) * gridDim().x + (blockIdx().x - 1i32)
    thread = (threadIdx().z - 1i32) * blockDim().y * blockDim().x +
             (threadIdx().y - 1i32) * blockDim().x + (threadIdx().x - 1i32)
    warps_per_block = (blockDim().x * blockDim().y * blockDim().z + 31i32) ÷ 32i32
    warp = block * warps_per_block + thread ÷ 32i32
    return (warp % UInt32) % nports
end


## lock bitfield (device memory)

@inline function try_lock!(c::HostcallClient, mask::UInt32, index::UInt32)
    # every lane in the mask atomically sets the port's bit; the ballot tells whether any
    # lane observed it clear, i.e. whether the warp took the lock. lanes outside the mask
    # (under independent thread scheduling) are no-ops.
    id = laneid() - Int32(1)
    in_mask = (mask >> id) & UInt32(1)
    word = c.lock + 4 * (index >> 5)
    bit = UInt32(1) << (index & UInt32(31))
    before = atomic_or!(word, in_mask * bit)
    failed = (before & bit) != 0
    packed = vote_ballot_sync(mask, failed)
    holding = mask != packed
    holding && fence_gpu()
    return holding
end

@inline function unlock!(c::HostcallClient, mask::UInt32, index::UInt32)
    fence_gpu()
    if is_first_lane(mask)
        word = c.lock + 4 * (index >> 5)
        bit = UInt32(1) << (index & UInt32(31))
        atomic_and!(word, ~bit)
    end
    sync_warp(mask)
    return
end


## port protocol

@inline hostcall_load_inbox(c::HostcallClient, mask::UInt32, index::UInt32) =
    broadcast_value(mask, mailbox_load(c.inbox + 4index))

@inline hostcall_load_outbox(c::HostcallClient, mask::UInt32, index::UInt32) =
    broadcast_value(mask, mailbox_load(c.outbox + 4index))

# whether the device owns the buffer, given the inbox and outbox words (bit 0 only; the
# remaining inbox bits carry a status)
@inline hostcall_owned(in::UInt32, out::UInt32) = (in & UInt32(1)) == out

@inline function hostcall_invert_outbox!(c::HostcallClient, mask::UInt32, index::UInt32,
                                         out::UInt32)
    inverted = out ⊻ UInt32(1)
    sync_warp(mask)
    fence_sys()
    if is_first_lane(mask)
        mailbox_store!(c.outbox + 4index, inverted)
        # ordered after the outbox: a host that clears the doorbell and then sweeps the
        # ports sees this flip
        mailbox_store_release!(c.doorbell, UInt32(1))
    end
    return inverted
end

# spin until the inbox indicates that the device owns the buffer; returns the inbox word
@inline function hostcall_wait_for_ownership(c::HostcallClient, mask::UInt32, index::UInt32,
                                             out::UInt32, in::UInt32)
    ns = HOSTCALL_BACKOFF_MIN
    while !hostcall_owned(in, out)
        ns = hostcall_backoff(ns)
        in = hostcall_load_inbox(c, mask, index)
    end
    fence_sys()
    # the other lanes may have loaded an older inbox word than the one broadcast to them;
    # the barrier orders their packet accesses after the acquire of the first lane
    sync_warp(mask)
    return in
end

"""
    hostcall_open(client::HostcallClient, target::UInt64, flags::UInt32=0) -> HostcallPort

Claim a free port and label it with `target`. This is a warp-collective operation: all
lanes that are active when calling it share the port, and the active mask is captured for
the lifetime of the port. The device owns the buffer of the returned port.
"""
@inline function hostcall_open(c::HostcallClient, target::UInt64, flags::UInt32=UInt32(0))
    index = hostcall_start_index(c.nports)
    while true
        # under independent thread scheduling the lanes may reconverge with different
        # indices, so re-read the mask and keep the index uniform
        mask = active_mask()
        index = broadcast_value(mask, index)
        if try_lock!(c, mask, index)
            # issue both loads before broadcasting either; they are independent
            in_raw = mailbox_load(c.inbox + 4index)
            out_raw = mailbox_load(c.outbox + 4index)
            in = broadcast_value(mask, in_raw)
            out = broadcast_value(mask, out_raw)
            if hostcall_owned(in, out)
                # pair with the host's release before overwriting the header it last read
                fence_sys()
                if is_first_lane(mask)
                    unsafe_store!(c.header + sizeof(HostcallHeader) * index,
                                  HostcallHeader(mask, flags, target))
                end
                sync_warp(mask)
                return HostcallPort(c, mask, index, out, true)
            end
            # the port is free but its last call has not been serviced yet
            unlock!(c, mask, index)
        end
        index += UInt32(1)
        index >= c.nports && (index = UInt32(0))
    end
end

"""
    hostcall_lane_packet(port::HostcallPort) -> LLVMPtr{UInt8,AS.Global}

Pointer to the calling lane's 64-byte packet of `port`.
"""
@inline hostcall_lane_packet(port::HostcallPort) =
    port.client.packet + (port.index * HOSTCALL_LANES + (laneid() - 1i32)) * HOSTCALL_PACKET_SIZE

"""
    hostcall_send!(fill, port::HostcallPort) -> (HostcallPort, status)

Wait until the device owns the buffer of `port`, call `fill(packet)` on every lane with a
pointer to the lane's packet, and hand the buffer to the host. Returns the updated port, and
the status word set by the host when it handed the buffer back (`0` on success). Any other
status ends the call: then nothing is sent, and the port should be closed.

Note that `fill` runs on the device; variables it captures must not be reassigned in the
enclosing function (use `let`), or they get boxed.
"""
@inline function hostcall_send!(fill::F, port::HostcallPort) where {F}
    c = port.client
    if port.owns
        # right after opening the port, or receiving (which returned the status)
        status = HOSTCALL_STATUS_OK
    else
        in = hostcall_load_inbox(c, port.mask, port.index)
        in = hostcall_wait_for_ownership(c, port.mask, port.index, port.out, in)
        status = in >> 1
        status == HOSTCALL_STATUS_OK ||
            return HostcallPort(c, port.mask, port.index, port.out, true), status
    end
    fill(hostcall_lane_packet(port))
    out = hostcall_invert_outbox!(c, port.mask, port.index, port.out)
    return HostcallPort(c, port.mask, port.index, out, false), status
end

"""
    hostcall_recv!(use, port::HostcallPort) -> (HostcallPort, status)

Wait until the host has handed the buffer of `port` back, and if the status word it set is
`0`, call `use(packet)` on every lane with a pointer to the lane's packet. Returns the
updated port and the status. Any other status ends the call, and the port should be closed.
"""
@inline function hostcall_recv!(use::U, port::HostcallPort) where {U}
    c = port.client
    out = port.out
    if port.owns
        # consecutive receives: hand the buffer back first
        out = hostcall_invert_outbox!(c, port.mask, port.index, out)
    end
    in = hostcall_load_inbox(c, port.mask, port.index)
    in = hostcall_wait_for_ownership(c, port.mask, port.index, out, in)
    status = in >> 1
    status == HOSTCALL_STATUS_OK && use(hostcall_lane_packet(port))
    return HostcallPort(c, port.mask, port.index, out, true), status
end

"""
    hostcall_close!(port::HostcallPort)

Release `port`. If the host still owns the buffer (i.e. after a send without a matching
receive) the call is completed asynchronously by the host. Values that take several packets
must have been transferred entirely, unless the host ended the call with an error.
"""
@inline function hostcall_close!(port::HostcallPort)
    sync_warp(port.mask)
    unlock!(port.client, port.mask, port.index)
    return
end

## value marshalling

# values are shipped in their Julia layout, 64 bytes per packet; larger values are split
# over consecutive sends (the host knows the type, and thus the number of chunks)

@inline function hostcall_send_value!(port::HostcallPort, x::T) where {T}
    status = HOSTCALL_STATUS_OK
    if sizeof(T) <= HOSTCALL_PACKET_SIZE
        port, status = hostcall_send!(port) do pkt
            unsafe_store!(reinterpret(LLVMPtr{T,AS.Global}, pkt), x)
        end
    else
        # stream the value through local memory; all lanes send the same number of chunks
        ref = Ref(x)
        GC.@preserve ref begin
            src = reinterpret(LLVMPtr{UInt8,AS.Generic}, Base.unsafe_convert(Ptr{T}, ref))
            nchunks = cld(sizeof(T), HOSTCALL_PACKET_SIZE)
            i = 0
            while i < nchunks
                offset = i * HOSTCALL_PACKET_SIZE
                nbytes = min(HOSTCALL_PACKET_SIZE, sizeof(T) - offset)
                port, status = let offset = offset, nbytes = nbytes, src = src
                    hostcall_send!(port) do pkt
                        j = 0
                        while j < nbytes
                            unsafe_store!(pkt + j, unsafe_load(src + offset + j))
                            j += 1
                        end
                    end
                end
                status == HOSTCALL_STATUS_OK || break
                i += 1
            end
        end
    end
    return port, status
end

# receive a value into `ref`, which is only fully written if the returned status is `0`
@inline function hostcall_recv_value!(ref::Ref{T}, port::HostcallPort) where {T}
    GC.@preserve ref begin
        dst = reinterpret(LLVMPtr{UInt8,AS.Generic}, Base.unsafe_convert(Ptr{T}, ref))
        # (a value without data still needs the reply)
        nchunks = max(1, cld(sizeof(T), HOSTCALL_PACKET_SIZE))
        status = HOSTCALL_STATUS_OK
        i = 0
        while i < nchunks
            offset = i * HOSTCALL_PACKET_SIZE
            nbytes = min(HOSTCALL_PACKET_SIZE, sizeof(T) - offset)
            port, status = let offset = offset, nbytes = nbytes, dst = dst
                hostcall_recv!(port) do pkt
                    j = 0
                    while j < nbytes
                        unsafe_store!(dst + offset + j, unsafe_load(pkt + j))
                        j += 1
                    end
                end
            end
            status == HOSTCALL_STATUS_OK || break
            i += 1
        end
        return port, status
    end
end


## high-level API

# Device-side argument conversion. Arguments travel in their Julia layout, so they must be
# isbits. Device pointers are shipped as `CuPtr`, which is what the host expects.
hostconvert(x) = x
hostconvert(p::LLVMPtr{T}) where {T} = reinterpret(CuPtr{T}, p)

# `jl_value_ptr` is a codegen intrinsic (no runtime call): since `K` is a compile-time
# literal, this lowers to a load from its relocation slot, like `emit_invoke`'s literal
# MethodInstance pointer.
@inline hostcall_target_id(::Type{K}) where {K} =
    reinterpret(UInt64, ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), K))

# `K` is the registry key (`Tuple{typeof(f), RT, AT}`). the compiler scans the compiled
# method instances for specializations of this function to find the kernel's targets, so
# it must not be inlined (which also keeps the protocol out of the kernel's hot code), and
# must not throw.
@noinline function hostcall_impl(::Type{K}, ::Type{RT}, args::AT,
                                 ::Val{async}) where {K, RT, AT<:Tuple, async}
    client = unsafe_load(kernel_state().hostcall)
    flags = async ? HOSTCALL_FLAG_ASYNC : UInt32(0)
    port = hostcall_open(client, hostcall_target_id(K), flags)
    port, status = hostcall_send_value!(port, args)
    if async
        # wait for the host to queue the call, so that the calls of a thread are handled
        # in the order it made them
        if status == HOSTCALL_STATUS_OK
            port, _ = hostcall_recv!(Returns(nothing), port)
        end
        hostcall_close!(port)
        return nothing
    end
    result = Ref{RT}()
    if status == HOSTCALL_STATUS_OK
        port, status = hostcall_recv_value!(result, port)
    end
    hostcall_close!(port)
    if status != HOSTCALL_STATUS_OK
        # the call failed; the host has recorded the error and will throw it at the next
        # synchronization, so just stop this thread
        exit()
    end
    return result[]
end

@inline hostcall_key(::F, ::Type{RT}, ::Type{AT}) where {F,RT,AT} = Tuple{F,RT,AT}

# the values shipped for a call: the function itself unless it is a singleton
@inline hostcall_payload(f::F, args::Tuple) where {F} =
    Base.issingletontype(F) ? args : (f, args...)

# the functional forms of `@hostcall`
@inline function hostcall(f::F, ::Type{RT}, args...) where {F,RT}
    GPUCompiler.@static_assert(RT === Nothing || isbitstype(RT),
                               "hostcall return types must be isbits or Nothing")
    payload = hostcall_payload(f, map(hostconvert, args))
    GPUCompiler.@static_assert(isbitstype(typeof(payload)),
                               "hostcall functions and arguments must be isbits")
    K = hostcall_key(f, RT, typeof(payload))
    return hostcall_impl(K, RT, payload, Val(false))::RT
end

@inline function hostcall_async(f::F, args...) where {F}
    payload = hostcall_payload(f, map(hostconvert, args))
    GPUCompiler.@static_assert(isbitstype(typeof(payload)),
                               "hostcall functions and arguments must be isbits")
    K = hostcall_key(f, Nothing, typeof(payload))
    hostcall_impl(K, Nothing, payload, Val(true))
    return nothing
end

"""
    @hostcall f(args...)::R
    @hostcall async=true f(args...)

Call the host function `f` from device code, `@ccall`-style: the return type annotation
`::R` is required unless `async=true`, in which case the call returns as soon as its
arguments have been submitted. Individual arguments may be annotated (`a::T`) to convert
them before shipping.

The call is warp-collective: all lanes that reach it together submit their own arguments
and receive their own results through one port, and divergent lanes make separate calls.
`f`, the arguments and `R` must be isbits (or `Nothing`); device memory is passed as a
pointer, which arrives on the host as a `CuPtr`.

A blocking call runs `f` on a dedicated host thread, with the kernel's context active. An
asynchronous call runs `f` on a Julia task, at the latest when the stream or device is
synchronized. Errors thrown by `f` are rethrown as a [`HostcallException`](@ref
CUDACore.HostcallException) at the next synchronization. See the developer documentation
on hostcalls for the restrictions on what `f` may do.

```julia
function kernel(out, i)
    y = @hostcall lookup_value(i)::Float32
    @hostcall async=true record_progress(i)
    ...
end
```
"""
macro hostcall(exprs...)
    isempty(exprs) && throw(ArgumentError("@hostcall requires a call expression"))
    call = exprs[end]
    options = exprs[1:end-1]

    # options
    async = false
    for opt in options
        Meta.isexpr(opt, :(=), 2) ||
            throw(ArgumentError("invalid @hostcall option `$opt`; expected `key=value`"))
        key, val = opt.args
        if key === :async
            val isa Bool ||
                throw(ArgumentError("the `async` option of @hostcall requires a literal Bool"))
            async = val
        else
            throw(ArgumentError("unknown @hostcall option `$key`"))
        end
    end

    # return type
    rettype = nothing
    if Meta.isexpr(call, :(::), 2)
        rettype = call.args[2]
        call = call.args[1]
    end
    if !async && rettype === nothing
        throw(ArgumentError("@hostcall requires a return type annotation: `@hostcall f(args...)::R`, or `async=true`"))
    end
    if async && rettype !== nothing && rettype !== :Nothing
        throw(ArgumentError("`@hostcall async=true` cannot return a value; drop the `::$rettype` annotation"))
    end
    Meta.isexpr(call, :call) ||
        throw(ArgumentError("@hostcall expects a function call, got `$call`"))
    f = call.args[1]
    args = call.args[2:end]
    any(arg -> Meta.isexpr(arg, :parameters) || Meta.isexpr(arg, :kw), args) &&
        throw(ArgumentError("@hostcall does not support keyword arguments"))

    # per-argument conversions
    argexprs = map(args) do arg
        if Meta.isexpr(arg, :(::), 2)
            :(convert($(esc(arg.args[2])), $(esc(arg.args[1]))))
        else
            esc(arg)
        end
    end

    if async
        :(hostcall_async($(esc(f)), $(argexprs...)))
    else
        :(hostcall($(esc(f)), $(esc(rettype)), $(argexprs...)))
    end
end
