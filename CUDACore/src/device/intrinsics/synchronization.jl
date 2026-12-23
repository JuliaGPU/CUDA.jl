# Synchronization (B.6)

## simple synchronization (bar)

export sync_threads, sync_warp
export sync_threads_count, sync_threads_and, sync_threads_or

@device_functions begin

"""
    sync_threads()

Waits until all threads in the thread block have reached this point and all global and
shared memory accesses made by these threads prior to `sync_threads()` are visible to all
threads in the block.
"""
@inline function sync_threads()
    # LLVM 21 replaced the `barrier0` family of intrinsics with `barrier.cta` ones
    @static if Base.libllvm_version >= v"21"
        ccall("llvm.nvvm.barrier.cta.sync.aligned.all", llvmcall, Cvoid, (Int32,), 0)
    else
        ccall("llvm.nvvm.barrier0", llvmcall, Cvoid, ())
    end
end

"""
    sync_threads_count(predicate)

Identical to `sync_threads()` with the additional feature that it evaluates predicate for
all threads of the block and returns the number of threads for which `predicate` evaluates
to true.
"""
@inline function sync_threads_count(predicate)
    @static if Base.libllvm_version >= v"21"
        @typed_ccall("llvm.nvvm.barrier.cta.red.popc.aligned.all", llvmcall, Int32,
                     (Int32, Bool), 0, !iszero(predicate))
    else
        ccall("llvm.nvvm.barrier0.popc", llvmcall, Int32, (Int32,), predicate)
    end
end

"""
    sync_threads_and(predicate)

Identical to `sync_threads()` with the additional feature that it evaluates predicate for
all threads of the block and returns `true` if and only if `predicate` evaluates to `true`
for all of them.
"""
@inline function sync_threads_and(predicate)
    @static if Base.libllvm_version >= v"21"
        @typed_ccall("llvm.nvvm.barrier.cta.red.and.aligned.all", llvmcall, Bool,
                     (Int32, Bool), 0, !iszero(predicate))
    else
        ccall("llvm.nvvm.barrier0.and", llvmcall, Int32, (Int32,), predicate) != Int32(0)
    end
end

"""
    sync_threads_or(predicate)

Identical to `sync_threads()` with the additional feature that it evaluates predicate for
all threads of the block and returns `true` if and only if `predicate` evaluates to `true`
for any of them.
"""
@inline function sync_threads_or(predicate)
    @static if Base.libllvm_version >= v"21"
        @typed_ccall("llvm.nvvm.barrier.cta.red.or.aligned.all", llvmcall, Bool,
                     (Int32, Bool), 0, !iszero(predicate))
    else
        ccall("llvm.nvvm.barrier0.or", llvmcall, Int32, (Int32,), predicate) != Int32(0)
    end
end

"""
    sync_warp(mask::Integer=FULL_MASK)

Waits threads in the warp, selected by means of the bitmask `mask`, have reached this point
and all global and shared memory accesses made by these threads prior to `sync_warp()` are
visible to those threads in the warp. The default value for `mask` selects all threads in
the warp.

!!! note
    Requires PTX ISA 6.0 and sm_30.
"""
@inline sync_warp(mask=FULL_MASK) =
    ccall("llvm.nvvm.bar.warp.sync", llvmcall, Cvoid, (UInt32,), mask)

end # @device_functions


## grid dependency control

export trigger_programmatic_launch_completion, grid_dependency_synchronize

@device_functions begin

"""
    trigger_programmatic_launch_completion()

Allow programmatically dependent kernels later in the same stream to start executing. At
least one thread in every block must call this function; blocks that exit without calling it
trigger completion implicitly. Calling this function does not make the current kernel's
writes visible to a dependent kernel, which must call
[`grid_dependency_synchronize`](@ref) before accessing them.

Requires compute capability 9.0 or higher.
"""
@inline function trigger_programmatic_launch_completion()
    require_sm_90()
    @asmcall("griddepcontrol.launch_dependents;", "", true, Cvoid, Tuple{})
    return
end

"""
    grid_dependency_synchronize()

Wait for prerequisite kernels to complete and make their global-memory writes visible to
the current kernel. A kernel using this function should be launched with `dependent=true`.
All accesses to results from the prerequisite kernels must occur after this call.

Requires compute capability 9.0 or higher.
"""
@inline function grid_dependency_synchronize()
    require_sm_90()
    @asmcall("griddepcontrol.wait;", "~{memory}", true, Cvoid, Tuple{})
    return
end

end # @device_functions


## generalized synchronization (barrier)

export barrier_sync

@device_function function barrier_sync(id=0)
    @static if Base.libllvm_version >= v"21"
        ccall("llvm.nvvm.barrier.cta.sync.all", llvmcall, Cvoid, (Int32,), id)
    else
        ccall("llvm.nvvm.barrier.sync", llvmcall, Cvoid, (Int32,), id)
    end
end

export cluster_arrive, cluster_arrive_relaxed, cluster_wait

# These intrinsics only exist in LLVM 17+, so `ccall(intr, llvmcall, ...)` cannot be
# used here: on older LLVM (Julia <= 1.11) the unknown name demotes to a runtime trap.
# A declaration passes through to the NVPTX back end on every version, but must spell
# out the attributes the loaded LLVM can't infer: `convergent`, plus `nomerge` to stop
# pre-17 SimplifyCFG from merging the calls across branches.
@device_function @llvmgenerated builder function cluster_barrier(::Val{barrier})::Nothing where {barrier}
    mod = current_module(builder)
    intr_name = "llvm.nvvm.barrier.cluster.$barrier"
    intr_typ = LLVM.FunctionType(LLVM.VoidType())
    intr = get!(mod.functions, intr_name) do
        f = LLVM.Function(mod, intr_name, intr_typ)
        for kind in (:convergent, :nomerge, :nounwind)
            push!(f.function_attributes, EnumAttribute(kind))
        end
        f
    end
    call!(builder, intr_typ, intr)
    nothing
end
for (fn, barrier) in ["cluster_arrive" => "arrive",
                      "cluster_wait"   => "wait"]
    @eval @device_function @inline function $(Symbol(fn))()
        require_sm_90()
        cluster_barrier($(Val(Symbol(barrier))))
    end
end
@device_function @inline function cluster_arrive_relaxed()
    # PTX ISA 7.8 only has the regular arrive, with stronger release semantics
    ptx_isa_version() >= sv"8.0" || return cluster_arrive()
    require_sm_90()
    cluster_barrier(Val(Symbol("arrive.relaxed")))
end

## memory fences

export threadfence, threadfence_block, threadfence_system

@device_functions begin

"""
    threadfence_block()

A memory fence that ensures that:
- All writes to all memory made by the calling thread before the call to `threadfence_block()`
  are observed by all threads in the block of the calling thread as occurring before all writes
  to all memory made by the calling thread after the call to `threadfence_block()`
- All reads from all memory made by the calling thread before the call to `threadfence_block()`
  are ordered before all reads from all memory made by the calling thread after the call to `threadfence_block()`.
"""
@inline threadfence_block() = UnsafeAtomics.fence(UnsafeAtomics.seq_cst, UnsafeAtomics.workgroup)

"""
    threadfence()

A memory fence that acts as [`threadfence_block`](@ref) for all threads in the block of the
calling thread and also ensures that no writes to all memory made by the calling thread after
the call to `threadfence()` are observed by any thread in the device as occurring before any
write to all memory made by the calling thread before the call to `threadfence()`.

Note that for this ordering guarantee to be true, the observing threads must truly observe the
memory and not cached versions of it, e.g., with atomic loads (`UnsafeAtomics.load`).
"""
@inline threadfence() = UnsafeAtomics.fence(UnsafeAtomics.seq_cst, UnsafeAtomics.device)

"""
    threadfence_system()

A memory fence that acts as [`threadfence_block`](@ref) for all threads in the block of the
calling thread and also ensures that all writes to all memory made by the calling thread
before the call to `threadfence_system()` are observed by all threads in the device,
host threads, and all threads in peer devices as occurring before all writes to all
memory made by the calling thread after the call to `threadfence_system()`.
"""
@inline threadfence_system() = UnsafeAtomics.fence(UnsafeAtomics.seq_cst, UnsafeAtomics.system)

end # @device_functions
