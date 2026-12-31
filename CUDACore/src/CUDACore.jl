module CUDACore

# names marked `@public`, for the Julia 1.10 path of the CUDA.jl package
const PUBLIC_NAMES = Symbol[]

using GPUToolbox: @public
export @public

using GPUCompiler
using GPUCompiler: InvalidIRError, KernelError
@public InvalidIRError, KernelError

using GPUArrays
using GPUArrays: allowscalar, @allowscalar
@public allowscalar, @allowscalar

using GPUToolbox
using GPUToolbox: Callback, parse_launch_macro, partition_kwargs
@public i32

using NVML: NVML, is_tegra
import NVML: name, uuid

using LLVM, LLVM.IR, LLVM.Build
using LLVM.Interop
using Core: LLVMPtr

import KernelInterface
import KernelInterface as KI

using Adapt: Adapt, adapt, WrappedArray

using LinearAlgebra

using BFloat16s: BFloat16


using LLVMLoopInfo

import ScopedValues

using UnsafeAtomics: UnsafeAtomics

using CUDA_Driver_jll

import CUDA_Runtime_jll
const local_toolkit = CUDA_Runtime_jll.host_platform["cuda_local"] == "true"
if local_toolkit
    using CUDA_Runtime_Discovery
    const CUDA_Runtime = CUDA_Runtime_Discovery
else
    using CUDA_Runtime_jll
    const CUDA_Runtime = CUDA_Runtime_jll
end

import Preferences
import CUDA_Compiler_jll
const local_compiler = CUDA_Compiler_jll.host_platform["cuda_local"] == "true"

if local_compiler
    # (not `using`: with the runtime from the JLL, both would export the same names)
    import CUDA_Runtime_Discovery
    const CUDA_Compiler = CUDA_Runtime_Discovery
else
    const CUDA_Compiler = CUDA_Compiler_jll
end

import NVPTX_LLVM_Backend_jll
import NVVM

using Libdl

using Printf

using PrecompileTools

# Julia has several notions of `sizeof`
# - Base.sizeof is the size of an object in memory
# - Base.aligned_sizeof is the size of an object in an array/inline alloced
# Both of them are equivalent for immutable objects, but differ for mutable singtons and Symbol
# We use `aligned_sizeof` since we care about the size of a type in an array
@generated function aligned_sizeof(::Type{T}) where T
    return :($(Base.aligned_sizeof(T)))
end

## source code includes

include("pointer.jl")

# core utilities
include("utils/call.jl")
include("utils/reclaim.jl")
include("utils/cache.jl")
include("utils/task_handle.jl")
include("utils/struct_size.jl")
include("../lib/cudadrv/CUDAdrv.jl")

# essential stuff
include("initialization.jl")
include("compiler/sm.jl")
include("compatibility.jl")
include("logging.jl")

# device functionality (needs to be loaded first, because of generated functions)
include("device/utils.jl")
include("device/pointer.jl")
include("device/array.jl")
include("device/intrinsics.jl")
include("device/runtime.jl")
include("device/texture.jl")
include("device/random.jl")
include("device/quirks.jl")

# array essentials
include("memory.jl")
include("resources.jl")
include("array.jl")
include("refpointer.jl")

# compiler implementation
include("compiler/compilation.jl")
include("compiler/execution.jl")
include("compiler/prebuilt.jl")
include("compiler/exceptions.jl")
include("hostcall.jl")

# graphs
include("graph.jl")

# array implementation
include("utilities.jl")
include("texture.jl")

# integrations and specialized functionality
include("broadcast.jl")
include("reduction.jl")
include("iterator.jl")

# shared library types
include("complex.jl")
include("library_types.jl")

# KernelInterface
include("CUDAKernels.jl")
import .CUDAKernels: CUDABackend
export CUDABackend

include("precompile.jl")

end
