# Debugging

Even if your kernel executes, it may be computing the wrong values, or even error at run
time. To debug these issues, both CUDA.jl and the CUDA toolkit provide several utilities.
These are generally low-level, since we generally cannot use the full extend of the Julia
programming language and its tools within GPU kernels.


## Adding output statements

The easiest, and often reasonably effective way to debug GPU code is to visualize
intermediary computations using output functions. Kernels can call `print`, `println` and
`show` to print text and values, which are formatted on the host (see [Standard
output](@ref)). CUDA.jl also provides several macros that facilitate this style of
debugging:

- `@cushow` (like `@show`): to visualize an expression, its result, and return that value.
  This makes it easy to wrap expressions without disturbing their execution.
- `@cuprintln` (like `println`): to print text and values. This macro does support string
  interpolation, but the types it can print are restricted to C primitives.

The `@cuassert` macro (like `@assert`) can also be useful to find issues and abort execution.


## Stack trace information

Exceptions in device code are reported with a stack trace. For example, given the following
out-of-bounds access:

```julia
julia> function kernel(a)
         a[threadIdx().x] = 0
         return
       end
kernel (generic function with 1 method)

julia> @cuda threads=2 kernel(CuArray([1]))
```

When the kernel has finished, the next synchronization reports the exception, naming the
thread that threw it:

```
julia> synchronize()
ERROR: KernelException: BoundsError during kernel execution on thread (2, 1, 1) in block (1, 1, 1) of device NVIDIA GeForce RTX 5080: Out-of-bounds array access
Stacktrace:
 [1] throw_boundserror at /home/tim/Julia/pkg/CUDA/CUDACore/src/device/quirks.jl:43
 [2] throw_boundserror at /home/tim/Julia/pkg/CUDA/CUDACore/src/device/quirks.jl:45
 [3] setindex! at /home/tim/Julia/pkg/CUDA/CUDACore/src/device/array.jl:212
 [4] kernel at REPL[1]:2
```

The kernel only records which of its throw sites threw, and by which thread; the host looks
up the rest, so stack traces don't make kernels slower. This also means that the trace can't
tell how the kernel got to a function that isn't inlined, like the one that throws a
`BoundsError`. If the kernel calls it from several places, the trace lists them (up to four):

```
julia> function kernel(a, b)
         x = b[threadIdx().x]
         a[threadIdx().x] = x
         return
       end

julia> @cuda threads=2 kernel(CuArray([1]), CuArray([1]))

julia> synchronize()
ERROR: KernelException: BoundsError during kernel execution on thread (2, 1, 1) in block (1, 1, 1) of device NVIDIA GeForce RTX 5080: Out-of-bounds array access
Stacktrace:
 [1] throw_boundserror at /home/tim/Julia/pkg/CUDA/CUDACore/src/device/quirks.jl:43
Called from one of:
  - throw_boundserror at /home/tim/Julia/pkg/CUDA/CUDACore/src/device/quirks.jl:45
    getindex at /home/tim/Julia/pkg/CUDA/CUDACore/src/device/array.jl:208
    kernel at REPL[5]:2
  - throw_boundserror at /home/tim/Julia/pkg/CUDA/CUDACore/src/device/quirks.jl:45
    setindex! at /home/tim/Julia/pkg/CUDA/CUDACore/src/device/array.jl:212
    kernel at REPL[5]:3
```

At debug level 0 (`@cuda debug_level=0`, or passing `-g0` to `julia`), the kernel doesn't
identify the throw site, and the exception only names the thread:

```
julia> @cuda threads=2 debug_level=0 kernel(CuArray([1]))

julia> synchronize()
ERROR: KernelException: exception thrown during kernel execution on thread (2, 1, 1) in block (1, 1, 1) of device NVIDIA GeForce RTX 5080
For more details, launch the kernel with `@cuda debug_level=1` or run Julia with -g1.
```


## Debug info and line-number information

The debug level also determines the debug info emitted in the CUDA module. On debug level 1,
which is the default setting if unspecified, CUDA.jl emits line number information
corresponding to `nvcc -lineinfo`. This information does not hurt performance, and is used by
a variety of tools, such as Nsight Compute, to relate instructions to source code.

To emit the debug info that `cuda-gdb` needs, as `nvcc -G` does, compile the kernel at debug
level 2, by passing `debug_level=2` to `@cuda` or by starting Julia with the flag `-g2`. This
disables optimizations, so expect the kernel to run a lot slower. Support for emitting
PTX-compatible debug info is a recent addition to the NVPTX LLVM back-end, so it's possible
this information is incorrect or otherwise affects compilation.

!!! warning

    Due to bugs in `ptxas`, you need CUDA 11.5 or higher for debug info support.

To disable all debug info emission, use `debug_level=0` or start Julia with the flag `-g0`.
On Julia 1.10, `@cuda debug_level` can't bring back source locations, and thus line numbers and
stack traces, in a session that was started with `-g0`.


## `compute-sanitizer`

To debug kernel issues like memory errors or race conditions, you can use CUDA's `compute-sanitizer` tool. Refer to the [manual](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#using-compute-sanitizer) for more information.

To use `compute-sanitizer`, you need to install the `CUDA_SDK_jll` package in your environment first.

To spawn a new Julia session under `compute-sanitizer`:
```
julia> using CUDA_SDK_jll

# Get location of compute_sanitizer executable
julia> compute_sanitizer = joinpath(CUDA_SDK_jll.artifact_dir, "cuda/compute-sanitizer/compute-sanitizer")
.julia/artifacts/feb6b469b6047f344fec54df2619d65f6b704bdb/cuda/compute-sanitizer/compute-sanitizer

# Recommended options for use with Julia and CUDA.jl
julia> options = ["--launch-timeout=0", "--target-processes=all", "--report-api-errors=no"]
3-element Vector{String}:
 "--launch-timeout=0"
 "--target-processes=all"
 "--report-api-errors=no"

# Run the executable with Julia
julia> run(`$compute_sanitizer $options $(Base.julia_cmd())`)
========= COMPUTE-SANITIZER
julia> using CUDA

julia> CuArray([1]) .+ 1
1-element CuArray{Int64, 1, CUDACore.DeviceMemory}:
 2

julia> exit()
========= ERROR SUMMARY: 0 errors
Process(`.julia/artifacts/feb6b469b6047f344fec54df2619d65f6b704bdb/cuda/compute-sanitizer/compute-sanitizer --launch-timeout=0 --target-processes=all --report-api-errors=no julia`, ProcessExited(0))
```

By default, `compute-sanitizer` launches the `memcheck` tool, which is great for dealing with
memory issues. Other tools can be selected with the `--tool` argument, e.g., to find thread
synchronization hazards use `--tool synccheck`, `racecheck` can be used to find shared memory
data races, and `initcheck` is useful for spotting uses of uninitialized device memory.


## `cuda-gdb`

To debug Julia code, you can use the CUDA debugger `cuda-gdb`. When using this tool, it is
recommended to enable Julia debug mode 2 so that debug information is emitted. Do note that
the DWARF info emitted by Julia is currently insufficient to e.g. inspect variables, so the
debug experience will not be pleasant.

If you encounter the `CUDBG_ERROR_UNINITIALIZED` error, ensure all your devices are
supported by `cuda-gdb` (e.g., Kepler-era devices aren't). If some aren't, re-start Julia
with `CUDA_VISIBLE_DEVICES` set to ignore that device.
