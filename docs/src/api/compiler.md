# Compiler

```@meta
CurrentModule = CUDACore
```

## Execution

The main entry-point to the compiler is the `@cuda` macro:

```@docs
@cuda
```

If needed, you can use a lower-level API that lets you inspect the compiled kernel:

```@docs
KernelCall
kernel_launch
rebind
cudaconvert
cufunction
AbstractKernel
HostKernel
version
maxthreads
registers
memory
```

Launch a compiled call with `kernel_launch(kernel, call; launch_kwargs...)`. Arguments
can be rebound immutably with `rebind(call, value, index)` before launching.
A call is only meant to be launched right away. To launch a kernel later or repeatedly, use
`@cuda launch=false` and call the resulting kernel with the arguments.

The PTX compilation target is identified by an `SMVersion`, constructed via the
`sm"..."` string macro:

```@docs
SMVersion
@sm_str
```

To plug in alternative compiler back-ends (e.g. cuTile.jl), `@cuda` dispatches
through a small protocol:

```@docs
AbstractBackend
LLVMBackend
DefaultBackend
kernel_convert
kernel_compile
```

Packages that need to intercept a launch as a whole, such as automatic-differentiation
rules, hook the function that `@cuda` expands to:

```@docs
kernel_pipeline
```


## Reflection

If you want to inspect generated code, you can use macros that resemble functionality from
the InteractiveUtils standard library:

```
@device_code_lowered
@device_code_typed
@device_code_warntype
@device_code_llvm
@device_code_ptx
@device_code_sass
@device_code
```

These macros are also available in function-form:

```
CUDA.code_typed
CUDA.code_warntype
CUDA.code_llvm
CUDA.code_ptx
CUDA.code_sass
```

For more information, please consult the GPUCompiler.jl documentation. Only the `code_sass`
functionality is actually defined in CUDA.jl:

```@meta
CurrentModule = CUDATools
```

```@docs
@device_code_sass
code_sass(::IO, ::Any, ::Any)
```
