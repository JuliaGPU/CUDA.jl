# [Overview](@id InstallationOverview)

The Julia CUDA stack only requires users to have a functional [NVIDIA
driver](https://www.nvidia.com/Download/index.aspx). It is not necessary to install the
[CUDA toolkit](https://developer.nvidia.com/cuda-downloads).



## Package installation

For most users, installing the latest tagged version of CUDA.jl will be sufficient. You can
easily do that using the package manager:

```
pkg> add CUDA
```

Or, equivalently, via the `Pkg` API:

```julia
julia> import Pkg; Pkg.add("CUDA")
```

In some cases, you might need to use the `main` version of this package, e.g., because it
includes a specific fix you need. CUDA.jl is developed as a monorepo of packages
(CUDACore, CUDATools and the library wrappers in `lib/`) that are released together, so you
need all of them at the same revision. On Julia 1.11 and later, the simplest way is to
start Julia from a checkout of the repository, whose `Project.toml` points to the
subpackages in the same tree:

```
$ git clone https://github.com/JuliaGPU/CUDA.jl
$ cd CUDA.jl
$ julia --project
pkg> instantiate
julia> using CUDA
```

To use the development version from another environment, or on Julia 1.10, which does not
support `[sources]` in `Project.toml`, develop the subpackages next to CUDA.jl itself:

```julia
julia> using Pkg
julia> cuda = "/path/to/CUDA.jl"
julia> Pkg.develop([PackageSpec(path=joinpath(cuda, dir)) for dir in
                    ["", "CUDACore", "CUDATools", "lib/cupti", "lib/nvml", "lib/cublas",
                     "lib/cusparse", "lib/cusolver", "lib/cufft", "lib/curand"]])
```

Add `lib/cudnn`, `lib/cutensor`, `lib/cutensornet` or `lib/custatevec` to that list if you
use those packages. The development version sometimes also requires unreleased versions of
other packages, like GPUCompiler.jl or GPUArrays.jl; these are recorded in the `[sources]`
section of the `Project.toml` files, and need to be added from their repositories too.



## Platform support

We support the same operating systems that NVIDIA supports: Linux and Windows, on x86_64
and (on Linux) aarch64. The main development platform, and the only CI system, is x86_64
Linux, so on other combinations there might be bugs. Refer to the [support
matrix](https://github.com/JuliaGPU/CUDA.jl#requirements) in the README for the level of
support per platform, CUDA version and device architecture.

### NVIDIA Jetson

Tegra-based systems (the Jetson series) are supported, and `Pkg.add("CUDA")` selects the
`cuda_platform=jetson` toolkit builds automatically. What you end up with depends on the
JetPack generation the board runs:

| Board (JetPack, L4T) | System CUDA | CUDA.jl uses |
|---|---|---|
| Jetson Nano, TX1, TX2 (JetPack 4, r32) | 10.2 | system driver, CUDA 10.2 artifacts |
| Xavier (JetPack 5, r35) | 11.4 | bundled CUDA 12.2 L4T driver, CUDA 12.5 artifacts |
| Orin (JetPack 6, r36) | 12.x | bundled CUDA 12.9 L4T driver, CUDA 12.9 artifacts (not validated on hardware) |
| Orin, Thor (JetPack 7, r39) | 13.x | system driver, CUDA 13.x artifacts |

On JetPack 5 and 6, `CUDA_Driver_jll` bundles NVIDIA's L4T forward-compatibility driver
for that kernel-mode driver generation, and only loads it after verifying that it
initializes and supports every device present. Set the `compat` preference on
`CUDA_Driver_jll` to `false` (or `JULIA_CUDA_USE_COMPAT=false`) to keep the system driver.

When upgrading an existing environment, run `Pkg.update()` to refresh the JLLs too.
The CUDA 10.2 library-search-path repair is in CUDA_Runtime_jll **0.24.4+2**; a manifest
that preserves an earlier build of 0.24.4 can miss it, since package compatibility bounds
do not distinguish JLL build suffixes.

For a hand-written driver preference, ensure its UUID appears in the active project's
`[extras]` table:

```toml
# Project.toml
[extras]
CUDA_Driver_jll = "4ee394cb-3365-5eb0-8335-949819d2adfc"
```

```toml
# LocalPreferences.toml
[CUDA_Driver_jll]
compat = false
```

`JULIA_CUDA_USE_COMPAT=false` also disables the compatibility driver, but does not
invalidate a toolkit selected in a previous session. If that toolkit requires the newer
driver, explicitly select a compatible toolkit with `CUDA.set_runtime_version!` and
restart Julia. For example, Xavier's system driver supports CUDA 11.8 artifacts, or use
`CUDA.set_runtime_version!(local_toolkit=true)` for the installed toolkit.

Jetson-specific caveats:

- NVIDIA's Jetson library redistributables only contain device code for the architectures
  of the JetPack generation they belong to. Xavier (sm_72) code disappears from cuBLAS in
  CUDA 12.6 and from all libraries in 12.8, so on Xavier the toolkit selection is capped
  at CUDA 12.5 even though `ptxas` would still target sm_72. Setting an explicit `version`
  preference bypasses that cap, and the vendor libraries will then fail with errors such
  as `CUBLAS_STATUS_ARCH_MISMATCH`.
- The libraries that ship separately from the toolkit follow the same pattern, which is
  why Xavier is marked best-effort in the README's support matrix. cuDNN's Jetson build
  targets Orin and newer: cuDNN 9.24 carries SASS for sm_75 through sm_90 and no PTX at
  all, so there is nothing for a sm_72 Xavier to run or to JIT, and CUDA.jl requires
  cuDNN 9.24 or newer. cuTENSOR is not published for Jetson by NVIDIA at all; on CUDA 13
  the aarch64 build is not platform-tagged, so Tegra boards can use it, but on CUDA 12 it
  is tagged for SBSA and does not apply to a Xavier. The core libraries work in both
  cases.
- Profiling and SASS reflection need extra permissions, see [Profiling on Tegra](@ref).



## NVIDIA driver

To use the Julia GPU stack, you need to install the NVIDIA driver for your system and GPU.
You can find [detailed instructions](https://www.nvidia.com/Download/index.aspx) on the
NVIDIA home page.

If you're using Linux you should always consider installing the driver through the package
manager of your distribution. In the case that driver is out of date or does not support
your GPU, and you need to download a driver from the NVIDIA home page, similarly prefer a
distribution-specific package (e.g., deb, rpm) instead of the generic runfile option.

If you are using a shared system, ask your system administrator on how to install or load
the NVIDIA driver. Generally, you should be able to find and use the CUDA driver library,
called `libcuda.so` on Linux, `libcuda.dylib` on macOS and `nvcuda64.dll` on Windows. You
should also be able to execute the `nvidia-smi` command, which lists all available GPUs you
have access to.

On some enterprise systems, CUDA.jl will be able to upgrade the driver for the duration of
the session (using CUDA's Forward Compatibility mechanism). This will be mentioned in the
`CUDA.versioninfo()` output, so be sure to verify that before asking your system
administrator to upgrade:

```
julia> CUDA.versioninfo()
CUDA toolchain:
- runtime 12.5.0, artifact installation
- driver 535.171.4 for CUDA 12.2, forward-compatible
- compiler 12.5.82, artifact installation
...
```

The same mechanism is used on JetPack 5 and 6 Jetson boards, see
[Platform support](@ref) above.

Finally, to be able to use all of the Julia GPU stack you need to have permission to profile
GPU code. On Linux, that means loading the `nvidia` kernel module with the
`NVreg_RestrictProfilingToAdminUsers=0` option configured (e.g., in `/etc/modprobe.d`).
Refer to the [following
document](https://developer.nvidia.com/nvidia-development-tools-solutions-ERR_NVGPUCTRPERM-permission-issue-performance-counters)
for more information.



## CUDA toolkit

The recommended way to use CUDA.jl is to let it automatically download an appropriate CUDA
toolkit. CUDA.jl will check your driver's capabilities, which versions of CUDA are available
for your platform, and automatically download an appropriate artifact containing all the
libraries that CUDA.jl supports.

If you *really* need to use a different CUDA toolkit, it's possible (but not recommended) to
load a different version, or even an installation from your local system. The runtime and
compiler are configured using `version` and `local` preferences on CUDA\_Runtime\_jll and
CUDA\_Compiler\_jll, but there is also a user-friendly API available in CUDA.jl.

### Specifying the CUDA version

You can choose which version to (try to) download and use by calling
`CUDA.set_runtime_version!`:

```
julia> using CUDA

julia> CUDA.set_runtime_version!(v"11.8")
[ Info: Configure the active project to use CUDA 11.8 from artifact sources; please re-start Julia for this to take effect.
```

This configures matching runtime and compiler artifacts. The preference is compatible with
other CUDA JLLs too: for example, `CUDNN_jll` will only select artifacts compatible with the
configured CUDA runtime.

`CUDA.set_runtime_version!` performs the following two actions:

1. Generates the following `LocalPreferences.toml` file in your active environment:

   ```
   [CUDA_Runtime_jll]
   version = "11.8"

   [CUDA_Compiler_jll]
   version = "11.8"
   ```

2. Ensures the following lines are in the `[extras]` section of your active `Project.toml`
   file so Preferences.jl can find both preferences:

   ```
   CUDA_Runtime_jll = "76a88914-d11a-5bdc-97e0-2f5a05c973a2"
   CUDA_Compiler_jll = "d1e2174e-dfdc-576e-b43e-73b79eb1aca8"
   ```

The JLL preferences can also be set independently, which is useful for testing compiler
releases while keeping the runtime fixed. Keep them within the same CUDA major because
runtime libraries link against compiler libraries with a major-versioned soname; a
mismatch shows up as a load failure while precompiling, e.g.

```
ERROR: LoadError: InitError: could not load library ".../lib/libcusolver.so"
libnvJitLink.so.12: cannot open shared object file: No such file or directory
```

On Julia before 1.13, setting only one of the two preferences by hand has the same
effect, because the other JLL does not notice and keeps the selection it cached earlier.
`CUDA.set_runtime_version!` configures both, and is the recommended way to change them.

CUDA 10.2 and 11 are supported on a best-effort basis: they are not covered by CI, and
not all functionality is available. Runtime and compiler artifacts are available for
every CUDA version CUDA.jl supports on Linux (x86_64 and Tegra aarch64) and Windows; on
other platforms, or for a version without artifacts, use a local toolkit as described
below.

### Using a local CUDA

To use a local installation, set the `local_toolkit` keyword argument to
`CUDA.set_runtime_version!`:

```
julia> using CUDA

julia> CUDA.versioninfo()
CUDA toolchain:
- runtime 11.8.0, artifact installation
...

julia> CUDA.set_runtime_version!(local_toolkit=true)
[ Info: Configure the active project to use the default CUDA from the local system; please re-start Julia for this to take effect.
```

Calling `CUDA.set_runtime_version!(local_toolkit=true)` generates the following `LocalPreferences.toml` file in
your active environment:

```
[CUDA_Runtime_jll]
local = "true"

[CUDA_Compiler_jll]
local = "true"
```

so that after re-launching Julia:

```
julia> using CUDA

julia> CUDA.versioninfo()
CUDA toolchain:
- runtime 11.8.0, local installation
...
```

The `local = "true"` preferences configure CUDA.jl to use discovery for the local runtime
and compiler and prevent downloading their artifacts. It may be useful to set them before
ever importing CUDA.jl, for example in a system-wide depot.

If CUDA.jl doesn't properly detect your local toolkit, it may be that certain libraries or
binaries aren't on a globally-discoverable path. For more information, run Julia with the
`JULIA_DEBUG` environment variable set to `CUDA_Runtime_Discovery`.

Note that using a local toolkit affects CUDA-related JLLs beyond CUDA\_Runtime\_jll and
CUDA\_Compiler\_jll. Packages that depend on those JLLs need to use
CUDA\_Runtime\_Discovery when the corresponding local preference is set.

### Disabling CUDA

To make an environment behave as if the system had no NVIDIA driver, call
`CUDA.set_runtime_version!(:none)`:

```
julia> using CUDA

julia> CUDA.set_runtime_version!(:none)
[ Info: Configure the active project to use no CUDA toolkit; please re-start Julia for this to take effect.
```

This sets `version = "none"` on both JLLs in `LocalPreferences.toml`. After restarting
Julia, no CUDA toolkit is selected or downloaded, `CUDA.functional()` returns `false`, and
JLLs of other packages that follow the toolkit selection use their CPU builds where they
have one. JLLs that only have CUDA builds are unavailable. This is useful to test the CPU
code paths of a package on a machine with a GPU, or to keep an environment from using CUDA
builds. Call `CUDA.reset_runtime_version!()` to undo it.

The preference applies to the whole environment.


### Passing flags to `ptxas`

To experiment with `ptxas` options, pass extra command-line flags to the `ptxas_flags`
keyword of `@cuda`, as a `Cmd` or a vector of strings:

```julia
@cuda ptxas_flags=`--warn-on-spills` kernel(args...)
```

`CUDA.code_sass` accepts the same keyword, and `@device_code_sass` shows the result of the
flags passed to the `@cuda` call it wraps. To use flags for every kernel, including those
compiled by other packages, set the `ptxas_flags` preference on CUDACore, which the
keyword then defaults to. It is a string, split into flags like a shell command line:

```toml
# LocalPreferences.toml
[CUDACore]
ptxas_flags = "--warn-on-spills --allow-expensive-optimizations true"
```

CUDA.jl reads the preference when it loads, so changing it takes a restart of Julia, and
recompiles CUDACore and the packages that depend on it. Flags that conflict with the ones CUDA.jl passes itself, like
`--gpu-name`, `--output-file`, `--compile-only` or `--maxrregcount` (use the `maxregs`
keyword instead), are not supported. An invalid flag makes `ptxas` fail, and the error
message lists the flags it received.


### Prebuilt kernel target (`juliac --trim`)

When building a trimmed executable or library with `juliac --trim`, CUDA.jl compiles
kernels to PTX without probing a GPU. By default it targets `sm_75` and PTX ISA `8.0`. To
override the target for the project being built, declare `CUDACore` in the project's
`[deps]` or `[extras]` and set the `prebuilt_arch` and `prebuilt_ptx` preferences on it:

```toml
# LocalPreferences.toml
[CUDACore]
prebuilt_arch = "sm_80"
prebuilt_ptx = "8.1"
```

Prebuilding uses LLVM's NVPTX back-end directly and skips `ptxas`, so non-default
`codegen` and `ptxas_flags` preferences aren't supported and make the build fail.


## Precompiling CUDA.jl without CUDA

CUDA.jl can be precompiled and imported on systems without a GPU or CUDA installation. This
simplifies the situation where an application optionally uses CUDA. However, when CUDA.jl
is precompiled in such an environment, it *cannot* be used to run GPU code. This is a
result of artifacts being selected at precompile time: without a CUDA driver, neither the
CUDA runtime nor the CUDA compiler artifacts are selected, so nothing is downloaded, and
kernels cannot be compiled.

In some cases, e.g. with containers or HPC log-in nodes, you may want to precompile CUDA.jl
on a system without CUDA, yet still want to have it download the necessary artifacts and/or
produce a precompilation image that can be used on a system with CUDA. This can be achieved
by informing CUDA.jl which CUDA toolkit to run time by calling `CUDA.set_runtime_version!`.

When using artifacts, that's as simple as e.g. calling `CUDA.set_runtime_version!(v"11.8")`,
and afterwards re-starting Julia and re-importing CUDA.jl in order to trigger precompilation
again and download the necessary artifacts. If you want to use a local CUDA installation,
you also need to set the `local_toolkit` keyword argument, e.g., by calling
`CUDA.set_runtime_version!(v"11.8"; local_toolkit=true)`. Note that the version specified
here needs to match what will be available at run time. In both cases, i.e. when using
artifacts or a local toolkit, the chosen version needs to be compatible with the available
driver.

The same caching applies in reverse: a session where the GPU is hidden (say,
`CUDA_VISIBLE_DEVICES=""`) selects a toolkit sized on the driver version alone, and that
selection stays in the JLL's precompilation cache afterwards, because nothing about the
project changed. This is visible on a Jetson that would otherwise adopt a
forward-compatibility driver: it keeps the smaller, system-driver-sized toolkit. Setting
or clearing a preference re-triggers selection, as does recompiling the JLLs by hand:

```julia
for (uuid, name) in (("76a88914-d11a-5bdc-97e0-2f5a05c973a2", "CUDA_Runtime_jll"),
                     ("d1e2174e-dfdc-576e-b43e-73b79eb1aca8", "CUDA_Compiler_jll"))
    Base.compilecache(Base.PkgId(Base.UUID(uuid), name))
end
```

All of the above is demonstrated in the Dockerfile that's part of the CUDA.jl repository.

### Shared depots

On clusters, log-in nodes often have no NVIDIA driver, while the compute nodes do, and
both use the same depot. Without a preference, the toolkit is selected for whichever node
precompiles first, and other packages' JLLs select their CUDA or CPU builds to match. That
choice then stays in the precompilation cache on every node: after precompiling on a
log-in node, the compute nodes use CPU builds, and CUDA.jl is not functional there.
CUDA_Runtime_jll warns when this happens.

Pin the toolkit instead, so that every node selects the same one, also without a driver.
For all users of a cluster, put the preferences in an environment on the load path, e.g.
`/opt/julia/site/Project.toml`:

```toml
[extras]
CUDA_Runtime_jll = "76a88914-d11a-5bdc-97e0-2f5a05c973a2"
CUDA_Compiler_jll = "d1e2174e-dfdc-576e-b43e-73b79eb1aca8"

[preferences.CUDA_Runtime_jll]
version = "13.0"

[preferences.CUDA_Compiler_jll]
version = "13.0"
```

and add it to the load path of every node, e.g. with
`JULIA_LOAD_PATH="@:/opt/julia/site:@stdlib"`. Choose a version that the compute nodes'
driver supports. Preferences of the active project take precedence, so users can still
override it with `CUDA.set_runtime_version!`.
