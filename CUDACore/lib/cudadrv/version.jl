# Version management

@public driver_version, runtime_version, set_runtime_version!, reset_runtime_version!, compiler_version,
        is_tegra, forward_compatible_driver

# because of this API call being used so frequently, we use a manual cache set in __init__
# (@memoize's lazy/thread-safe initialization is too expensive for this purpose)
const _driver_version = Ref{VersionNumber}()
function set_driver_version()
    version_ref = Ref{Cint}()
    cuDriverGetVersion(version_ref)
    major, ver = divrem(version_ref[], 1000)
    minor, patch = divrem(ver, 10)
    _driver_version[] = VersionNumber(major, minor, patch)
end

"""
    driver_version()

Returns the latest version of CUDA supported by the loaded driver. Throws an error if no
driver was loaded.
"""
function driver_version()
    # without a version, initialization has failed, so this reports why
    isassigned(_driver_version) || functional(true)
    _driver_version[]
end

"""
    runtime_version()

Returns the CUDA Runtime version.

On Linux, this calls `cudaRuntimeGetVersion`, which returns a compile-time constant baked
into the loaded `libcudart`. On Windows we instead read the cudart DLL's PE file version
directly, because NVIDIA's `cudaRuntimeGetVersion` there delegates to a driver-bundled
"hybrid" runtime and reports the driver's version rather than the loaded toolkit's.
"""
function runtime_version()
    @memoize begin
        @static if Sys.iswindows()
            # Read the cudart DLL's PE VS_FIXEDFILEINFO via Win32. NVIDIA encodes the
            # toolkit major.minor in the low 16 bits of dwFileVersionLS as a decimal MMm0
            # (e.g. 13010 → 13.1.0). The path is passed to the wide-character APIs: the
            # ANSI ones would interpret our UTF-8 as the system code page, failing on a
            # non-ASCII depot path (e.g. under a user directory with an accented name).
            path = Libdl.dlpath(libcudart)
            hver = Libdl.dlopen("version.dll")
            GetFileVersionInfoSizeW = Libdl.dlsym(hver, :GetFileVersionInfoSizeW)
            GetFileVersionInfoW     = Libdl.dlsym(hver, :GetFileVersionInfoW)
            VerQueryValueW          = Libdl.dlsym(hver, :VerQueryValueW)

            handle_ref = Ref{Culong}(0)
            sz = ccall(GetFileVersionInfoSizeW, Culong, (Cwstring, Ptr{Culong}), path, handle_ref)
            sz == 0 && error("GetFileVersionInfoSizeW returned 0 for $path")
            buf = Vector{UInt8}(undef, sz)
            ok = ccall(GetFileVersionInfoW, Cint, (Cwstring, Culong, Culong, Ptr{UInt8}), path, 0, sz, buf)
            ok == 0 && error("GetFileVersionInfoW failed for $path")

            info_ptr = Ref{Ptr{UInt8}}(C_NULL)
            len_ref  = Ref{Cuint}(0)
            ok = ccall(VerQueryValueW, Cint, (Ptr{UInt8}, Cwstring, Ptr{Ptr{UInt8}}, Ptr{Cuint}),
                       buf, "\\", info_ptr, len_ref)
            ok == 0 && error("VerQueryValueW failed for $path")

            # VS_FIXEDFILEINFO: dwSignature, dwStrucVersion, dwFileVersionMS, dwFileVersionLS, ...
            dwFileVersionLS = unsafe_load(reinterpret(Ptr{UInt32}, info_ptr[]), 4)
            encoded = Int(dwFileVersionLS & 0xffff)
            major, ver = divrem(encoded, 1000)
            minor, patch = divrem(ver, 10)
            VersionNumber(major, minor, patch)
        else
            v = Ref{Cint}()
            check() do
                @ccall libcudart.cudaRuntimeGetVersion(v::Ptr{Cint})::CUresult
            end
            major, ver = divrem(v[], 1000)
            minor, patch = divrem(ver, 10)
            VersionNumber(major, minor, patch)
        end
    end::VersionNumber
end

"""
    CUDA.set_runtime_version!([version::VersionNumber]; [local_toolkit::Bool])
    CUDA.set_runtime_version!(:none)

Configures the active project to use a specific CUDA runtime and compiler version from a
specific source.

If `local_toolkit` is set, the CUDA toolkit will be used from the local system, otherwise it
will be downloaded from an artifact source. In the case of a local toolkit, `version`
informs CUDA.jl which version that is (this may be useful if auto-detection fails). In the
case of artifact sources, `version` controls which version will be downloaded and used.

With `:none`, the project uses no CUDA toolkit, as on a system without an NVIDIA driver:
CUDA.jl is not functional, no toolkit is downloaded, and JLLs of other packages that follow
the CUDA toolkit selection pick their CPU builds where they have one. This is useful to test
CPU code paths on a machine with a GPU, or to keep an environment from using CUDA builds.

When not specifying either the `version` or the `local_toolkit` argument, the default
behavior will be used, which is to use the most recent compatible artifacts. Note that this
will override any Preferences that may be configured in a higher-up depot; to clear
preferences nondestructively, use
[`CUDACore.reset_runtime_version!`](@ref) instead.
"""
function set_runtime_version!(version::Union{Nothing,VersionNumber,Symbol}=nothing;
                              local_toolkit::Union{Nothing,Bool}=nothing)
    if version isa Symbol
        version === :none ||
            throw(ArgumentError("Invalid CUDA version $(repr(version)); expected a version number or `:none`"))
        local_toolkit === true &&
            throw(ArgumentError("`local_toolkit=true` cannot be combined with `:none`"))
    end

    # store stringified properties
    let version = version === :none ? "none" :
                  isnothing(version) ? nothing : "$(version.major).$(version.minor)"
        for jll in (CUDA_Runtime_jll, CUDA_Compiler_jll)
            Preferences.set_preferences!(jll, "version" => version; force=true)
        end
    end
    let local_toolkit = isnothing(local_toolkit) ? nothing : string(local_toolkit)
        for jll in (CUDA_Runtime_jll, CUDA_Compiler_jll)
            Preferences.set_preferences!(jll, "local" => local_toolkit; force=true)
        end
    end

    io = IOBuffer()
    print(io, "Configure the active project to use ")
    if version === :none
        print(io, "no CUDA toolkit")
    elseif version !== nothing
        print(io, "CUDA $(version.major).$(version.minor)")
    else
        print(io, "the default CUDA")
    end
    if local_toolkit !== nothing
        print(io, local_toolkit ? " from the local system" : " from artifact sources")
    end
    print(io, "; please re-start Julia for this to take effect.")
    @info String(take!(io))
end

"""
    CUDA.reset_runtime_version!()

Resets the CUDA version preferences in the active project to the default, which is to use
the most recent compatible artifacts, unless a higher-up depot has configured a different
preference. To force use of the default behavior for the local project, use
[`CUDACore.set_runtime_version!`](@ref) with no arguments.
"""
function reset_runtime_version!()
    for jll in (CUDA_Runtime_jll, CUDA_Compiler_jll)
        Preferences.delete_preferences!(jll, "version"; force=true)
        Preferences.delete_preferences!(jll, "local"; force=true)
    end
    @info "Reset CUDA.jl toolkit preference, please re-start Julia for this to take effect."
end

# CUDA_Runtime_jll bakes this preference into its toolkit selection, so reading it here
# agrees with that selection. (`===`, as comparing a value of any type using `==` is a dynamic
# call, which `juliac --trim` rejects)
runtime_disabled() = Preferences.load_preference(CUDA_Runtime_jll, "version") === "none"

"""
    compiler_version()

Returns the CUDA toolkit version that is used to provide the CUDA compiler (`ptxas`) and
other tools. The compiler is selected independently from the CUDA runtime, although
[`set_runtime_version!`](@ref) configures both to use the same version by default.

Derived by parsing `ptxas --version`.
"""
function compiler_version()
    @memoize begin
        CUDA_Compiler.is_available() ||
            error("""No CUDA compiler is available for the selected CUDA version and platform.
                     Select a version with matching artifacts using `CUDA.set_runtime_version!`,
                     or install a local toolkit and call
                     `CUDA.set_runtime_version!(local_toolkit=true)`.""")
        output = readchomp(`$(CUDA_Compiler.ptxas()::Cmd) --version`)
        m = match(r"release (\d+)\.(\d+),\s*V(\d+)\.(\d+)\.(\d+)", output)
        m === nothing && error("Could not parse `ptxas --version` output: $output")
        VersionNumber(parse(Int, m.captures[3]),
                      parse(Int, m.captures[4]),
                      parse(Int, m.captures[5]))
    end::VersionNumber
end


## helpers

"""
    forward_compatible_driver()

Whether the driver in use is a forward-compatibility driver bundled with
`CUDA_Driver_jll` instead of the system driver. Such drivers make a newer CUDA version
available on top of an older kernel-mode driver, and are shipped for data-center GPUs as
well as for the Tegra generations NVIDIA provides an L4T compatibility package for.
"""
forward_compatible_driver() =
    isdefined(CUDA_Driver_jll, :libcuda_compat) && libcuda == CUDA_Driver_jll.libcuda_compat
