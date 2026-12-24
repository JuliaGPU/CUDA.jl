# Native printing: `print`, `println` and `show` to `stdout` or `stderr`, as asynchronous
# hostcalls. The device ships the values, and the host formats them with Julia's own
# `print` and `show` methods.

# Hostcall payloads are isbits. Symbols are not, but they are never freed, and device code
# cannot create one, so the address of a Symbol on the device is always that of a valid host
# object. (Symbols in device code are relocated when the kernel is linked, so this holds for
# cached kernels too.)
struct HostSymbol
    ptr::Ptr{Cvoid}
end

# A String constant in device code is the word its relocation holds, which the device can
# pass around like any value. Other Strings can end up in device code too (e.g. as a kernel
# argument), and those may be gone by the time the host prints. So the host doesn't read
# memory through the word: it looks it up among the String constants of the kernels it
# linked (see `link_kernel`).
struct HostString
    word::UInt
end

# the String constants of linked kernels, by the word their relocation holds. an immutable
# snapshot is swapped on registration, so the handler of a call reads it without locking.
mutable struct HostStrings
    Base.@atomic table::Dict{UInt,String}
end
const host_strings = HostStrings(Dict{UInt,String}())
const host_strings_lock = ReentrantLock()

function register_host_strings!(strings::Vector{Pair{UInt,String}})
    isempty(strings) && return
    @lock host_strings_lock begin
        table = Base.@atomic host_strings.table
        all(((word, _),) -> haskey(table, word), strings) && return
        new_table = copy(table)
        for (word, string) in strings
            new_table[word] = string
        end
        Base.@atomic host_strings.table = new_table
    end
    return
end

# hostcalls ship device pointers as `CuPtr`s; recreate the original pointer type. (Embedding
# the pointer itself would not do: some address spaces have narrower pointers on the device.)
struct HostPointer{T,AS}
    ptr::CuPtr{T}
end

hostvalue(x) = x
hostvalue(x::HostPointer{T,AS}) where {T,AS} = reinterpret(LLVMPtr{T,AS}, x.ptr)
hostvalue(x::HostSymbol) = unsafe_pointer_to_objref(x.ptr)::Symbol
hostvalue(x::HostString) = get(Base.@atomic(host_strings.table), x.word) do
    error("device code can only print Strings that are constants")
end

"""
    CuDeviceIO

The device-side stand-in for `stdout` or `stderr`: passing either to a kernel converts it to
a `CuDeviceIO`. `print`, `println` and `show` with a `CuDeviceIO` ship their arguments to the
host, which formats them with Julia's own methods and writes them to the stream (as it is
when the output is written, so `redirect_stdout` applies).
"""
struct CuDeviceIO <: IO
    handle::UInt8
end
const STDOUT_HANDLE = 0x01
const STDERR_HANDLE = 0x02

hoststream(io::CuDeviceIO) = io.handle == STDOUT_HANDLE ? stdout : stderr

# the host side, called in order for the calls of each device thread
host_output(f, io::CuDeviceIO, xs...) = f(hoststream(io), map(hostvalue, xs)...)

@inline devicevalue(x::Symbol) = HostSymbol(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x))
if GPUCompiler.supports_relocatable_ir()
    @inline devicevalue(x::String) =
        HostString(reinterpret(UInt, ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), x)))
else
    # without relocations (Julia 1.10), the host doesn't know the String constants of a
    # kernel. an overlay, because a host method can't refer to the device-only assertion.
    Base.Experimental.@overlay method_table @inline function devicevalue(x::String)
        GPUCompiler.@static_assert(false, "printing a String in device code requires Julia 1.11 or later; print a Symbol instead (`println(:done)`), or use `@cuprintln`")
    end
end
@inline devicevalue(x::LLVMPtr{T,AS}) where {T,AS} = HostPointer{T,AS}(reinterpret(CuPtr{T}, x))
@inline function devicevalue(x::T) where {T}
    GPUCompiler.@static_assert(isbitstype(T), "device code can only print isbits values, Symbols and String constants")
    return x
end

@inline function device_output(f, io::CuDeviceIO, xs...)
    @hostcall async=true host_output(f, io, map(devicevalue, xs)...)
    return
end

Base.Experimental.@overlay method_table @inline Base.print(io::CuDeviceIO, xs...) =
    device_output(print, io, xs...)
Base.Experimental.@overlay method_table @inline Base.println(io::CuDeviceIO, xs...) =
    device_output(println, io, xs...)
Base.Experimental.@overlay method_table @inline Base.show(io::CuDeviceIO, x) =
    device_output(show, io, x)

# Device code can't build Strings. Interpolation is where that is most likely to be tried,
# and it ends up here unless all parts are Strings, Symbols or characters.
Base.Experimental.@overlay method_table @inline function Base.print_to_string(xs...)
    GPUCompiler.@static_assert(false, "device code cannot build Strings; print the values as separate arguments instead, e.g. `println(\"x = \", x)` instead of `println(\"x = \$x\")`")
    return ""
end

# Base's methods without an IO argument print to `stdout`, which in device code reads as the
# device's stream; so does a kernel that names `stdout` or `stderr` itself.
GPUToolbox.Overlays.@binding_overlay method_table Base.stdout = CuDeviceIO(STDOUT_HANDLE)
GPUToolbox.Overlays.@binding_overlay method_table Base.stderr = CuDeviceIO(STDERR_HANDLE)
