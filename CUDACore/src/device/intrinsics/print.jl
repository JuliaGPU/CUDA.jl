# Native printing: `print`, `println` and `show` to `stdout` or `stderr`, as asynchronous
# hostcalls. The device ships the values, and the host formats them with Julia's own
# `print` and `show` methods.

# Hostcall payloads are isbits. Symbols are not, but they are never freed, and device code
# cannot create one, so the address of a Symbol on the device is always that of a valid host
# object. (Symbols in device code are relocated when the kernel is linked, so this holds for
# cached kernels too.) String literals travel as Symbols as well (see `literal_symbol`). `T`
# is the type of the value to recreate on the host.
struct HostSymbol{T<:Union{Symbol,String}}
    ptr::Ptr{Cvoid}
end
@inline HostSymbol(::Type{T}, sym::Symbol) where {T} =
    HostSymbol{T}(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), sym))

# hostcalls ship device pointers as `CuPtr`s; recreate the original pointer type. (Embedding
# the pointer itself would not do: some address spaces have narrower pointers on the device.)
struct HostPointer{T,AS}
    ptr::CuPtr{T}
end

hostvalue(x) = x
hostvalue(x::HostPointer{T,AS}) where {T,AS} = reinterpret(LLVMPtr{T,AS}, x.ptr)
hostvalue(x::HostSymbol{Symbol}) = unsafe_pointer_to_objref(x.ptr)::Symbol
hostvalue(x::HostSymbol{String}) = String(unsafe_pointer_to_objref(x.ptr)::Symbol)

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

@device_functions begin

# The Symbol with the contents of the string literal `s`. The compiler replaces calls whose
# argument is a literal by the Symbol (see `intern_string_literals!`); others fail to compile.
@noinline function literal_symbol(s::String)
    nonliteral_string()
    return Symbol(s)
end
# (a function of its own: `@static_assert` marks the function it is used in `@inline`)
@inline nonliteral_string() =
    GPUCompiler.@static_assert(false, "strings printed in device code must be literals, without NUL characters; print values as separate arguments, e.g. `println(\"x = \", x)` instead of `println(\"x = \$x\")`")

end # @device_functions

@inline devicevalue(x::Symbol) = HostSymbol(Symbol, x)
@inline devicevalue(x::String) = HostSymbol(String, literal_symbol(x))
@inline devicevalue(x::LLVMPtr{T,AS}) where {T,AS} = HostPointer{T,AS}(reinterpret(CuPtr{T}, x))
@inline function devicevalue(x::T) where {T}
    GPUCompiler.@static_assert(isbitstype(T), "device code can only print isbits values, Symbols and string literals")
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

# The forms without an IO argument print to `stdout`. Device code can't read the `stdout`
# global, so these replace Base's methods. Overlays that would also apply to calls with an IO
# argument would hide the methods for those IO types, so the first argument is restricted to
# types that aren't IO.
const PrintFirstArgument = Union{AbstractString, Symbol, AbstractChar, Number, Ptr, CuPtr,
                                 LLVMPtr, Tuple, NamedTuple, Nothing, Missing}
const device_stdout = CuDeviceIO(STDOUT_HANDLE)
Base.Experimental.@overlay method_table @inline Base.print() = nothing
Base.Experimental.@overlay method_table @inline Base.print(x::PrintFirstArgument, xs...) =
    print(device_stdout, x, xs...)
Base.Experimental.@overlay method_table @inline Base.println() = println(device_stdout)
Base.Experimental.@overlay method_table @inline Base.println(x::PrintFirstArgument, xs...) =
    println(device_stdout, x, xs...)
Base.Experimental.@overlay method_table @inline Base.show(x) = show(device_stdout, x)
