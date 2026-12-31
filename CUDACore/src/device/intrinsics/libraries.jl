# Calling functions from libraries of device code

@public DeviceLibrary, DeviceCode, device_code, @devicecall

"""
    DeviceLibrary

Supertype of libraries of device code that kernels can call functions from with
[`@devicecall`](@ref): code that isn't written in Julia, e.g. LTO-IR, PTX or a fatbin.

A library is a singleton type, whose instance identifies it. It provides its code for a
target architecture with a method of [`device_code`](@ref), which runs when compiling a
kernel that calls into the library, and can generate the code on demand:

```julia
struct MathLibrary <: CUDA.DeviceLibrary end
const math = MathLibrary()

const math_ltoir = joinpath(@__DIR__, "math.ltoir")
CUDA.device_code(::MathLibrary, arch) = CUDA.DeviceCode(:ltoir, read(math_ltoir))
```

Because the type identifies the library, compiled kernels are reused as long as it stays the
same, also across sessions when they are precompiled: changing the code of a library, e.g.
replacing its file or redefining `device_code`, doesn't recompile kernels that call into it.
Give a library whose code changes a new type, e.g. with a type parameter.

`device_code` may be called concurrently, by tasks compiling different kernels, and for every
kernel that calls into the library: a library that generates its code should cache it.

Linking code from libraries requires nvJitLink, which the CUDA toolkits from the JLLs
provide.
"""
abstract type DeviceLibrary end

"""
    DeviceCode(format::Symbol, data)

Device code in one of the formats that libraries can provide:

- `:ltoir`: LTO-IR, e.g. from libNVVM, NVRTC with `-dlto`, or `nvcc -dlto`;
- `:ptx`: PTX assembly;
- `:cubin`: a relocatable cubin, e.g. from `ptxas --compile-only`;
- `:fatbin`: a fatbin containing PTX or cubins.

Kernels compiled with `codegen=:nvvm` are optimized together with the LTO-IR of libraries,
which can inline the functions they call. Code in the other formats, or called from kernels
compiled with LLVM's NVPTX back-end, is called as separate functions.

Functions in LTO-IR can call functions from libraries in the other formats. The other way
around, when the kernel is compiled with `codegen=:nvvm`, functions and variables in LTO-IR
that only those libraries use are removed, unless they are marked as used, e.g. with
`__attribute__((used))` in CUDA C++.

Code that uses the device runtime, e.g. to launch kernels, needs it linked with
`@cuda rdc=true` when it comes as a cubin or a fatbin, or as LTO-IR in a kernel compiled with
LLVM's NVPTX back-end.
"""
struct DeviceCode
    format::Symbol
    data::Vector{UInt8}

    function DeviceCode(format::Symbol, data::AbstractVector{UInt8})
        format in (:ltoir, :ptx, :cubin, :fatbin) ||
            throw(ArgumentError("unknown device code format $(repr(format)); expected :ltoir, :ptx, :cubin or :fatbin"))
        new(format, Vector{UInt8}(data))
    end
end
DeviceCode(format::Symbol, data::AbstractString) = DeviceCode(format, codeunits(String(data)))

"""
    device_code(lib::DeviceLibrary, arch::SMVersion) -> DeviceCode

The code of the library of device code `lib` for the architecture `arch`, e.g. `sm_120a`.
Called when compiling a kernel that calls into `lib`; see [`DeviceLibrary`](@ref).
"""
function device_code end

"""
    @devicecall lib.name(arg1::T1, arg2::T2, ...)::R

Call the function `name` from the library of device code `lib` (see [`DeviceLibrary`](@ref))
in a kernel, like `@ccall` calls a function from a shared library on the host. The function
is called with the argument types `T1`, `T2`, ... and return type `R`, as declared in LLVM IR.
That matches the C calling convention for pointers, `Cvoid`, and integers and floating-point
numbers of 32 or 64 bits. Other types, e.g. structs passed by value or narrower integers,
may be passed differently than C code expects.

Arguments are converted as by `ccall`, and additionally:

- device arrays, e.g. in shared memory, and `LLVMPtr`s are passed as generic pointers when
  the argument type is a `Ptr`;
- a value passed for an argument of type `Ref{T}` is copied to the stack for the duration of
  the call, and the function gets a pointer to that copy, so changes to it are lost. To pass
  memory the function writes to, use an argument of type `Ptr{T}`.

```julia
function kernel(y, x)
    i = threadIdx().x
    y[i] = CUDA.@devicecall math.square(x[i]::Float32)::Float32
    return
end
```
"""
macro devicecall(ex)
    usage = "expected `@devicecall lib.name(args::T...)::R`"
    Meta.isexpr(ex, :(::), 2) || throw(ArgumentError(usage))
    call, rettype = ex.args
    Meta.isexpr(call, :call) || throw(ArgumentError(usage))
    callee = call.args[1]
    (Meta.isexpr(callee, :., 2) && callee.args[2] isa QuoteNode) ||
        throw(ArgumentError(usage))
    lib, name = callee.args[1], callee.args[2].value
    args = map(call.args[2:end]) do arg
        Meta.isexpr(arg, :(::), 2) ||
            throw(ArgumentError("argument `$arg` of `@devicecall` lacks a type annotation"))
        arg.args
    end
    values = [esc(value) for (value, _) in args]
    types = [esc(type) for (_, type) in args]
    return :(devicecall($(esc(lib)), $(Val(name)), $(esc(rettype)),
                        Tuple{$(types...)}, $(values...)))
end

@device_function @generated function devicecall(lib::DeviceLibrary, ::Val{name},
                                                ::Type{rettype}, ::Type{argtypes},
                                                args...) where {name,rettype,argtypes}
    types = Any[argtypes.parameters...]
    length(types) == length(args) ||
        return :(throw(ArgumentError($("$name takes $(length(types)) arguments, but $(length(args)) were given"))))
    body = Expr(:block)
    values = Any[]
    for (i, (T, arg)) in enumerate(zip(types, args))
        value = :(args[$i])
        if T <: Ptr && (arg <: CuDeviceArray || arg <: LLVMPtr)
            # (generic pointers, as C code takes them)
            value = :(reinterpret($T, addrspacecast(LLVMPtr{eltype($T),AS.Generic},
                                                     $(arg <: LLVMPtr ? value : :(pointer($value))))))
        elseif T <: Ref && !(T <: Ptr) && !(arg <: Union{Ptr,LLVMPtr,CuDeviceArray,Ref})
            # a value passed by reference lives on the stack for the duration of the call
            S = T.parameters[1]
            slot = gensym("slot")
            push!(body.args, :($slot = GPUCompiler.alloca($S, Val(1), Val(AS.Generic))),
                             :(unsafe_store!($slot, convert($S, $value))))
            value = :(reinterpret(Ptr{$S}, $slot))
            types[i] = Ptr{S}
        end
        push!(values, value)
    end
    push!(body.args, :(GPUCompiler.external_call(lib, Val($(QuoteNode(name))), rettype,
                                                 Tuple{$(types...)}, $(values...))))
    return body
end
