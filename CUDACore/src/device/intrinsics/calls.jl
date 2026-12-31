# attributes on calls to instructions, and calls to NVVM intrinsics that support them
#
# Use `nvvm_call` for intrinsics that need attributes, or that Julia's LLVM may not know, which
# `ccall(..., llvmcall)` doesn't support. For inline PTX, use `@asmcall`.

# Attributes of instructions that all threads of a warp (or block) have to execute together.
# LLVM doesn't know that of inline PTX, nor of every intrinsic, and then sinks calls into
# divergent branches (`convergent`) or merges those in the arms of one (`nomerge`). They
# have to be on the call: attributes of the function that wraps it are lost by inlining.
#
# Functions that make such calls have to be inlined up to the branch: LLVM doesn't know that a
# function is collective because its body is, and still moves or merges calls to it.
#
#     @asmcall("...", "...", true, ...; attributes=collective)
#     nvvm_call(Val(name), Val(collective), ...)
const collective = (:convergent, :nomerge, :nounwind)

# whether a type stands for multiple operands or results: Tuples do, except for those of
# `VecElement`s, which are an LLVM vector
ismultiple(@nospecialize(T)) = T <: Tuple && !(T <: Tuple{Vararg{VecElement}})

# the type that intrinsics use for a scalar or vector type
function operand_type(T)
    @nospecialize
    if T <: LLVMPtr
        # where LLVM has typed pointers, Julia lowers every `LLVMPtr` to an `i8*`
        LLVM.PointerType(convert(LLVMType, eltype(T)), T.parameters[2])
    else
        convert(LLVMType, T)
    end
end

function lower_operand(builder, T, arg)
    @nospecialize
    if arg isa Val
        ConstantInt(operand_type(T), convert(T, typeof(arg).parameters[1]))
    elseif T <: LLVMPtr
        bitcast!(builder, arg, operand_type(T))
    else
        arg
    end
end

function emit_nvvm_call(builder, name, attributes, rettyp, argtyp, args...)
    @nospecialize
    name, attributes = typeof(name).parameters[1], typeof(attributes).parameters[1]

    # LLVM returns multiple results as a struct, but Julia lowers most Tuples to an array
    results = ismultiple(rettyp) ? collect(Any, rettyp.parameters) : Any[rettyp]
    T_results = LLVMType[convert(LLVMType, T) for T in results]
    ft = LLVM.FunctionType(length(results) == 1 ? T_results[1] : LLVM.StructType(T_results),
                           LLVMType[operand_type(T) for T in argtyp.parameters])

    f = LLVM.Function(current_module(builder), String(name), ft)
    operands = Value[lower_operand(builder, T, arg) for (T, arg) in zip(argtyp.parameters, args)]
    call = call!(builder, ft, f, operands)
    for attribute in attributes
        push!(call.function_attributes, EnumAttribute(attribute))
    end

    rettyp === Nothing && return nothing
    ismultiple(rettyp) || return call
    ret = UndefValue(convert(LLVMType, rettyp))
    for i in eachindex(results)
        val = length(results) == 1 ? call : extract_value!(builder, call, i - 1)
        ret = insert_value!(builder, ret, val, i - 1)
    end
    return ret
end

"""
    nvvm_call(Val(name), Val(attributes), rettyp, argtyp, args...)

Call the NVVM intrinsic `name`, a `Symbol`, with LLVM `attributes` on the call: a tuple of
`Symbol`s, e.g. `collective`.

The arguments are converted to the types in the tuple type `argtyp`, and integers in a `Val` are
passed as immediates. A `Tuple` in `argtyp` stands for as many operands as it has elements, and as
`rettyp` for as many results. `Tuple`s of `VecElement`s are a single value, an LLVM vector.

The back-end has to support the intrinsic, but Julia's LLVM doesn't need to know it. If it
does, the types have to match its definition. The name includes the suffixes of overloaded
types, e.g. `.v2f32`. For pointers that is only the address space (`.p1`), without the element
type that older versions of LLVM add.
"""
@device_function @generated function nvvm_call(name::Val, attributes::Val, ::Type{rettyp},
                                               ::Type{argtyp}, args...) where {rettyp, argtyp}
    length(args) == length(argtyp.parameters) ||
        throw(ArgumentError("got $(length(args)) arguments for types $argtyp"))

    # `Val`s are bound to their value in the emitter, other arguments are converted like
    # `ccall` does. Tuples of operands are expanded here, because callers can't: splatting
    # more than 32 elements allocates.
    types, argtypes, argexprs = Any[], Any[], Any[]
    converted(T, ex) = :(Base.unsafe_convert($T, Base.cconvert($T, $ex)))
    for (i, (T, arg)) in enumerate(zip(argtyp.parameters, args))
        if arg <: Val
            push!(types, T)
            push!(argtypes, arg)
            push!(argexprs, nothing)
        elseif ismultiple(T)
            append!(types, T.parameters)
            append!(argtypes, T.parameters)
            append!(argexprs, [converted(S, :(args[$i][$j])) for (j, S) in enumerate(T.parameters)])
        else
            push!(types, T)
            push!(argtypes, T)
            push!(argexprs, converted(T, :(args[$i])))
        end
    end
    generate_llvmcall(emit_nvvm_call, rettyp,
                      Tuple{name, attributes, Type{rettyp}, Type{Tuple{types...}}, argtypes...},
                      nothing, nothing, nothing, nothing, argexprs...)
end
