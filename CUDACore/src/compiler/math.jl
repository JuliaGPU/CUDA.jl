# LLVM math intrinsics that NVPTX can't select, and the libdevice functions to call instead
const MATH_INTRINSICS = Dict("llvm.$op" => op for op in
    (:exp, :exp2, :exp10, :log, :log2, :log10, :pow, :powi, :sin, :cos, :sincos, :tan,
     :asin, :acos, :atan, :atan2, :sinh, :cosh, :tanh))

# libdevice has a fast version of these, for Float32. Its `__nv_fast_powf` isn't listed because
# it returns NaN for negative bases, even with an integer exponent.
const FAST_LIBDEVICE_MATH = (:exp, :exp10, :log, :log2, :log10, :sin, :cos, :sincos, :tan)

const HALF_MATH = (:exp, :exp2, :exp10, :log, :log2, :log10)

# Call the libdevice function for `op`, and return a tuple with its results.
function call_libdevice!(builder, op, typ, args, fast)
    single = typ isa LLVM.FloatType
    name = "__nv_" * (single && fast && op in FAST_LIBDEVICE_MATH ? "fast_" : "") *
           string(op) * (single ? "f" : "")
    op === :sincos || return (GPUCompiler.call_declared!(builder, name, typ, args),)

    entry = first(builder.insert_block.parent.blocks)
    sine, cosine = @dispose allocas=IRBuilder() begin
        position!(allocas, LLVM.before(first(entry.instructions)))
        alloca!(allocas, typ), alloca!(allocas, typ)
    end
    GPUCompiler.call_declared!(builder, name, LLVM.VoidType(), LLVM.Value[args..., sine, cosine])
    return load!(builder, typ, sine), load!(builder, typ, cosine)
end

function call_half_math!(builder, op, typ, arg)
    # depending on its version, Julia represents BFloat16 as `bfloat` or `i16`
    T = typ isa LLVM.HalfType ? Float16 : BFloat16
    abi_type = convert(LLVMType, T)
    abi_arg = bitcast!(builder, arg, abi_type)
    name = "__cuda_$(op)_$(GPUCompiler.type_suffix(typ))"
    result = GPUCompiler.call_declared!(builder, name, abi_type, LLVM.Value[abi_arg])
    return bitcast!(builder, result, typ)
end

function lower_math_call!(builder, call, op)
    args = LLVM.Value[call.arguments...]
    typ = first(args).value_type
    if op === :powi && last(args).value_type != LLVM.Int32Type()
        error("llvm.powi is only supported with a 32-bit exponent")
    end

    half = typ isa Union{LLVM.HalfType,LLVM.BFloatType}
    half && op in HALF_MATH && return call_half_math!(builder, op, typ, only(args))

    # compute other half-precision operations in single precision
    wide_type = half ? LLVM.FloatType() : typ
    if half
        args = LLVM.Value[arg.value_type == typ ? fpext!(builder, arg, wide_type) : arg
                          for arg in args]
    end
    results = call_libdevice!(builder, op, wide_type, args, call.fast_math.afn)
    if half
        results = map(result -> fptrunc!(builder, result, typ), results)
    end

    op === :sincos || return only(results)
    pair = PoisonValue(call.value_type)
    for (i, result) in enumerate(results)
        pair = insert_value!(builder, pair, result, i - 1)
    end
    return pair
end

function GPUCompiler.legalize_device_ir!(@nospecialize(job::AnyCUDAJob), mod::LLVM.Module)
    ops = GPUCompiler.intrinsic_table(MATH_INTRINSICS)
    for f in collect(mod.functions)
        isdeclaration(f) && continue
        GPUCompiler.scalarize_vector_calls!((call, intrinsic) -> haskey(ops, intrinsic), f)
        GPUCompiler.lower_intrinsic_calls!(f) do builder, call, intrinsic
            haskey(ops, intrinsic) ? lower_math_call!(builder, call, ops[intrinsic]) : nothing
        end
    end
    return
end
