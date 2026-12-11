if capability(device()) >= v"7.0"

using CUDA.WMMA

using BFloat16s: BFloat16

# Julia 1.11's LLVM can't select vectorized BFloat16 conversions when targeting a CPU with
# AVX512-BF16 (Zen 4+, Cooper Lake, Sapphire Rapids), aborting the process when compiling
# host code like `Float32.(::Array{BFloat16})`. Worked around in 1.12.7 (JuliaLang/julia#62676).
const host_bf16_broken = v"1.11" <= VERSION < v"1.12" && Sys.ARCH === :x86_64 &&
    Base.BinaryPlatforms.CPUID.test_cpu_feature(Base.BinaryPlatforms.CPUID.JL_X86_avx512bf16)

map_ptx_to_jl_frag = Dict(
                            "u8"  => reinterpret(Int32, UInt8(42) * ones(UInt8, 4))[1],
                            "s8"  => reinterpret(Int32, UInt8(42) * ones(UInt8, 4))[1],
                            "u32" => UInt32(42),
                            "s32" => Int32(42),
                            "f16" => ntuple(i -> VecElement{Float16}(42), 2),
                            "bf16" => reinterpret(UInt32, fill(BFloat16(42), 2))[1],
                            "f32" => Float32(42),
                            "f64" => Float64(42)
                            )
# Return specific matrix shape given operation configuration
function get_array_shape(mat, mnk, layout)
    if !(mat in ["a","b","c","d"])
        error("Invalid matrix type: $mat")
    end
    if !(layout in ["col", "row"])
        error("Invalid layout: $layout")
    end
    # For C and D matrices
    shape = (mnk[1], mnk[2])
    if mat == "a" # MxK
        shape = (mnk[1], mnk[3])
    elseif mat == "b" # KxN
        shape = (mnk[3], mnk[2])
    end
    return layout=="col" ? shape : reverse(shape)
end
################################################################################

@testset "LLVM intrinsics" begin
    @testset "llvm_wmma_load" begin
        @testset "$(mat)_$(layout)_m$(mnk[1])n$(mnk[2])k$(mnk[3])$(addr_space)_$(elem_type)" for op in CUDA.WMMA.all_ldst_ops,
            layout in ["row", "col"],
            mnk in op[1],
            mat in op[2],
            elem_type in op[3],
            addr_space in ["", "_global", "_shared"],
            stride in ["stride"]

            if mat == "d"
                continue
            end

            # Skip integer WMMA on older devices
            if capability(device()) < v"7.2" && (startswith(elem_type, "s") ||
                                                 startswith(elem_type, "u"))
                continue
            end
            # Skip BFloat16 WMMA on pre-Ampere devices, or when the host can't verify it
            if (capability(device()) < v"8.0" || host_bf16_broken) && elem_type == "bf16"
                continue
            end
            # Skip Float64 WMMA (m8n8k4) on pre-Ampere devices
            if capability(device()) < v"8.0" && elem_type == "f64"
                continue
            end

            shape = CUDA.WMMA.get_hl_shape(mnk[1], mnk[2], mnk[3])

            # Type-dependent variables
            array_ty = CUDA.WMMA.map_ptx_to_jl_array[elem_type]
            expected = map_ptx_to_jl_frag[elem_type]

            # Address-space dependent variables
            do_shared_test = (addr_space == "_shared")

            # Get the function name
            func = Symbol("llvm_wmma_load_$(mat)_$(layout)_$(shape)$(addr_space)_stride_$(elem_type)")

            input_shape = get_array_shape(mat, mnk, layout)
            input       = array_ty(42) * ones(array_ty, input_shape)
            input_dev   = CuArray(input)
            result      = Array{Bool}(undef, 1)
            result_dev  = CuArray(result)

            @eval @inbounds function kernel(input_ptr, result_dev)
                if $do_shared_test
                    input_shared = CuStaticSharedArray($array_ty, $(input_shape[1] * input_shape[2]))
                    fill!(input_shared, 42)

                    data = $func(pointer(input_shared), $(input_shape[1]))
                else
                    data = $func(input_ptr, $(input_shape[1]))
                end
                result_dev[1] = all(val -> val == $expected, data)

                return
            end

            # FIXME: make the intrinsics dispatch on the address-space
            #        (but how to test AS.Generic then, since CuArray adapts to a global ptr?)
            input_ptr = if addr_space == ""
                reinterpret(Core.LLVMPtr{array_ty,AS.Generic}, pointer(input_dev))
            elseif addr_space == "_global"
                reinterpret(Core.LLVMPtr{array_ty,AS.Global}, pointer(input_dev))
            else
                nothing
            end

            @cuda threads=32 kernel(input_ptr, result_dev)
            @test all(Array(result_dev))
        end
    end

    @testset "llvm_wmma_store" begin
       @testset "$(mat)_$(layout)_m$(mnk[1])n$(mnk[2])k$(mnk[3])$(addr_space)_$(elem_type)" for ops in CUDA.WMMA.all_ldst_ops,
            layout in ["row", "col"],
            mat in ops[2],
            mnk in ops[1],
            elem_type in ops[3],
            addr_space in ["", "_global", "_shared"],
            stride in ["stride"]

            # Skip all but d matrices
            if mat != "d"
                continue
            end

            # Skip integer WMMA on older devices
            if capability(device()) < v"7.2" && (startswith(elem_type, "s") ||
                                                 startswith(elem_type, "u"))
                continue
            end
            # Skip BFloat16 WMMA on pre-Ampere devices, or when the host can't verify it
            if (capability(device()) < v"8.0" || host_bf16_broken) && elem_type == "bf16"
                continue
            end
            # Skip Float64 WMMA (m8n8k4) on pre-Ampere devices
            if capability(device()) < v"8.0" && elem_type == "f64"
                continue
            end

            shape = CUDA.WMMA.get_hl_shape(mnk[1], mnk[2], mnk[3])

            # Type-dependent variables
            array_ty = CUDA.WMMA.map_ptx_to_jl_array[elem_type]
            data = elem_type == "f16" ? ntuple(i -> ntuple(j -> VecElement{Float16}(42), 2), 4) : ntuple(i -> 42, 8)

            # Get the function name
            func = Symbol("llvm_wmma_store_$(mat)_$(layout)_$(shape)$(addr_space)_stride_$(elem_type)")

            # Address-space dependent variables
            do_shared_test = (addr_space == "_shared")

            output_shape = get_array_shape(mat, mnk, layout)
            output     = Array{array_ty}(undef, output_shape)
            output_dev = CuArray(output)

            @eval function kernel(output_dev, output_ptr)
                if $do_shared_test
                    shared_mem = CuStaticSharedArray($array_ty, $(output_shape[1]*output_shape[2]))
                    $func(pointer(shared_mem), $data, $(output_shape[1]))

                    for i = 1:$(output_shape[1]*output_shape[2])
                        @inbounds output_dev[i] = shared_mem[i]
                    end
                else
                    $func(output_ptr, $data, $(output_shape[1]))
                end

                return
            end

            # FIXME: make the intrinsics dispatch on the address-space
            #        (but how to test AS.Generic then, since CuArray adapts to a global ptr?)
            output_ptr = if addr_space == ""
                reinterpret(Core.LLVMPtr{array_ty,AS.Generic}, pointer(output_dev))
            elseif addr_space == "_global"
                reinterpret(Core.LLVMPtr{array_ty,AS.Global}, pointer(output_dev))
            else
                nothing
            end

            @cuda threads=32 kernel(output_dev, output_ptr)
            @test all(Array(output_dev) .== 42.0)
        end
    end
    @testset "llvm_wmma_mma" begin
        @testset "$(a_layout)_$(b_layout)_m$(mnk[1])n$(mnk[2])k$(mnk[3]), a/b: $(ab_elem_type), d: $(d_elem_type) c: $(c_elem_type)" for ops in CUDA.WMMA.all_wmma_ops,
            a_layout in ["row", "col"],
            b_layout in ["row", "col"],
            mnk in ops[1],
            ab_elem_type in ops[2],
            d_elem_type in ops[4],
            c_elem_type in ops[3]

            # Skip integer WMMA on older devices
            if capability(device()) < v"7.2" && (startswith(ab_elem_type, "s") ||
                                                 startswith(ab_elem_type, "u"))
                continue
            end
            # Skip BFloat16 WMMA on pre-Ampere devices, or when the host can't verify it
            if (capability(device()) < v"8.0" || host_bf16_broken) && ab_elem_type == "bf16"
                continue
            end
            # Skip Float64 WMMA (m8n8k4) on pre-Ampere devices
            if capability(device()) < v"8.0" && ab_elem_type == "f64"
                continue
            end

            # Type-dependent variables
            d_ty  = CUDA.WMMA.map_ptx_to_jl_array[d_elem_type]
            c_ty  = CUDA.WMMA.map_ptx_to_jl_array[c_elem_type]
            ab_ty = CUDA.WMMA.map_ptx_to_jl_array[ab_elem_type]

            shape = CUDA.WMMA.get_hl_shape(mnk[1], mnk[2], mnk[3])

            # Get the function names
            lda_func = getfield(@__MODULE__, Symbol("llvm_wmma_load_a_$(a_layout)_$(shape)_global_stride_$(ab_elem_type)"))
            ldb_func = getfield(@__MODULE__, Symbol("llvm_wmma_load_b_$(b_layout)_$(shape)_global_stride_$(ab_elem_type)"))
            ldc_func = getfield(@__MODULE__, Symbol("llvm_wmma_load_c_col_$(shape)_global_stride_$(c_elem_type)"))
            # Account for half and int/subint/bf16 mma different naming conventions
            # Int/subint and bf16 mma functions are distinguished by the a/b element type,
            # f64 ones by the rounding mode (the other modes are tested with the C-style API)
            mma_sym = (d_ty == Int32 || ab_elem_type == "bf16") ? Symbol("llvm_wmma_mma_$(a_layout)_$(b_layout)_$(shape)_$(ab_elem_type)") :
                      d_ty == Float64 ? Symbol("llvm_wmma_mma_$(a_layout)_$(b_layout)_$(shape)_f64_rn") :
                                      Symbol("llvm_wmma_mma_$(a_layout)_$(b_layout)_$(shape)_$(d_elem_type)_$(c_elem_type)")
            mma_func = getfield(@__MODULE__, mma_sym)
            std_func = getfield(@__MODULE__, Symbol("llvm_wmma_store_d_col_$(shape)_global_stride_$(d_elem_type)"))

            a_shape   = get_array_shape("a", mnk, a_layout)
            a         = rand(ab_ty, a_shape)
            a_dev     = CuArray(a)
            b_shape   = get_array_shape("b", mnk, b_layout)
            b         = rand(ab_ty, b_shape)
            b_dev     = CuArray(b)
            cd_shape  = get_array_shape("c", mnk, "col")
            c         = rand(c_ty, cd_shape)
            c_dev     = CuArray(c)

            # Reserve space for result
            d     = Array{d_ty}(undef, cd_shape)
            d_dev = CuArray(d)

            # Matrix MAC kernel (D = A * B + C)
            function kernel(a_dev, b_dev, c_dev, d_dev)
                a_frag = lda_func(pointer(a_dev), a_shape[1])
                b_frag = ldb_func(pointer(b_dev), b_shape[1])
                c_frag = ldc_func(pointer(c_dev), cd_shape[1])

                d_frag = mma_func(a_frag, b_frag, c_frag)

                std_func(pointer(d_dev), d_frag, cd_shape[1])
                return
            end

            @cuda threads=32 kernel(a_dev, b_dev, c_dev, d_dev)

            new_a = (a_layout == "col" ? a : transpose(a))
            new_b = (b_layout == "col" ? b : transpose(b))
            # Alter test depending on a/b element Type
            if ab_ty == Float16
                @test new_a * new_b + c ≈ Array(d_dev) rtol=Base.rtoldefault(Float16)
            elseif ab_ty == BFloat16
                @test Float32.(new_a) * Float32.(new_b) + c ≈ Array(d_dev) rtol=Base.rtoldefault(BFloat16)
            elseif ab_ty == Float64
                @test new_a * new_b + c ≈ Array(d_dev)
            else # Cast a and b to prevent UInt8 rollover of resultant data
                @test Int32.(new_a) * Int32.(new_b) + c == Array(d_dev)
            end
        end
    end
end

################################################################################

@testset "Flattening/unflattening" begin
    @testset "Flattening" begin
        @test WMMA.flatten(5)                                                                  == (5,)
        @test WMMA.flatten(5.0)                                                                == (5.0,)
        @test WMMA.flatten(VecElement{Float16}(5))                                             == (Float16(5),)
        @test WMMA.flatten(ntuple(i -> i, 8))                                                  == ntuple(i -> i, 8)
        @test WMMA.flatten(ntuple(i -> VecElement{Float16}(i), 8))                             == ntuple(i -> Float16(i), 8)
        @test WMMA.flatten(ntuple(i -> ntuple(j -> (i-1) * 2 + j, 2), 8))                      == ntuple(i -> i, 2 * 8)
        @test WMMA.flatten(ntuple(i -> ntuple(j -> VecElement{Float16}((i-1) * 2 + j), 2), 8)) == ntuple(i -> Float16(i), 2 * 8)
    end

    @testset "Unflattening" begin
        @test WMMA.unflatten(Int64, (5,))                                                               == 5
        @test WMMA.unflatten(Float64, (5.0,))                                                           == 5.0
        @test WMMA.unflatten(VecElement{Float16}, (Float16(5),))                                        == VecElement{Float16}(5)
        @test WMMA.unflatten(NTuple{8, Int64}, ntuple(i -> i, 8))                                       == ntuple(i -> i, 8)
        @test WMMA.unflatten(NTuple{8, VecElement{Float16}}, ntuple(i -> Float16(i), 8))                == ntuple(i -> VecElement{Float16}(i), 8)
        @test WMMA.unflatten(NTuple{8, NTuple{2, Int64}}, ntuple(i -> i, 2 * 8))                        == ntuple(i -> ntuple(j -> (i-1) * 2 + j, 2), 8)
        @test WMMA.unflatten(NTuple{8, NTuple{2, VecElement{Float16}}}, ntuple(i -> Float16(i), 2 * 8)) == ntuple(i -> ntuple(j -> VecElement{Float16}((i-1) * 2 + j), 2), 8)
    end

    host_bf16_broken || @testset "BFloat16 packing/unpacking" begin
        bf_vals = ntuple(i -> BFloat16(i), 8)
        packed = WMMA.unflatten_bf16(bf_vals)
        @test length(packed) == 4
        unpacked = WMMA.flatten_bf16(packed)
        @test unpacked == bf_vals
    end
end

################################################################################

@testset "Broadcasting over fragments: size=$sz, type=$ty" for sz = [1, 2, 5],
        ty = (host_bf16_broken ? [Float16, Float32] : [Float16, Float32, BFloat16])
        @test ty(5) .* Fragment{16, 16, 16, sz, ty, RowMajor, MatrixA}(ntuple(i -> ty(i), sz)) == Fragment{16, 16, 16, sz, ty, RowMajor, MatrixA}(ntuple(i -> ty(5 * i), sz))
        @test ty(5) .+ Fragment{16, 16, 16, sz, ty, RowMajor, MatrixA}(ntuple(i -> ty(i), sz)) == Fragment{16, 16, 16, sz, ty, RowMajor, MatrixA}(ntuple(i -> ty(5 + i), sz))
end

################################################################################

@testset "CUDA C-style API" begin
    @testset "$(do_mac ? "MAC" : "MUL"): A: $a_layout, B: $b_layout, C: $c_layout, D: $d_layout, C type: $c_type, D type: $d_type" for a_layout in [ColMajor, RowMajor],
        b_layout in [ColMajor, RowMajor],
        c_layout in [ColMajor, RowMajor],
        d_layout in [ColMajor, RowMajor],
        c_type in [Float16, Float32],
        d_type in [Float16, Float32],
        do_mac in [true, false]

        a     = rand(Float16, (16, 16))
        b     = rand(Float16, (16, 16))
        c     = rand(c_type, (16, 16))
        d     = Array{d_type}(undef, (16, 16))

        a_dev = CuArray(a)
        b_dev = CuArray(b)
        c_dev = CuArray(c)
        d_dev = CuArray(d)

        alpha = rand(Float16)
        beta  = rand(c_type)

        @eval function kernel(a_dev, b_dev, c_dev, d_dev, alpha, beta)
            conf = Config{16, 16, 16, $d_type}

            a_frag = load_a(pointer(a_dev), 16, $a_layout, conf)
            b_frag = load_b(pointer(b_dev), 16, $b_layout, conf)

            if $do_mac
                c_frag = load_c(pointer(c_dev), 16, $c_layout, conf)
            else
                c_frag = fill_c($c_type(0), conf)
            end

            a_frag = alpha .* a_frag
            c_frag = beta .* c_frag

            d_frag = mma(a_frag, b_frag, c_frag, conf)

            store_d(pointer(d_dev), d_frag, 16, $d_layout, conf)

            return
        end

        @cuda threads=32 kernel(a_dev, b_dev, c_dev, d_dev, alpha, beta)
        d = Array(d_dev)

        new_a = (a_layout == ColMajor) ? a : transpose(a)
        new_b = (b_layout == ColMajor) ? b : transpose(b)
        new_c = (c_layout == ColMajor) ? c : transpose(c)
        new_d = (d_layout == ColMajor) ? d : transpose(d)

        if do_mac
            @test alpha * new_a * new_b + beta * new_c ≈ new_d rtol=Base.rtoldefault(Float16)
        else
            @test alpha * new_a * new_b ≈ new_d rtol=Base.rtoldefault(Float16)
        end
    end

end

################################################################################

if capability(device()) >= v"8.0" && !host_bf16_broken
@testset "CUDA C-style API (BFloat16)" begin
    @testset "$(do_mac ? "MAC" : "MUL"): A: $a_layout, B: $b_layout, C: $c_layout, D: $d_layout" for a_layout in [ColMajor, RowMajor],
        b_layout in [ColMajor, RowMajor],
        c_layout in [ColMajor, RowMajor],
        d_layout in [ColMajor, RowMajor],
        do_mac in [true, false]

        a     = rand(BFloat16, (16, 16))
        b     = rand(BFloat16, (16, 16))
        c     = rand(Float32, (16, 16))
        d     = Array{Float32}(undef, (16, 16))

        a_dev = CuArray(a)
        b_dev = CuArray(b)
        c_dev = CuArray(c)
        d_dev = CuArray(d)

        # Note: BFloat16 fragment broadcasting (alpha .* a_frag) requires native bf16
        # scalar ops which aren't available on all architectures, so we skip scaling
        @eval function kernel_bf16(a_dev, b_dev, c_dev, d_dev)
            conf = Config{16, 16, 16, Float32}

            a_frag = load_a(pointer(a_dev), 16, $a_layout, conf)
            b_frag = load_b(pointer(b_dev), 16, $b_layout, conf)

            if $do_mac
                c_frag = load_c(pointer(c_dev), 16, $c_layout, conf)
            else
                c_frag = fill_c(Float32(0), conf)
            end

            d_frag = mma(a_frag, b_frag, c_frag, conf)

            store_d(pointer(d_dev), d_frag, 16, $d_layout, conf)

            return
        end

        @cuda threads=32 kernel_bf16(a_dev, b_dev, c_dev, d_dev)
        d = Array(d_dev)

        new_a = (a_layout == ColMajor) ? a : transpose(a)
        new_b = (b_layout == ColMajor) ? b : transpose(b)
        new_c = (c_layout == ColMajor) ? c : transpose(c)
        new_d = (d_layout == ColMajor) ? d : transpose(d)

        if do_mac
            @test Float32.(new_a) * Float32.(new_b) + new_c ≈ new_d rtol=Base.rtoldefault(BFloat16)
        else
            @test Float32.(new_a) * Float32.(new_b) ≈ new_d rtol=Base.rtoldefault(BFloat16)
        end
    end
end
end

# BFloat16 fragment broadcasting requires native bf16 scalar ops (CC 8.9+)
# On earlier architectures, frag[i] returns UInt32 (packed), causing type mismatch
if capability(device()) >= v"8.9" && !host_bf16_broken
@testset "CUDA C-style API (BFloat16 with scaling)" begin
    @testset "$(do_mac ? "MAC" : "MUL"): A: $a_layout, B: $b_layout, C: $c_layout, D: $d_layout" for a_layout in [ColMajor, RowMajor],
        b_layout in [ColMajor, RowMajor],
        c_layout in [ColMajor, RowMajor],
        d_layout in [ColMajor, RowMajor],
        do_mac in [true, false]

        a     = rand(BFloat16, (16, 16))
        b     = rand(BFloat16, (16, 16))
        c     = rand(Float32, (16, 16))
        d     = Array{Float32}(undef, (16, 16))

        a_dev = CuArray(a)
        b_dev = CuArray(b)
        c_dev = CuArray(c)
        d_dev = CuArray(d)

        alpha = rand(BFloat16)
        beta  = rand(Float32)

        @eval function kernel_bf16_scaled(a_dev, b_dev, c_dev, d_dev, alpha, beta)
            conf = Config{16, 16, 16, Float32}

            a_frag = load_a(pointer(a_dev), 16, $a_layout, conf)
            b_frag = load_b(pointer(b_dev), 16, $b_layout, conf)

            if $do_mac
                c_frag = load_c(pointer(c_dev), 16, $c_layout, conf)
            else
                c_frag = fill_c(Float32(0), conf)
            end

            a_frag = alpha .* a_frag
            c_frag = beta .* c_frag

            d_frag = mma(a_frag, b_frag, c_frag, conf)

            store_d(pointer(d_dev), d_frag, 16, $d_layout, conf)

            return
        end

        @cuda threads=32 kernel_bf16_scaled(a_dev, b_dev, c_dev, d_dev, alpha, beta)
        d = Array(d_dev)

        new_a = (a_layout == ColMajor) ? a : transpose(a)
        new_b = (b_layout == ColMajor) ? b : transpose(b)
        new_c = (c_layout == ColMajor) ? c : transpose(c)
        new_d = (d_layout == ColMajor) ? d : transpose(d)

        if do_mac
            @test Float32(alpha) * Float32.(new_a) * Float32.(new_b) + beta * new_c ≈ new_d rtol=Base.rtoldefault(BFloat16)
        else
            @test Float32(alpha) * Float32.(new_a) * Float32.(new_b) ≈ new_d rtol=Base.rtoldefault(BFloat16)
        end
    end
end
end

################################################################################

if capability(device()) >= v"8.0"
@testset "CUDA C-style API (Float64)" begin
    # Each A/B layout selects a different MMA intrinsic; C and D layouts only affect the
    # load and store, so cycle them along instead of testing every combination.
    @testset "A: $a_layout, B: $b_layout" for a_layout in [ColMajor, RowMajor],
                                              b_layout in [ColMajor, RowMajor]
        c_layout = a_layout
        d_layout = b_layout

        a = rand(Float64, (8, 4))
        b = rand(Float64, (4, 8))
        c = rand(Float64, (8, 8))

        a_dev = CuArray(a_layout == ColMajor ? a : collect(transpose(a)))
        b_dev = CuArray(b_layout == ColMajor ? b : collect(transpose(b)))
        c_dev = CuArray(c_layout == ColMajor ? c : collect(transpose(c)))
        d_dev = CuArray{Float64}(undef, (8, 8))

        @eval function kernel_f64(a_dev, b_dev, c_dev, d_dev)
            conf = Config{8, 8, 4, Float64}

            # leading dimension of the stored matrix: A is 8x4, B is 4x8
            a_frag = load_a(pointer(a_dev), $(a_layout == ColMajor ? 8 : 4), $a_layout, conf)
            b_frag = load_b(pointer(b_dev), $(b_layout == ColMajor ? 4 : 8), $b_layout, conf)
            c_frag = load_c(pointer(c_dev), 8, $c_layout, conf)

            d_frag = mma(a_frag, b_frag, c_frag, conf)

            store_d(pointer(d_dev), d_frag, 8, $d_layout, conf)
            return
        end

        @cuda threads=32 kernel_f64(a_dev, b_dev, c_dev, d_dev)
        d = Array(d_dev)
        new_d = (d_layout == ColMajor) ? d : transpose(d)
        @test a * b + c ≈ new_d
    end

    # `rounding === nothing` tests the default
    function kernel_f64_rounding(a_dev, b_dev, c_dev, d_dev, rounding)
        conf = Config{8, 8, 4, Float64}
        a_frag = load_a(pointer(a_dev), 8, ColMajor, conf)
        b_frag = load_b(pointer(b_dev), 4, ColMajor, conf)
        c_frag = load_c(pointer(c_dev), 8, ColMajor, conf)
        d_frag = if rounding === nothing
            mma(a_frag, b_frag, c_frag, conf)
        else
            mma(a_frag, b_frag, c_frag, conf, rounding)
        end
        store_d(pointer(d_dev), d_frag, 8, ColMajor, conf)
        return
    end
    function mma_f64(a, b, c, rounding=nothing)
        d_dev = CuArray{Float64}(undef, (8, 8))
        @cuda threads=32 kernel_f64_rounding(CuArray(a), CuArray(b), CuArray(c), d_dev, rounding)
        return Array(d_dev)
    end

    @testset "rounding" begin
        # Mixed signs: compare against the exact result. The hardware rounds every
        # accumulation step, so only RoundDown and RoundUp bound the exact result, and
        # RoundToZero is not simply RoundDown or RoundUp depending on the sign of the result.
        a = randn(Float64, (8, 4))
        b = randn(Float64, (4, 8))
        c = randn(Float64, (8, 8))
        rn, rz, rm, rp = (mma_f64(a, b, c, r) for r in (RoundNearest, RoundToZero, RoundDown, RoundUp))
        exact = big.(a) * big.(b) + big.(c)
        @test rn ≈ a * b + c
        @test all(rm .<= exact .<= rp)
        @test all(rm .<= rn .<= rp)
        @test all(rm .<= rz .<= rp)
        @test any(rm .< rp)

        # A single inexact addition per element, so the result doesn't depend on the order
        # of accumulation: column j computes ±(1 + 3*2^-54), whose four roundings (to 1 or
        # to the next Float64 away from zero) form a different pair for every mode.
        a = zeros(Float64, (8, 4))
        a[:, 1] .= 3 * 2.0^-54
        b = zeros(Float64, (4, 8))
        b[1, :] .= [isodd(j) ? 1.0 : -1.0 for j in 1:8]
        c = repeat(b[1:1, :], 8)
        exact = big.(a) * big.(b) + big.(c)
        @testset "$rounding" for rounding in (RoundNearest, RoundToZero, RoundDown, RoundUp)
            @test isequal(mma_f64(a, b, c, rounding), Float64.(exact, rounding))
        end
        @test isequal(mma_f64(a, b, c), Float64.(exact, RoundNearest))
    end

    @testset "low-level wrappers" begin
        function kernel_f64_llvm(a_dev, b_dev, c_dev, d_dev, mma_func)
            a_frag = llvm_wmma_load_a_col_m8n8k4_global_stride_f64(pointer(a_dev), 8)
            b_frag = llvm_wmma_load_b_col_m8n8k4_global_stride_f64(pointer(b_dev), 4)
            c_frag = llvm_wmma_load_c_col_m8n8k4_global_stride_f64(pointer(c_dev), 8)
            d_frag = mma_func(a_frag, b_frag, c_frag)
            llvm_wmma_store_d_col_m8n8k4_global_stride_f64(pointer(d_dev), d_frag, 8)
            return
        end

        a = randn(Float64, (8, 4))
        b = randn(Float64, (4, 8))
        c = randn(Float64, (8, 8))
        @testset "$mma_func" for (mma_func, rounding) in
                [(llvm_wmma_mma_col_col_m8n8k4_f64_rn, RoundNearest),
                 (llvm_wmma_mma_col_col_m8n8k4_f64_rz, RoundToZero),
                 (llvm_wmma_mma_col_col_m8n8k4_f64_rm, RoundDown),
                 (llvm_wmma_mma_col_col_m8n8k4_f64_rp, RoundUp)]
            d_dev = CuArray{Float64}(undef, (8, 8))
            @cuda threads=32 kernel_f64_llvm(CuArray(a), CuArray(b), CuArray(c), d_dev, mma_func)
            @test isequal(Array(d_dev), mma_f64(a, b, c, rounding))
        end
    end
end
end

################################################################################

# The rounding mode is checked when `mma` is specialized, so this works on the host.
@testset "invalid rounding modes" begin
    a = Fragment{16, 16, 16, 16, Float16, ColMajor, MatrixA}(ntuple(_ -> Float16(0), 16))
    b = Fragment{16, 16, 16, 16, Float16, ColMajor, MatrixB}(ntuple(_ -> Float16(0), 16))
    c = Fragment{16, 16, 16, 8, Float32, Unspecified, Accumulator}(ntuple(_ -> Float32(0), 8))
    @test_throws "Invalid rounding mode" mma(a, b, c, Config{16, 16, 16, Float32}, RoundDown)

    a = Fragment{8, 8, 4, 1, Float64, ColMajor, MatrixA}((0.0,))
    b = Fragment{8, 8, 4, 1, Float64, ColMajor, MatrixB}((0.0,))
    c = Fragment{8, 8, 4, 2, Float64, Unspecified, Accumulator}((0.0, 0.0))
    @test_throws "Invalid rounding mode" mma(a, b, c, Config{8, 8, 4, Float64}, RoundNearestTiesAway)
end

################################################################################

@testset "Codegen addressing" begin
    @testset "Global" begin
        @test @filecheck CUDA.code_ptx((CuDeviceArray{Float32,1,CUDA.AS.Global},)) do d
            @check "{{wmma.store.d.sync(.aligned)?.col.m16n16k16.global.f32}}"
            @check_not "{{wmma.store.d.sync(.aligned)?.col.m16n16k16.f32}}"
            conf = WMMA.Config{16, 16, 16, Float32}
            d_frag = WMMA.fill_c(Float32(0), conf)
            WMMA.store_d(pointer(d), d_frag, 16, WMMA.ColMajor, conf)
            return
        end
    end

    @testset "Shared" begin
        @test @filecheck CUDA.code_ptx(()) do
            @check "{{wmma.store.d.sync(.aligned)?.col.m16n16k16.shared.f32}}"
            @check_not "{{wmma.store.d.sync(.aligned)?.col.m16n16k16.f32}}"
            shmem = CuStaticSharedArray(Float32, (16, 16))
            conf = WMMA.Config{16, 16, 16, Float32}
            d_frag = WMMA.fill_c(Float32(0), conf)
            WMMA.store_d(pointer(shmem), d_frag, 16, WMMA.ColMajor, conf)
            return
        end
    end
end

end
