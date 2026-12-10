endline = Sys.iswindows() ? "\r\n" : "\n"

@testset "formatted output" begin
    _, out = @grab_output @on_device @cuprintf("")
    @test out == ""

    _, out = @grab_output @on_device @cuprintf("Testing...\n")
    @test out == "Testing...$endline"

    # narrow integer
    _, out = @grab_output @on_device @cuprintf("Testing %d %d...\n", Int32(1), Int32(2))
    @test out == "Testing 1 2...$endline"

    # wide integer
    _, out = @grab_output if Sys.iswindows()
        @on_device @cuprintf("Testing %lld %lld...\n", Int64(1), Int64(2))
    else
        @on_device @cuprintf("Testing %ld %ld...\n", Int64(1), Int64(2))
    end
    @test out == "Testing 1 2...$endline"

    _, out = @grab_output @on_device begin
        @cuprintf("foo")
        @cuprintf("bar\n")
    end
    @test out == "foobar$endline"

    # c argument promotions
    function kernel(A)
        @cuprintf("%f %f\n", A[1], A[1])
        return
    end
    x = CuArray(ones(2, 2))
    _, out = @grab_output begin
        CUDA.@sync @cuda kernel(x)
    end
    @test out == "1.000000 1.000000$endline"
end

@testset "@cuprint" begin
    # basic @cuprint/@cuprintln

    _, out = @grab_output @on_device @cuprint("Hello, World\n")
    @test out == "Hello, World$endline"

    _, out = @grab_output @on_device @cuprintln("Hello, World")
    @test out == "Hello, World$endline"


    # argument interpolation (by the macro, so can use literals)

    _, out = @grab_output @on_device @cuprint("foobar")
    @test out == "foobar"

    _, out = @grab_output @on_device @cuprint(:foobar)
    @test out == "foobar"

    _, out = @grab_output @on_device @cuprint("foo", "bar")
    @test out == "foobar"

    _, out = @grab_output @on_device @cuprint("foobar ", 42)
    @test out == "foobar 42"

    _, out = @grab_output @on_device @cuprint("foobar $(42)")
    @test out == "foobar 42"

    _, out = @grab_output @on_device @cuprint("foobar $(4)", 2)
    @test out == "foobar 42"

    _, out = @grab_output @on_device @cuprint("foobar ", 4, "$(2)")
    @test out == "foobar 42"

    _, out = @grab_output @on_device @cuprint(42)
    @test out == "42"

    _, out = @grab_output @on_device @cuprint(4, 2)
    @test out == "42"

    _, out = @grab_output @on_device @cuprint(Any)
    @test out == "Any"

    # bug: @cuprintln failed to invokce @cuprint with endline in the case of interpolation
    _, out = @grab_output @on_device @cuprintln("foobar $(42)")
    @test out == "foobar 42$endline"


    # argument types

    # we're testing the generated functions now, so can't use literals
    function test_output(val, str)
        canary = rand(Int32) # if we mess up the main arg, this one will print wrong
        _, out = @grab_output @on_device @cuprint(val, " (", canary, ")")
        @test out == "$(str) ($(Int(canary)))"
    end

    for typ in (Int16, Int32, Int64, UInt16, UInt32, UInt64)
        test_output(typ(42), "42")
    end

    for typ in (Float32, Float64)
        test_output(typ(42), "42.000000")
    end

    test_output(Cchar('c'), "c")

    for typ in (Ptr{Cvoid}, Ptr{Int})
        ptr = convert(typ, Int(0x12345))
        test_output(ptr, Sys.iswindows() ? "0000000000012345" : "0x12345")
    end

    test_output(true, "1")
    test_output(false, "0")

    test_output((1,), "(1,)")
    test_output((1,2), "(1, 2)")
    test_output((1,2,3.), "(1, 2, 3.000000)")


    # escaping

    kernel1(val) = (@cuprint(val); nothing)
    _, out = @grab_output @on_device kernel1(42)
    @test out == "42"

    kernel2(val) = (@cuprintln(val); nothing)
    _, out = @grab_output @on_device kernel2(42)
    @test out == "42$endline"
end

@testset "@cushow" begin
    function kernel()
        seven_i32 = Int32(7)
        three_f64 = Float64(3)
        @cushow seven_i32
        @cushow three_f64
        @cushow 1f0 + 4f0
        return
    end

    _, out = @grab_output @on_device kernel()
    @test out == "seven_i32 = 7$(endline)three_f64 = 3.000000$(endline)1.0f0 + 4.0f0 = 5.000000$(endline)"
end

@testset "@cushow array pointers" begin
    function kernel()
        a = CuStaticSharedArray(Float32, 1)
        b = CuStaticSharedArray(Float32, 2)
        @cushow pointer(a) pointer(b)
        return
    end

    _, out = @grab_output @on_device kernel()
    @test occursin("pointer(a) = ", out)
    @test occursin("pointer(b) = ", out)
    @test occursin("= 0", out)  # 0x... on Linux, 0... on Windows
end

@testset "flushed by synchronize" begin
    # `@grab_output` often finds the stream busy, synchronizing it through the driver.
    # make sure the stream is done, so that polling does.
    # (compile ahead of time, as loading the module flushes too)
    kernel() = (@cuprintln("Hello, World"); nothing)
    @cuda launch=false kernel()
    for sync in (synchronize, device_synchronize)
        out = mktemp() do fname, fout
            redirect_stdout(fout) do
                @cuda kernel()
                while !CUDA.isdone(stream()) end
                sync()
            end
            close(fout)
            read(fname, String)
        end
        @test out == "Hello, World$endline"
    end
end

struct PrintPoint
    x::Int32
    y::Float32
end
Base.show(io::IO, p::PrintPoint) = print(io, "PrintPoint<", p.x, ", ", p.y, ">")

# a one-argument `show` method of its own
struct OneArgShow end
Base.show(::OneArgShow) = print("one-arg show")

struct UnprintablePoint end
Base.show(io::IO, ::UnprintablePoint) = error("cannot show")

const GLOBAL_STRING = "a global"

# Strings can only be printed on Julia 1.11+ (see below for 1.10)
VERSION >= v"1.11" && @testset "print, println and show" begin
    # values are formatted on the host, by Julia's own methods
    _, out = @grab_output @on_device println("Hello, ", 42, ' ', :sym, " ", 1.5f0, " ",
                                             (1, 2.0), " ", 1//3, " ", Float16(2))
    @test out == "Hello, 42 sym 1.5 (1, 2.0) 1//3 2.0\n"

    _, out = @grab_output @on_device begin
        print("a")
        print("b", 1)
        println()
        show("quoted")
        show(:sym)
        show(PrintPoint(1, 2))
        println()
        show(devnull)
    end
    @test out == "ab1\n\"quoted\":symPrintPoint<1, 2.0>\n" * sprint(show, devnull)

    # `stdout` and `stderr` can be passed to kernels
    function explicit(io)
        print(io, PrintPoint(3, 4))
        println(io, " ", 5)
        show(io, "six")
        return
    end
    _, out = @grab_output @cuda explicit(stdout)
    @test out == "PrintPoint<3, 4.0> 5\n\"six\""
    err = mktemp() do path, file
        redirect_stderr(file) do
            @cuda explicit(stderr)
            synchronize()
        end
        close(file)
        read(path, String)
    end
    @test err == "PrintPoint<3, 4.0> 5\n\"six\""

    # `stdout` and `stderr` refer to the device's streams
    @noinline sink(io, x) = (println(io, "sink ", x); nothing)
    function named()
        println(PrintPoint(5, 6))           # Base's `println(xs...)`, with a user type
        println(stdout, "named ", 7, " ", "and", " ", 8)
        sink(stdout, 8)                     # passed on as a value
        return
    end
    _, out = @grab_output @cuda named()
    @test out == "PrintPoint<5, 6.0>\nnamed 7 and 8\nsink 8\n"
    function named_stderr()
        println(Base.stderr, "to stderr")
        return
    end
    err = mktemp() do path, file
        redirect_stderr(file) do
            @cuda named_stderr()
            synchronize()
        end
        close(file)
        read(path, String)
    end
    @test err == "to stderr\n"

    # methods without an IO argument aren't replaced, so they can be extended
    _, out = @grab_output @on_device show(OneArgShow())
    @test out == "one-arg show"

    # Symbols don't need to be literals
    function choose()
        println(threadIdx().x == 1 ? :left : :right)
        return
    end
    _, out = @grab_output @cuda threads=2 choose()
    @test sort(split(out)) == ["left", "right"]

    # device pointers print as such
    function pointers(a)
        show(pointer(a))
        return
    end
    a = CuArray([1])
    _, out = @grab_output @cuda pointers(a)
    @test out == sprint(show, reinterpret(Core.LLVMPtr{Int,AS.Global}, pointer(a)))
    # (also those that are narrower on the device)
    function narrow_pointer()
        println(reinterpret(Core.LLVMPtr{UInt8,6}, UInt64(16)), " ", UInt32(1), " ", :end)
        return
    end
    _, out = @grab_output @cuda narrow_pointer()
    @test out == "$(reinterpret(Core.LLVMPtr{UInt8,6}, UInt64(16))) 1 end\n"

    # Strings are values: they can be passed to functions, returned and chosen at run time
    @noinline label(msg::String, x) = println(msg, ": ", x)
    @noinline pick(i) = i == 1 ? "one" : "two"
    function strings(flag, i)
        println("a", "b")
        println("a", 1, "b", 2, "c", 3, "d")
        label("first", 1)
        label("second", 2.5f0)
        println(flag ? "yes" : "no", " ", pick(i), " ", pick(i + 1), " ", GLOBAL_STRING)
        print("a\0b ", "héllo ∀\n")
        show("quoted")
        return
    end
    _, out = @grab_output @cuda strings(true, 1)
    @test out == "ab\na1b2c3d\nfirst: 1\nsecond: 2.5\nyes one two a global\na\0b héllo ∀\n\"quoted\""

    # the calls of a thread are handled in order
    function sequence()
        t = (blockIdx().x - 1i32) * blockDim().x + threadIdx().x
        for j in 1:8
            println(t, " ", j)
        end
        return
    end
    _, out = @grab_output @cuda threads=256 blocks=4 sequence()
    lines = [parse.(Int, split(line)) for line in split(out, '\n'; keepempty=false)]
    @test length(lines) == 1024 * 8
    @test all(1:1024) do t
        [j for (s, j) in lines if s == t] == 1:8
    end

    # values larger than a packet
    _, out = @grab_output @on_device println(ntuple(identity, Val(20)))
    @test out == string(ntuple(identity, Val(20))) * "\n"

    # replayed graphs
    function hello()
        println("hello from ", threadIdx().x)
        return
    end
    graph = CUDA.capture() do
        @cuda threads=2 hello()
    end
    exec = CUDA.instantiate(graph)
    for i in 1:2
        _, out = @grab_output CUDA.launch(exec)
        @test sort(split(out, '\n'; keepempty=false)) == ["hello from 1", "hello from 2"]
    end

    # dynamic parallelism
    function child()
        println("child ", threadIdx().x)
        return
    end
    function parent()
        @cuda dynamic=true threads=2 child()
        return
    end
    _, out = @grab_output @cuda parent()
    @test sort(split(out, '\n'; keepempty=false)) == ["child 1", "child 2"]

    # errors while formatting are thrown when synchronizing
    function unprintable(out)
        show(UnprintablePoint())
        out[1] = 1
        return
    end
    out = CuArray([0])
    @cuda unprintable(out)
    err = try
        synchronize()
        nothing
    catch err
        err
    end
    @test err isa CUDACore.HostcallException
    @test err.error isa ErrorException && err.error.msg == "cannot show"
    synchronize()
    # (printing doesn't wait for the host to format the values)
    @test Array(out) == [1]
end

VERSION >= v"1.11" && @testset "print, println and show: unsupported arguments" begin
    # Strings can't be read
    read(i) = (println(codeunit(GLOBAL_STRING, i)); nothing)
    @test_throws "of type String" @cuda launch=false read(1)
    @noinline len(s::String) = ncodeunits(s)
    read_in_callee(flag) = (println(len(flag ? "yes" : "no!")); nothing)
    @test_throws "of type String" @cuda launch=false read_in_callee(true)

    # only constants can be printed, which the host checks
    runtime(s) = (println(s); nothing)
    @cuda runtime(string("run", "time"))
    err = try
        synchronize()
        nothing
    catch err
        err
    end
    @test err isa CUDACore.HostcallException
    @test err.error isa ErrorException &&
          err.error.msg == "device code can only print Strings that are constants"
    _, out = @grab_output @on_device println("still printing")
    @test out == "still printing\n"

    # nor built
    interpolated(x) = (println("x = $x"); nothing)
    @test_throws "print the values as separate arguments" @cuda launch=false interpolated(1)

    nonisbits() = (println(("a", 1)); nothing)
    @test_throws "device code can only print isbits values" @cuda launch=false nonisbits()

    # other IO objects can't be passed to kernels
    explicit(io) = (println(io, 1); nothing)
    @test_throws "kernels can only write to `stdout` and `stderr`" @cuda explicit(IOBuffer())
end

VERSION < v"1.11" && @testset "print, println and show: Julia 1.10" begin
    # values and Symbols print
    function values(io)
        println(:value, ' ', 42, ' ', 1.5f0, ' ', (1, 2.0), ' ', 1//3)
        show(PrintPoint(1, 2))
        println(io)
        return
    end
    _, out = @grab_output @cuda values(stdout)
    @test out == "value 42 1.5 (1, 2.0) 1//3\nPrintPoint<1, 2.0>\n"

    # Strings don't
    literal() = (println("text"); nothing)
    @test_throws "printing a String in device code requires Julia 1.11" @cuda launch=false literal()
    interpolated(x) = (println("x = $x"); nothing)
    @test_throws "print the values as separate arguments" @cuda launch=false interpolated(1)
end

# an IO type that works in device code
struct DeviceSinkIO <: IO
    ptr::Core.LLVMPtr{Int,AS.Global}
end
Base.print(io::DeviceSinkIO, x::Int) = (unsafe_store!(io.ptr, x); nothing)

@testset "print, println and show: other IO types" begin
    # can't be passed to kernels, even if they work in device code
    sink_arg(io) = (print(io, 42); nothing)
    a = CuArray([0])
    io = DeviceSinkIO(reinterpret(Core.LLVMPtr{Int,AS.Global}, pointer(a)))
    @test_throws "kernels can only write to `stdout` and `stderr`" @cuda sink_arg(io)

    # but their methods aren't hidden by the ones for printing
    function sink(a)
        print(DeviceSinkIO(reinterpret(Core.LLVMPtr{Int,AS.Global}, pointer(a))), 42)
        return
    end
    @cuda sink(a)
    @test Array(a) == [42]
end
