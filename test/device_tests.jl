# The maps inside a KernelAbstractions kernel: every function a ghost
# fill, a coefficient set or a time step evaluates on a device, against
# the same functions on the host. The suite runs it on the CPU in
# `Float64`; with `TREEMULTIPATCH_TEST_BACKEND=metal` in `Float32` on
# Metal, and with `cuda` in `Float64` and `Float32` on CUDA (the gate's
# device half, `jobs/gate-gpu.toml`), from an environment that has the
# device package (CODE.md, "Tests"):
#
#     TREEMULTIPATCH_TEST_BACKEND=metal julia --project=<env> test/runtests.jl device_tests

using KernelAbstractions: @kernel, @index, CPU, allocate, synchronize, get_backend
import KernelAbstractions

const DEVICE = get(ENV, "TREEMULTIPATCH_TEST_BACKEND", "cpu")

if DEVICE == "metal"
    using Metal: MetalBackend
    const BACKEND = MetalBackend()
    const DEVICE_TYPES = (Float32,)             # no hardware Float64
elseif DEVICE == "cuda"
    using CUDA: CUDABackend
    const BACKEND = CUDABackend()
    const DEVICE_TYPES = (Float64, Float32)
else
    DEVICE == "cpu" || error("TREEMULTIPATCH_TEST_BACKEND is $DEVICE, and the tests " *
                             "know cpu, metal and cuda")
    const BACKEND = CPU()
    const DEVICE_TYPES = (Float64,)
end

# A nested tuple as one flat tuple, by recursion that compiles away.
@inline tflat(x::Number) = (x,)
@inline tflat(::Tuple{}) = ()
@inline tflat(t::Tuple) = (tflat(first(t))..., tflat(Base.tail(t))...)

# Everything at one point: the position, the Jacobian, the Hessian, the
# frame, the logical speed, and the patch and position `chart_locate`
# returns for the position, NaN where it returns nothing.
@inline function everything(layout, ξ, p)
    T = eltype(ξ)
    x = TreeAMR.chart_map(layout, ξ, p)
    loc = TreeAMR.chart_locate(layout, x)
    located = loc === nothing ? (T(NaN), ntuple(_ -> T(NaN), length(ξ))...) :
              (T(loc[2]), loc[1]...)
    return (tflat(x)..., tflat(TreeAMR.chart_jacobian(layout, ξ, p))...,
            tflat(TreeAMR.chart_hessian(layout, ξ, p))...,
            tflat(patch_frame(layout, ξ, p))..., logical_speed(layout, ξ, p),
            located...)
end

@kernel function everything_kernel!(out, layout, ξs, ps)
    j = @index(Global, Linear)
    v = everything(layout, ξs[j], ps[j])
    for i in 1:length(v)
        out[i, j] = v[i]
    end
end

@testset "The maps run in a kernel on $DEVICE: $name, $T" for (name, layout) in LAYOUTS,
                                                              T in DEVICE_TYPES
    # A map that allocates, reads a global, or calls a function the device
    # does not compile (`sincos`'s Float64 reduction on Metal), or a layout
    # that is not isbits.
    L = typeof(layout).name.wrapper{T}(layout)
    @test isbits(L)
    rng = Xoshiro(31)
    pts = [(random_inside(rng, layout, p), p) for p in 1:npatches(layout) for _ in 1:16]
    ξs = [ntuple(d -> T(ξ[d]), dimension(layout)) for (ξ, _) in pts]
    ps = Int32[p for (_, p) in pts]
    K = length(everything(L, ξs[1], 1))
    dξs = allocate(BACKEND, eltype(ξs), length(ξs))
    copyto!(dξs, ξs)
    dps = allocate(BACKEND, Int32, length(ps))
    copyto!(dps, ps)
    out = allocate(BACKEND, T, K, length(ξs))
    everything_kernel!(BACKEND, 64)(out, L, dξs, dps; ndrange=length(ξs))
    synchronize(BACKEND)
    got = Array(out)
    # The host's values in Float64.
    ref = reduce(hcat, [collect(everything(layout, Float64.(ξs[j]), Int(ps[j])))
                        for j in eachindex(ξs)])
    @test all(isfinite, got)
    # Every point is located in its own patch, at its own position.
    D = dimension(layout)
    @test got[K - D, :] == T.(ps)
    @test maximum(abs.(got[(K - D + 1):K, :] .- reduce(hcat, collect.(ξs)))) <=
          100 * eps(T) * maximum(patch_roots(layout, 1))
    scale = max.(1, abs.(ref))
    if T == Float64
        # A device's `sin`, `sqrt` and `exp` are within a few ulps of the
        # host's, not equal to them, and the Hessian compounds them; what
        # matters is that the map is still the map to well past any
        # stencil's truncation error. The CPU is such a device from TreeAMR
        # 0.4: KernelAbstractions 0.10 compiles the kernel with PoCL, whose
        # math library is not Julia's.
        @test maximum(abs.(got .- ref) ./ scale) <= 1e-12
    else
        # A device's own `sin`, `sqrt` and `exp` round differently from the
        # host's; what matters is that they are the map to Float32's
        # accuracy.
        @test maximum(abs.(got .- ref) ./ scale) <= 1e-4
    end
end

@testset "Every map infers a concrete type in Float32: $name" for (name, layout) in LAYOUTS
    # A boxed variable or a run-time tuple index, which the CPU runs and a
    # device kernel refuses to compile ("unsupported dynamic function
    # invocation" on Metal); checked here so that the suite sees it
    # without a device.
    L = typeof(layout).name.wrapper{Float32}(layout)
    D = dimension(layout)
    ξ = NTuple{D,Float32}
    for f in (TreeAMR.chart_map, TreeAMR.chart_jacobian, TreeAMR.chart_hessian,
              patch_frame, volume_element, area_vectors, logical_speed)
        @test isconcretetype(only(Base.return_types(f, (typeof(L), ξ, Int32))))
    end
    loc = only(Base.return_types(TreeAMR.chart_locate, (typeof(L), ξ)))
    @test loc == Union{Nothing,Tuple{ξ,Int}}
end

# What Julia's optimizer leaves of `f(args...)` that a device would pay for:
# calls to functions of this package or to `ntuple`, and reads of a tuple
# at an index known only at run time.
function left_over(f, argtypes)
    code = first(only(code_typed(f, argtypes))).code
    calls, indices = Symbol[], 0
    for x in code
        x isa Expr || continue
        if x.head === :invoke
            mi = x.args[1] isa Core.CodeInstance ? x.args[1].def : x.args[1]
            m = mi.def
            (m.module === TreeMultiPatch || m.name === :ntuple) && push!(calls, m.name)
        elseif x.head === :call && x.args[1] isa GlobalRef && x.args[1].name === :getfield
            x.args[3] isa Union{Core.SSAValue,Core.Argument} && (indices += 1)
        end
    end
    return calls, indices
end

@testset "The maps leave a device no call and no run-time index: $name, $sym" for (name, layout) in LAYOUTS,
                                                                                  sym in (:none, :half_bitant)
    # A closure or a local function in the map, which a device compiler
    # leaves as a call once it is large: the shells' Hessian had 12 in
    # TreeGeneralizedHarmonic's right-hand side, and a shell point cost 1.4
    # times what it does without them. Every value is right either way, so
    # nothing else in the suite sees it.
    if sym !== :none
        layout isa PolarAnnulus && continue
        iseven(layout.roots[1]) || continue
        layout = TreeMultiPatch.symmetric(layout, sym)
    end
    D = dimension(layout)
    for f in (TreeAMR.chart_map, TreeAMR.chart_jacobian, TreeAMR.chart_hessian)
        calls, indices = left_over(f, (typeof(layout), NTuple{D,Float64}, Int))
        @test calls == Symbol[]
        @test indices == 0
    end
end
