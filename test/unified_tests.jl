# Every state an application stores is unified at all times (TreeAMR's
# rule, Erik's decision of 2026-12-01; its `docs/src/unified.md`): a
# right-hand side ends with `unify!(du, …)`, and `isunified` checks the
# rule with zero tolerance. The rule is TreeAMR's and the applications',
# but its shared points are this package's: the glues the layouts'
# fields are interpolated at, the reduced balls' turned seams and their
# mirror planes where those meet a glue. This file holds the rule on each:
# `unify!` idempotent, an odd variable exactly zero on a mirror plane, and
# a state unified bit for bit through RK4 steps.

using KernelAbstractions: @kernel, @index, @Const

# The layouts with their field-set keywords: the full ones, a graded
# thirteen-patch ball among them, the seven-patch ball under every symmetry, the thirteen-patch ball under the
# mirror where TreeGeneralizedHarmonic found the halving of an odd
# variable at a glue, and the shell under the octant and the quarter turn. A field set has two variables, the second odd in
# every mirrored axis, and both scalars under a turn.
function unified_layouts()
    configs = Any[("annulus (2, 1)", PolarAnnulus(1.0, 2.0, (2, 1)), (;)),
                  ("seven-patch (2, 1)", SevenPatchBall(1.0, 3.0, (2, 1)), (;)),
                  ("thirteen-patch (2, 1, 1)", ThirteenPatchBall(1.0, 2.0, 3.0, (2, 1, 1)),
                   (;)),
                  ("thirteen-patch (2, 1, 1), graded",
                   ThirteenPatchBall(1.0, 2.0, 3.0, (2, 1, 1); grading=(2.5, 1.0)), (;)),
                  ("six-patch shell (2, 1)", SixPatchShell(1.0, 2.0, (2, 1)), (;))]
    reduced = Any[("seven-patch (2, 1), $sym", SevenPatchBall(1.0, 3.0, (2, 1); symmetry=sym),
                sym)
               for sym in (:bitant, :quadrant, :octant, :quarter, :half, :quarter_bitant,
                           :half_bitant)]
    push!(reduced, ("thirteen-patch (2, 1, 1), bitant",
                    ThirteenPatchBall(1.0, 2.0, 3.0, (2, 1, 1); symmetry=:bitant), :bitant))
    for sym in (:octant, :quarter)
        push!(reduced, ("six-patch shell (2, 1), $sym",
                        SixPatchShell(1.0, 2.0, (2, 1); symmetry=sym), sym))
    end
    for (name, layout, sym) in reduced
        mirrors, turn = TreeMultiPatch.symmetry_parts(sym)
        kw = (;)
        any(mirrors) && (kw = merge(kw, (parity=[(EvenParity, EvenParity, EvenParity),
                                                 ntuple(a -> mirrors[a] ? OddParity :
                                                                          EvenParity, 3)],)))
        turn == 1 && (kw = merge(kw, (rotation=(1, 2),)))
        turn == 2 && (kw = merge(kw, (halfturn=(1, 2),)))
        push!(configs, (name, layout, kw))
    end
    return configs
end

const UNIFIED_OPS = Operators(prolongation=4, restriction=4, glue=4)
const UNIFIED_HOOK = CellBoundary(WithPatch((ξ, p, v, δ) -> 0.0))

function unified_set(layout::PatchLayout{D}, kw) where {D}
    forest = layout_forest(layout; N=4)
    fs = FieldSet(forest, 2; G=2, centering=vertexcentered(D), glue=:interpolate, kw...)
    return fs, GhostSchedule(fs, UNIFIED_OPS; atlas=layout)
end

# The index-space Laplacian of every variable, unscaled, as in TreeAMR's
# `test/unified_tests.jl`: it reads a point's neighbours on every side, and
# so its ghosts, which is all the rule needs. The two neighbours are added
# first, so that a point and its image under a turn compute the same bits.
@kernel function unified_lap_kernel!(du, @Const(work), ::Val{D}, ::Val{G},
                                     nvars::Int) where {D,G}
    I = @index(Global, NTuple)
    b = I[D + 1]
    inner = ntuple(d -> I[d], Val(D))
    c = ntuple(d -> I[d] + G[d], Val(D))
    @inbounds for v in 1:nvars
        u0 = work[c..., v, b]
        lap = zero(eltype(du))
        for d in 1:D
            up = Base.setindex(c, c[d] + 1, d)
            um = Base.setindex(c, c[d] - 1, d)
            lap += (work[up..., v, b] + work[um..., v, b]) - 2 * u0
        end
        du[inner..., v, b] = lap / 8
    end
end

# The right-hand side as the rule writes it, and without its `unify!`.
function unified_rhs!(du, u, fs::FieldSet{T,D}, sched; unify=true) where {T,D}
    scatter!(fs, u)
    fill_ghosts!(fs, sched; boundary=UNIFIED_HOOK)
    map_blocks!(unified_lap_kernel!, fs, statearray(du, fs), fs.work, Val(D), Val(fs.G),
                fs.nvars)
    unify && unify!(du, fs, sched)
    return du
end

# One classical RK4 step: pointwise linear combinations of the state and
# the right-hand sides, as any explicit integrator forms.
function unified_rk4(u, dt, rhs!)
    k1 = rhs!(similar(u), u)
    k2 = rhs!(similar(u), u .+ (dt / 2) .* k1)
    k3 = rhs!(similar(u), u .+ (dt / 2) .* k2)
    k4 = rhs!(similar(u), u .+ dt .* k3)
    return u .+ (dt / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end

# The largest value of every odd variable on its mirror planes, found by
# the points' positions, at every copy. The positions go through the set's
# own working array, one coordinate at a time, which overwrites it.
function odd_on_mirrors(x, fs::FieldSet{T,D}, layout) where {T,D}
    X = map(1:D) do a
        fill_by_coordinates!(WithPatch((ξ, p, v) -> chart_map(layout, ξ, p)[a]), fs)
        pos = statevector(fs)
        gather!(pos, fs)
        statearray(pos, fs)
    end
    A = statearray(x, fs)
    worst, count = 0.0, 0
    for b in axes(A, D + 2), I in CartesianIndices(axes(A)[1:D]), v in 1:fs.nvars,
        a in 1:D
        if fs.parity[v][a] === OddParity && abs(X[a][Tuple(I)..., v, b]) < 1e-12
            worst = max(worst, abs(A[Tuple(I)..., v, b]))
            count += 1
        end
    end
    return worst, count
end

# `unify!` idempotent is what lets the rule be checked with zero tolerance.
# Before TreeAMR's fix of 2026-12-01, on a reduced ball where a mirror
# plane meets a glue the set is interpolated at, stage P zeroed an odd
# variable only at the lowest patch's copy and stage A averaged that zero
# with the other patches' copies, so every `unify!` and every fill halved
# the value there instead of zeroing it.
@testset "unify! is idempotent, and an odd variable is zero on a mirror plane: $name" for
        (name, layout, kw) in unified_layouts()
    fs, sched = unified_set(layout, kw)
    v = rand(MersenneTwister(5), statelength(fs)) .- 0.5
    a = unify!(copy(v), fs, sched)
    @test isequal(unify!(copy(a), fs, sched), a)
    @test !isunified(v, fs, sched)
    @test isunified(a, fs, sched)
    if fs.parity !== nothing
        scatter!(fs, v)
        fill_ghosts!(fs, sched; boundary=UNIFIED_HOOK)
        w = statevector(fs)
        gather!(w, fs)
        for x in (a, w)
            worst, count = odd_on_mirrors(x, fs, layout)
            @test count > 0
            @test worst == 0
        end
    end
end

# The rule itself on the layouts: a state that starts unified and is
# advanced by a right-hand side ending with `unify!(du, …)` is unified bit
# for bit after every step. Without it, the copies across a glue the set
# is interpolated at drift apart at the first step, since each patch's
# stencil there reads its own interpolated ghosts; the annulus's glue is
# aligned, its interpolation of width one, and its copies' stencils agree.
@testset "A state stays unified bit for bit through RK4 steps: $name" for
        (name, layout, kw) in unified_layouts()
    fs, sched = unified_set(layout, kw)
    D = dimension(layout)
    mirrors = fs.parity === nothing ? ntuple(_ -> false, D) :
              ntuple(a -> fs.parity[2][a] === OddParity, D)
    # Over a tuple, not a range: the fill's kernel is device code on the
    # CPU too (TreeAMR 0.4), and a reduction over a range recurses.
    odd(x) = prod(ntuple(a -> mirrors[a] ? x[a] : one(x[a]), Val(length(x))))
    data(x, v) = sin(1.3 * x[1] + 0.7 * v) * cos(0.9 * x[end]) * (v == 2 ? odd(x) : 1.0)
    fill_by_coordinates!(WithPatch((ξ, p, v) -> data(chart_map(layout, ξ, p), v)), fs)
    fill_ghosts!(fs, sched; boundary=UNIFIED_HOOK)
    u0 = statevector(fs)
    gather!(u0, fs)
    @test isunified(u0, fs, sched)
    u, steps = u0, 0
    for _ in 1:3
        u = unified_rk4(u, 0.1, (du, u) -> unified_rhs!(du, u, fs, sched))
        steps += isunified(u, fs, sched)
    end
    @test steps == 3
    raw = unified_rk4(u0, 0.1, (du, u) -> unified_rhs!(du, u, fs, sched; unify=false))
    @test isunified(raw, fs, sched) == (layout isa PolarAnnulus)
end
