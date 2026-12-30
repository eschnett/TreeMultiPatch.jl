# The six-patch shell: the ball `|x| ≤ R1` with the ball `|x| < R0`
# excised, as six shells over the faces of a cube, the thirteen-patch
# ball's outer layer standing alone. Every shell's radial coordinate is
# one function of the radius, increasing outward, and its tangential
# coordinates the gnomonic ones of `x/|x|`. See "The six-patch shell" in
# CODE.md.

"""
    SixPatchShell{T}(R0, R1, roots; grading=0, ties=:mirror)
    SixPatchShell(R0, R1, roots; grading=0, ties, symmetry=nothing)
    SixPatchShell{T}(shell)

The spherical shell `R0 ≤ |x| ≤ R1`, a ball with a ball excised, as six
patches with `roots = (n, m)`: the shells over the faces `(k, s)` of a
cube in the order `(1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (3, 1)`, each
of `m` roots along its radial dimension `k` and `n` along the other two.
Patch `p`'s logical box maps to

    c_k = s,   c_j = 2ξ_j/n - 1 (j ≠ k)
    η = ξ_k/m,   ρ = (e^{αη} - 1)/(e^α - 1)   (ρ = η for α = 0)
    x = (R0 + (R1 - R0) ρ) c/|c|

so that the inner sphere `|x| = R0` is every shell's low face along `k`
and the outer sphere `|x| = R1` its high face, both unglued, and the
shells over the cube's low faces, `s = -1`, are left-handed. These are
[`ThirteenPatchBall`](@ref)'s outer shells, with the seven-patch ball's
grading: for `grading = α > 0` the radial elements widen outward by one
ratio from each to the next, the outermost `e^α` times as wide as the
innermost.

The shells are glued to each other by the balls' quarter turns, which
carry each one's radial dimension onto the other's. Since `ξ_k` is one
function of `|x|` on all six, [`chart_aligned`](@ref) declares the radius
between any two, and `√g = r² r′ ⋅ (2/n)² (1 + c_a² + c_b²)^{-3/2}`, `r′ =
dr/dξ_k`, is a radial factor times an angular one that is the same on all
six ([`factored_volume`](@ref)). The map is defined past every box: `c_j`
past `±1` continues the face's plane, and the radius continues along its
line, below the inner sphere while `r > 0`. `0 < R0 < R1`.
`SixPatchShell{T}(shell)` is the same shell with its parameters in `T`.

`ties` and `symmetry` are [`SevenPatchBall`](@ref)'s: a point on the
plane `|x| = |y|` lies between the `x` and the `y` shell, and `symmetry`
reduces the shell by mirror planes and turns about `z`
([`SymmetricBall`](@ref)), cutting the shells at their mid-planes, so `n`
must then be even.
"""
struct SixPatchShell{T} <: PatchLayout{3,T}
    R0::T
    R1::T
    roots::NTuple{2,Int}
    grading::T                   # α
    turnties::Bool               # ties = :turn

    function SixPatchShell{T}(R0, R1, roots::NTuple{2,Integer}; grading=0,
                              ties=:mirror) where {T}
        0 < R0 < R1 || throw(ArgumentError(
            "a shell needs 0 < R0 < R1, the radii of the excised and the outer sphere, " *
            "got R0 = $R0 and R1 = $R1"))
        all(>(0), roots) || throw(ArgumentError(
            "every patch of the shell needs a positive number of roots along each " *
            "dimension, got $roots"))
        isfinite(grading) || throw(ArgumentError(
            "the shell's radial grading must be finite, got $grading"))
        return new{T}(T(R0), T(R1), Int.(roots), T(grading), turn_ties(ties))
    end
end

function SixPatchShell{T}(R0, R1, roots; grading=0, ties=:mirror) where {T}
    length(roots) == 2 || throw(ArgumentError(
        "the six-patch shell takes roots = (n, m), across each shell and along its " *
        "radius, got $(repr(roots))"))
    return SixPatchShell{T}(R0, R1, Tuple(roots); grading=grading, ties=ties)
end
SixPatchShell{T}(b::SixPatchShell) where {T} =
    SixPatchShell{T}(b.R0, b.R1, b.roots; grading=b.grading, ties=ball_ties(b))
function SixPatchShell(R0, R1, roots; grading=0, symmetry=nothing,
                       ties=symmetry_ties(symmetry))
    b = SixPatchShell{float(promote_type(typeof(R0), typeof(R1)))}(R0, R1, roots;
                                                                   grading=grading,
                                                                   ties=ties)
    return symmetry === nothing ? b : symmetric(b, symmetry)
end

npatches(::SixPatchShell) = 6
layout_name(::SixPatchShell) = "the six-patch shell"
outer_radius(b::SixPatchShell) = b.R1
inner_radius(b::SixPatchShell) = b.R0

# The face `(k, s)` patch `p` lies over; every patch is an outer shell in
# the balls' sense, its `x` the radius times `c/|c|`.
@inline ball_shell(::SixPatchShell, p) = (shell_of(p)..., true)

patch_roots(b::SixPatchShell, p) =
    (k = radial_dimension(b, p); ntuple(j -> j == k ? b.roots[2] : b.roots[1], 3))
radial_dimension(::SixPatchShell, p) = first(shell_of(p))

# Patch `p`'s `(k, s)`, the point `c` of the unit cube's face over which
# `ξ` lies, and the radial profile at `ξ_k`, in the map's number type.
@inline function shell_point(b::SixPatchShell, ξ, p)
    ξ, R = evalpoint(b, ξ)
    n, m = b.roots
    k, s = shell_of(p)
    prof = radius_profile(pick(ξ, k), m, convert(R, b.R0), convert(R, b.R1),
                          convert(R, b.grading))
    return k, shell_face(one(R), n, ξ, k, s), 2 / convert(R, n), prof
end

@inline function TreeAMR.chart_map(b::SixPatchShell, ξ, p)
    _, c, _, prof = shell_point(b, ξ, p)
    return shell_position(c, prof[1], prof[4])
end

@inline function TreeAMR.chart_jacobian(b::SixPatchShell, ξ, p)
    k, c, a, prof = shell_point(b, ξ, p)
    return shell_jacobian(c, k, a, prof)
end

@inline function TreeAMR.chart_hessian(b::SixPatchShell, ξ, p)
    k, c, a, prof = shell_point(b, ξ, p)
    return shell_hessian(c, k, a, prof)
end

# A point within a few roundings of the inner sphere `|x| = R0` is on it.
@inline outside_sphere(r2, R0) = r2 >= (R0 * (1 - 8 * eps(typeof(R0))))^2

# Nothing inside the inner sphere or outside the outer one, each within a
# few roundings; otherwise the shell over the face `x` is parallel to, by
# the balls' tie rule, its tangential coordinates from `c = x/|x_k|` and
# its radial one from `|x|` alone.
@inline function TreeAMR.chart_locate(b::SixPatchShell{T}, y) where {T}
    R = promote_type(T, typeof(y[1]), typeof(y[2]), typeof(y[3]))
    x = ntuple(i -> convert(R, y[i]), Val(3))
    n, m = b.roots
    R0, R1 = convert(R, b.R0), convert(R, b.R1)
    r2 = x[1]^2 + x[2]^2 + x[3]^2
    outside_sphere(r2, R0) && inside_sphere(r2, R1) || return nothing
    k = largest_dimension(x, b.turnties)
    ξ, s, _ = face_point(x, k, n)
    ρ = clamp((sqrt(r2) - R0) / (R1 - R0), zero(R), one(R))
    ξk = clamp(m * ungraded(ρ, convert(R, b.grading)), zero(R), convert(R, m))
    return with_radial(ξ, ξk, k), shell_index(k, s) - 1
end

# `ξ_k` is one function of `|x|` on every shell, graded or not.
chart_aligned(b::SixPatchShell, p, q) =
    p == q ? (true, true, true) : ntuple(e -> e == radial_dimension(b, q), Val(3))

# `√g = r² r′ ⋅ (2/n)² (1 + c_a² + c_b²)^{-3/2}`, as on the thirteen-patch
# ball's outer shells, with `r′ = (R1 - R0)ρ′/m`.
factored_volume(b::SixPatchShell, p) = radial_dimension(b, p)
angular_class(::SixPatchShell, p) = 1

@inline function radial_volume(b::SixPatchShell, ξk, p)
    R = promote_type(typeof(b.R0), typeof(ξk))
    _, _, _, r, r′, _ = radius_profile(convert(R, ξk), b.roots[2], convert(R, b.R0),
                                       convert(R, b.R1), convert(R, b.grading))
    return r^2 * r′
end

@inline angular_volume(b::SixPatchShell, ξ⊥, p) = gnomonic_volume(b.roots[1], ξ⊥)

# The quarter turns between the six shells, the balls' glue within a layer;
# the spheres are unglued.
function layout_glue(::SixPatchShell)
    glue = glue_list(Val(3))
    index(k, s) = shell_index(k, s) - 1
    for (k, s) in SHELLS
        quarter_turns!(glue, index, k, s)
    end
    return glue
end
