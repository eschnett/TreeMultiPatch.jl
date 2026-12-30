# The seven-patch and the thirteen-patch ball: a cube, six shells over
# its faces that blend its flat faces into a sphere, and for the
# thirteen-patch ball six more shells outside that sphere whose radial
# coordinate is the radius. Every shell's radial coordinate increases
# outward, so the outer sphere is every outermost shell's high face. See
# "The balls" in CODE.md.
#
# Each shell's map has the form `x = (A + B/|f|) f`, with `f = Lc c` the
# point of the cube's face over which `ξ` lies, `c_k = s`, `c_j = 2ξ_j/n
# - 1` across it, and `A`, `B` functions of the radial coordinate `ξ_k`
# alone (`blended_profile`, `radius_profile`). So `x` is parallel to `f`,
# which is what inverts the map in closed form, and one routine
# differentiates every shell (`shell_jacobian`, `shell_hessian`).
#
# What `chart_map`, `chart_jacobian` and `chart_hessian` evaluate is written
# with `@ntuple`, whose counts are literal, and `ifelse`, with no closure
# (`ntuple`, a local function, a broadcast) and no run-time index into a
# tuple: a device compiler leaves a large closure as a call ("Code
# structure" in CODE.md).

# The shells' cube faces `(k, s)`, in patch order 2–7.
const SHELLS = ((1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (3, 1))

# The `i`-th of them by arithmetic, `SHELLS[i]` without the run-time index
# into a global tuple, which a device kernel would read from memory it may
# not reach.
@inline shell_of(i) = ((i - 1) ÷ 2 + 1, isodd(i) ? -1 : 1)

# The patch number of the (inner) shell over face `(k, s)`.
shell_index(k, s) = 1 + 2(k - 1) + (s == 1 ? 2 : 1)

# The face side, 1 or 2, a step along the sign `s` leaves through.
shell_side(s) = s == 1 ? 2 : 1

# The cube's `x = Lc(2ξ/n - 1)`, written `(2Lc/n)ξ - Lc`, as `affine_map`
# gives it: exact where the step `2Lc/n` and `ξ` are dyadic, so that the
# cube's nodes lie where a brick of the same step places them.
@inline cube_position(Lc, n, ξ) = @ntuple 3 i -> (2Lc / n) * ξ[i] - Lc

@inline function cube_jacobian(Lc, n, ::Type{R}) where {R}
    a, z = 2Lc / n, zero(R)
    return ((a, z, z), (z, a, z), (z, z, a))
end

@inline function cube_hessian(::Type{R}) where {R}
    z = zero(R)
    Z = ((z, z, z), (z, z, z), (z, z, z))
    return (Z, Z, Z)
end

# The point of the cube's face `(k, s)`, of half-width `Lc` and `n` roots
# along each tangential dimension, over which logical `ξ` lies; past the
# box, `|c_j| > 1`, it is the face's plane continued.
@inline shell_face(Lc, n, ξ, k, s) =
    @ntuple 3 j -> ifelse(j == k, s * Lc, Lc * (2 * ξ[j] / n - 1))

# The blended shell's `A = 1 - ρ` and `B = Rρ` with their first and second
# derivatives along `ξ_k`, `ρ` the fraction of the way from the cube's
# face to the sphere `|x| = R` at `η = ξ_k/m`, graded by `α`:
# `ρ = (e^{αη} - 1)/(e^α - 1)`, `ρ = η` for `α = 0`. Past the box `η < 0`
# reaches into the cube and `η > 1` beyond the sphere.
@inline function blended_profile(ξk, m, R, α)
    ρ, ρ′, ρ″ = graded(ξk / m, α)
    return (1 - ρ, -ρ′ / m, -ρ″ / m^2, ρ * R, R * ρ′ / m, R * ρ″ / m^2)
end

# The grading `ρ = (e^{αη} - 1)/(e^α - 1)` of `η` with its first and
# second derivatives, `ρ = η` for `α = 0`, and its inverse.
@inline function graded(η, α)
    iszero(α) && return η, one(η), zero(η)
    E = exp(α) - 1
    e = exp(α * η)
    return (e - 1) / E, α * e / E, α^2 * e / E
end
@inline ungraded(ρ, α) = iszero(α) ? ρ : log(1 + ρ * (exp(α) - 1)) / α

# A shell whose `A = 0` and `B = r = R0 + (R1 - R0)ρ(ξ_k/m)`, the radius,
# graded by `α`: the thirteen-patch ball's outer shells (`α = 0`) and the
# six-patch shell.
@inline function radius_profile(ξk, m, R0, R1, α)
    z = zero(ξk)
    ρ, ρ′, ρ″ = graded(ξk / m, α)
    return (z, z, z, R0 + (R1 - R0) * ρ, (R1 - R0) * ρ′ / m, (R1 - R0) * ρ″ / m^2)
end

# The thirteen-patch ball's graded radius: the spacing `r′ ∝ 1 + u`, `u =
# e^{β(ξ_k - ξg)}`, uniform to within `e^{-β(ξg - ξ_k)}` inside the knee
# `ξg` and growing by `e^β` a root beyond it, smooth throughout. `P` is its
# integral from 0, `ξ_k + (u - e^{-βξg})/β`, written `ξ_k - u (e^{-βξ_k} -
# 1)/β`, which neither cancels near `ξ_k = 0` nor overflows where `e^{βξ_k}`
# would; with its first and second derivatives.
@inline function growth(ξk, ξg, β)
    u = exp(β * (ξk - ξg))
    return ξk - u * expm1_local(-β * ξk) / β, 1 + u, β * u
end

# The outer shell's `A = 0` and `B = r = Rm + (R1 - Rm) P(ξ_k)/P(m′)`, the
# graded radius from `Rm` at `ξ_k = 0` to `R1` at `ξ_k = m′`.
@inline function growth_profile(ξk, m′, Rm, R1, ξg, β)
    z = zero(ξk)
    P, P′, P″ = growth(ξk, ξg, β)
    K = (R1 - Rm) / first(growth(oftype(ξk, m′), ξg, β))
    return (z, z, z, Rm + K * P, K * P′, K * P″)
end

# Its inverse: `ξ_k` at the fraction `ρ` of the way from `Rm` to `R1`, the
# root of `P(ξ_k) = s = ρ P(m′)`. `P` is increasing and convex, and both
# `P ≥ ξ_k` and `P ≥ (u - e^{-βξg})/β` for `ξ_k ≥ 0`, so the smaller of
# their roots lies above `P`'s, and Newton's iteration from there falls
# monotonically onto it; it stops where rounding stops the fall.
@inline function growth_radial(ρ, m′, ξg, β)
    M = oftype(ρ, m′)
    s = ρ * first(growth(M, ξg, β))
    ξ = min(s, ξg + log(β * s + exp(-β * ξg)) / β)
    for _ in 1:64
        P, P′, _ = growth(ξ, ξg, β)
        ξn = ξ - (P - s) / P′
        ξn < ξ || break
        ξ = ξn
    end
    return clamp(ξ, zero(ρ), M)
end

# The knee `ξg` that puts the radius `Rg` on it, `r(ξg) = Rg`, by
# bisection: `r(ξg)`'s fraction of the way from `Rm` to `R1`, `P(ξg)/P(m′)`
# with the knee at `ξg`, rises from 0 to 1 as `ξg` goes from 0 to `m′`.
function growth_knee(Rm, Rg, R1, m′, β)
    γ = (Rg - Rm) / (R1 - Rm)
    lo, hi = zero(γ), oftype(γ, m′)
    while true
        mid = (lo + hi) / 2
        lo < mid < hi || return mid
        frac = first(growth(mid, mid, β)) / first(growth(oftype(γ, m′), mid, β))
        frac < γ ? (lo = mid) : (hi = mid)
    end
end

@inline function shell_position(f, A, B)
    nf = sqrt(f[1]^2 + f[2]^2 + f[3]^2)
    return @ntuple 3 i -> A * f[i] + (B / nf) * f[i]
end

# The shell's `G = A + Bq`, `q = 1/|f|`, and its first derivatives, with
# `q`'s: the parts both the Jacobian and the Hessian need. Across `k`,
# `∂_j f = a e_j` with `a = 2Lc/n`, so `∂_j q = -a f_j q³`; `∂_k q = 0`.
@inline function shell_parts(f, k, a, prof)
    A, A′, _, B, B′, _ = prof
    q = inv(sqrt(f[1]^2 + f[2]^2 + f[3]^2))
    q3 = q^3
    dq = @ntuple 3 e -> ifelse(e == k, zero(q), -a * f[e] * q3)
    G = A + B * q
    dG = @ntuple 3 e -> ifelse(e == k, A′ + B′ * q, zero(q)) + B * dq[e]
    return q, q3, dq, G, dG
end

# `∂_e f_i`: `a` on the diagonal across `k`, zero otherwise.
@inline face_derivative(e, i, k, a) = ifelse((e != k) & (i == e), a, zero(a))

# `∂_e x_i = ∂_e G f_i + G ∂_e f_i`.
@inline function shell_jacobian(f, k, a, prof)
    _, _, _, G, dG = shell_parts(f, k, a, prof)
    return @ntuple 3 i -> (@ntuple 3 e -> dG[e] * f[i] + G * face_derivative(e, i, k, a))
end

# `∂_eb G` of the shell over `k`, from `shell_parts` and the profile's
# second derivatives, with `∂_eb q = a²(3 f_e f_b q⁵ - δ_eb q³)` across `k`.
@inline function shell_second(e, b, f, k, a, prof, q, q3, q5, dq)
    _, _, A″, B, B′, B″ = prof
    z = zero(q)
    ddq = ifelse((e == k) | (b == k), z,
                 a^2 * (3 * (f[e] * f[b]) * q5 - ifelse(e == b, q3, z)))
    return ifelse((e == k) & (b == k), A″ + B″ * q, z) + ifelse(e == k, B′ * dq[b], z) +
           ifelse(b == k, B′ * dq[e], z) + B * ddq
end

# `∂_e∂_b x_i = ∂_eb G f_i + ∂_e G ∂_b f_i + ∂_b G ∂_e f_i`, `f` being
# affine in `ξ`. `∂_eb G` is formed once for each of its six components.
@inline function shell_hessian(f, k, a, prof)
    q, q3, dq, _, dG = shell_parts(f, k, a, prof)
    q5 = q3 * q^2
    D11 = shell_second(1, 1, f, k, a, prof, q, q3, q5, dq)
    D12 = shell_second(1, 2, f, k, a, prof, q, q3, q5, dq)
    D13 = shell_second(1, 3, f, k, a, prof, q, q3, q5, dq)
    D22 = shell_second(2, 2, f, k, a, prof, q, q3, q5, dq)
    D23 = shell_second(2, 3, f, k, a, prof, q, q3, q5, dq)
    D33 = shell_second(3, 3, f, k, a, prof, q, q3, q5, dq)
    ddG = ((D11, D12, D13), (D12, D22, D23), (D13, D23, D33))
    return @ntuple 3 i -> (@ntuple 3 e -> (@ntuple 3 b ->
        ddG[e][b] * f[i] + dG[e] * face_derivative(b, i, k, a) +
        dG[b] * face_derivative(e, i, k, a)))
end

# Where `x` lies relative to the cube `[-Lc, Lc]³`: inside it, with the
# cube's `ξ`; or over its face `(k, s)`, `k` the dimension of largest
# `|x_k|`, with the face's tangential `ξ` and `c = x/|x_k|`, since a
# shell's `x` is parallel to its `f = Lc c`. A tie goes to `x` or `y`
# before `z`, and between `x` and `y` by the ball's `ties` ("Ties between
# shells" in CODE.md): to `x` (`turnties = false`), or to `x` where `x` and
# `y` have the same sign and to `y` where not (`turnties = true`).
@inline function ball_face(x, Lc, n, turnties::Bool)
    R = typeof(Lc)
    k = largest_dimension(x, turnties)
    axk = abs(x[k])
    if axk <= Lc
        ξ = ntuple(j -> clamp((x[j] + Lc) / (2Lc / n), zero(R), convert(R, n)), Val(3))
        return true, ξ, k, 1, axk, axk
    end
    ξ, s, nc = face_point(x, k, n)
    return false, ξ, k, s, axk, nc
end

# The dimension `k` of largest `|x_k|`, a tie broken as `ball_face` says.
@inline function largest_dimension(x, turnties::Bool)
    ax = abs.(x)
    xwins = ax[1] > ax[2] ||
            (ax[1] == ax[2] && (!turnties || signbit(x[1]) == signbit(x[2])))
    return xwins ? (ax[1] >= ax[3] ? 1 : 3) : (ax[2] >= ax[3] ? 2 : 3)
end

# Over the face `(k, s)` that `x` lies over, `s` the sign of `x_k`: the
# shell's tangential `ξ` from `c = x/|x_k|`, zero along `k`, with `s` and
# `|c|`.
@inline function face_point(x, k, n)
    R = typeof(x[1])
    s = x[k] < 0 ? -1 : 1
    axk = abs(x[k])
    c = ntuple(j -> x[j] / axk, Val(3))
    ξ = ntuple(j -> j == k ? zero(R) : clamp(n * (c[j] + 1) / 2, zero(R), convert(R, n)),
               Val(3))
    return ξ, s, sqrt(c[1]^2 + c[2]^2 + c[3]^2)
end

# The radial `ξ_k` of a blended shell at `x` over face `k`: `|x_k| = G Lc`
# and `G = 1 + ρ(R/|f| - 1)`, so `ρ = (|x_k|/Lc - 1)/(R/(Lc|c|) - 1)`,
# and `η` inverts the grading.
@inline function blended_radial(axk, nc, Lc, m, R, α)
    ρ = clamp((axk / Lc - 1) / (R / (Lc * nc) - 1), zero(R), one(R))
    return clamp(m * ungraded(ρ, α), zero(R), oftype(R, m))
end

# `ξ` with `ξk` along `k`: `Base.setindex` with a run-time index infers
# as a tuple of `Any`, which a device kernel cannot compile.
@inline with_radial(ξ, ξk, k) = ntuple(j -> j == k ? ξk : ξ[j], Val(3))

# A point within a few roundings of the sphere `|x| = R1` is on it.
@inline inside_sphere(r2, R1) = r2 <= (R1 * (1 + 8 * eps(typeof(R1))))^2

"""
    SevenPatchBall{T}(Lc, R1, roots; grading=0, ties=:mirror)
    SevenPatchBall(Lc, R1, roots; grading=0, ties, symmetry=nothing)
    SevenPatchBall{T}(ball)

The ball `|x| ≤ R1` as seven patches, with `roots = (n, m)`:

- patch 1, the cube `[-Lc, Lc]³`, of `(n, n, n)` roots: its logical box
  `[0, n]³` maps to `x = Lc (2ξ/n - 1)`;
- patches 2–7, the shells over the cube's faces `(k, s)` in the order
  `(1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (3, 1)`, each of `m` roots
  along its radial dimension `k` and `n` along the other two. Its logical
  box maps to

      c_k = s,   c_j = 2ξ_j/n - 1 (j ≠ k),   f = Lc c
      η = ξ_k/m,   ρ = (e^{αη} - 1)/(e^α - 1)   (ρ = η for α = 0)
      x = (1 - ρ) f + ρ R1 f/|f|

  so that its inner face, `ξ_k = 0`, is the cube's face, flat, and its
  outer face, `ξ_k = m`, the sphere `|x| = R1`. Each tangential dimension
  `j` of a shell runs along `x_j`, and `ξ_k` increases outward on every
  shell, so that the sphere is every shell's high face along `k`; the
  shells over the cube's low faces, `s = -1`, are left-handed.

The cube is glued to each shell's inner face, by the identity over the
cube's high faces and by a reversal of `k` over its low faces, which are
glued low to low; the shells are glued to each other by quarter turns
that carry each one's radial dimension onto the other's. The map is
defined past every box: `c_j` past `±1` continues the face's plane, `η < 0`
reaches into the cube, `η > 1` past the sphere.

The radial coordinate is uniform for `grading = α = 0`. For `α > 0` the
shells' radial elements widen outward by one ratio from each to the next,
the outermost `e^α` times as wide as the innermost. `R1 > √3 Lc`, so
that the cube's corners lie inside the sphere and the map is one to one.
`SevenPatchBall{T}(ball)` is the same ball with its parameters in `T`.

`ties` says which shell `chart_locate` gives a point on the plane
`|x| = |y|` between the `x` and `y` shells: `:mirror`, the `x` shell,
which keeps the ball's mirror symmetries in its discretization, or
`:turn`, the `x` shell where `x` and `y` have the same sign and the `y`
shell where not, which keeps its turns about `z`. No rule keeps both,
since the mirror `x ↔ y` swaps the two shells at a tie. A ghost
interpolated at such a point reads one shell's copy of the face, and the
copies differ by the truncation error, so a run of the ball has exactly
the symmetries its `ties` keeps ("Ties between shells" in `CODE.md`).
Without `symmetry` the default is `:mirror`; with one (`SymmetricBall`)
the full ball takes the rule its symmetry keeps, `:turn` under a quarter
turn and `:mirror` otherwise, and refuses one that does not.
"""
struct SevenPatchBall{T} <: PatchLayout{3,T}
    Lc::T
    R1::T
    roots::NTuple{2,Int}
    grading::T                   # α
    turnties::Bool               # ties = :turn

    function SevenPatchBall{T}(Lc, R1, roots::NTuple{2,Integer}; grading=0,
                               ties=:mirror) where {T}
        0 < Lc || throw(ArgumentError(
            "the cube's half-width Lc must be positive, got $Lc"))
        R1 > sqrt(3) * Lc || throw(ArgumentError(
            "the outer radius R1 = $R1 must exceed √3 Lc = $(sqrt(3) * Lc), so that " *
            "the cube's corners lie inside the sphere and every shell maps one to one"))
        all(>(0), roots) || throw(ArgumentError(
            "every patch of the ball needs a positive number of roots along each " *
            "dimension, got $roots"))
        isfinite(grading) || throw(ArgumentError(
            "the shells' radial grading must be finite, got $grading"))
        return new{T}(T(Lc), T(R1), Int.(roots), T(grading), turn_ties(ties))
    end
end

SevenPatchBall{T}(Lc, R1, roots; grading=0, ties=:mirror) where {T} =
    SevenPatchBall{T}(Lc, R1, Tuple(roots); grading=grading, ties=ties)
SevenPatchBall{T}(b::SevenPatchBall) where {T} =
    SevenPatchBall{T}(b.Lc, b.R1, b.roots; grading=b.grading, ties=ball_ties(b))
function SevenPatchBall(Lc, R1, roots; grading=0, symmetry=nothing,
                        ties=symmetry_ties(symmetry))
    b = SevenPatchBall{float(promote_type(typeof(Lc), typeof(R1)))}(Lc, R1, roots;
                                                                    grading=grading,
                                                                    ties=ties)
    return symmetry === nothing ? b : symmetric(b, symmetry)
end

# `ties` as the ball stores it, `isbits`, and back.
function turn_ties(ties)
    ties in (:mirror, :turn) || throw(ArgumentError(
        "ties = $(repr(ties)) is neither :mirror (a point on |x| = |y| goes to the x " *
        "shell, keeping the mirrors) nor :turn (to the x shell where x and y have the " *
        "same sign, keeping the turns about z)"))
    return ties === :turn
end
ball_ties(b) = b.turnties ? :turn : :mirror

"""
    ThirteenPatchBall{T}(Lc, Rm, R1, roots; grading=nothing, ties=:mirror)
    ThirteenPatchBall(Lc, Rm, R1, roots; grading=nothing, ties, symmetry=nothing)
    ThirteenPatchBall{T}(ball)

The ball `|x| ≤ R1` as thirteen patches, with `roots = (n, m, m′)`: the
seven-patch ball of [`SevenPatchBall`](@ref) out to the middle sphere
`|x| = Rm`, ungraded, and six shells around it whose radial coordinate is
the radius.

- patch 1, the cube `[-Lc, Lc]³`, of `(n, n, n)` roots, `x = Lc (2ξ/n - 1)`;
- patches 2–7, the inner shells over the cube's faces `(k, s)` in the
  order `(1, -1), (1, 1), (2, -1), (2, 1), (3, -1), (3, 1)`, of `m` roots
  along `k` and `n` along the other two: [`SevenPatchBall`](@ref)'s shells
  with `Rm` for `R1`;
- patches 8–13, the outer shells over the same faces in the same order,
  of `m′` roots along `k` and `n` along the other two:

      c_k = s,   c_j = 2ξ_j/n - 1 (j ≠ k)
      x = r(ξ_k) c/|c|,   r(ξ_k) = Rm + (R1 - Rm) ξ_k/m′   (no grading)

  so that `ξ_k` is a function of `r = |x|` alone, increasing outward, and
  the other two coordinates of `x/r` alone, the same functions as on the
  inner shells' outer face.

With `grading = (Rg, β)` the outer shells' radius is uniform out to
about `Rg` and grows beyond it, smoothly:

    r′(ξ_k) ∝ 1 + e^{β(ξ_k - ξg)},   r(0) = Rm,   r(ξg) = Rg,   r(m′) = R1

The radial spacing is uniform to within `e^{-β(ξg - ξ_k)}` inside `Rg`,
twice that at `Rg`, and grows by a factor `e^β` a root beyond: a wave zone
inside `Rg` at one spacing, and a far region whose spacing may grow. The
constructor finds the knee `ξg`; `Rm < Rg < R1` and `β > 0`. The map is
smooth, its Hessian included, and `chart_locate` inverts the radius by
Newton's iteration.

The cube–shell glue is the seven-patch ball's; each inner shell's outer
face is glued to the outer shell's inner face over the same cube face by
the identity, high to low; and the shells of each layer are glued to each
other by the seven-patch ball's quarter turns. So the outer sphere is
every outer shell's high face along `k`. Because the coordinates are
shared, [`chart_aligned`](@ref) declares the radius between two outer
shells, graded or not, and both angles between an inner and an outer
shell over the same face. On an outer shell `√g = r² r′ ⋅ (2/n)² (1 +
c_a² + c_b²)^{-3/2}`, `r′ = dr/dξ_k`, a radial factor times an angular
one that is the same on all six ([`factored_volume`](@ref)). `Rm > √3 Lc`
and `R1 > Rm`. `ThirteenPatchBall{T}(ball)` is the same ball with its
parameters in `T`. `ties` is [`SevenPatchBall`](@ref)'s.
"""
struct ThirteenPatchBall{T} <: PatchLayout{3,T}
    Lc::T
    Rm::T
    R1::T
    roots::NTuple{3,Int}
    Rg::T                        # the grading's radius; R1 without one
    growth::T                    # β, per root; 0 without a grading
    knee::T                      # ξg, r(ξg) = Rg; m′ without a grading
    turnties::Bool               # ties = :turn

    function ThirteenPatchBall{T}(Lc, Rm, R1, roots::NTuple{3,Integer};
                                  grading=nothing, ties=:mirror) where {T}
        0 < Lc || throw(ArgumentError(
            "the cube's half-width Lc must be positive, got $Lc"))
        Rm > sqrt(3) * Lc || throw(ArgumentError(
            "the middle radius Rm = $Rm must exceed √3 Lc = $(sqrt(3) * Lc), so that " *
            "the cube's corners lie inside the middle sphere and every inner shell " *
            "maps one to one"))
        R1 > Rm || throw(ArgumentError(
            "the outer radius R1 = $R1 must exceed the middle radius Rm = $Rm"))
        all(>(0), roots) || throw(ArgumentError(
            "every patch of the ball needs a positive number of roots along each " *
            "dimension, got $roots"))
        Rg, β, ξg = outer_grading(T, T(Rm), T(R1), Int(roots[3]), grading)
        return new{T}(T(Lc), T(Rm), T(R1), Int.(roots), Rg, β, ξg, turn_ties(ties))
    end
end

# The outer shells' `(Rg, β, ξg)` in `T` from `grading = (Rg, β)`, and `(R1,
# 0, m′)` without one.
function outer_grading(::Type{T}, Rm, R1, m′, grading) where {T}
    grading === nothing && return R1, zero(T), T(m′)
    grading isa Tuple{Real,Real} || throw(ArgumentError(
        "the outer shells' grading is (Rg, β), the radius out to which their radial " *
        "spacing is uniform and its growth rate per root beyond it, got " *
        "$(repr(grading))"))
    Rg, β = T(grading[1]), T(grading[2])
    Rm < Rg < R1 || throw(ArgumentError(
        "the grading's radius Rg = $Rg, where the outer shells' radial spacing starts " *
        "to grow, must lie between the middle radius Rm = $Rm and the outer radius " *
        "R1 = $R1"))
    0 < β < Inf || throw(ArgumentError(
        "the grading's growth rate β = $β per root must be positive and finite; a " *
        "radius linear in ξ_k is grading = nothing"))
    ξg = growth_knee(Rm, Rg, R1, m′, β)
    # The knee found puts `Rg` on the radius unless `e^{β(m′ - ξg)}`, the
    # growth from `Rg` to `R1`, overflows `T`.
    Pm = first(growth(T(m′), ξg, β))
    γ = (Rg - Rm) / (R1 - Rm)
    isfinite(Pm) && abs(first(growth(ξg, ξg, β)) / Pm - γ) <= sqrt(eps(T)) * γ ||
        throw(ArgumentError(
            "the outer shells' radial spacing would grow from Rg = $Rg to R1 = $R1 by " *
            "more than $T holds at β = $β per root; a smaller β, or Rg nearer R1"))
    return Rg, β, ξg
end

# `grading` as `ThirteenPatchBall`'s constructor takes it.
ball_grading(b::ThirteenPatchBall) = iszero(b.growth) ? nothing : (b.Rg, b.growth)

function ThirteenPatchBall{T}(Lc, Rm, R1, roots; grading=nothing, ties=:mirror) where {T}
    length(roots) == 3 || throw(ArgumentError(
        "the thirteen-patch ball takes roots = (n, m, m′), the cube's per side and the " *
        "inner and outer shells' radial ones, got $(repr(roots))"))
    return ThirteenPatchBall{T}(Lc, Rm, R1, Tuple(roots); grading=grading, ties=ties)
end
ThirteenPatchBall{T}(b::ThirteenPatchBall) where {T} =
    ThirteenPatchBall{T}(b.Lc, b.Rm, b.R1, b.roots; grading=ball_grading(b),
                         ties=ball_ties(b))
function ThirteenPatchBall(Lc, Rm, R1, roots; grading=nothing, symmetry=nothing,
                           ties=symmetry_ties(symmetry))
    b = ThirteenPatchBall{float(promote_type(typeof(Lc), typeof(Rm), typeof(R1)))}(
        Lc, Rm, R1, roots; grading=grading, ties=ties)
    return symmetry === nothing ? b : symmetric(b, symmetry)
end

const Ball{T} = Union{SevenPatchBall{T},ThirteenPatchBall{T}}

npatches(::SevenPatchBall) = 7
npatches(::ThirteenPatchBall) = 13
layout_name(::SevenPatchBall) = "the seven-patch ball"
layout_name(::ThirteenPatchBall) = "the thirteen-patch ball"
outer_radius(b::Ball) = b.R1
inner_radius(b::Ball) = zero(b.R1)

# The face `(k, s)` patch `p` lies over and whether it is an outer shell;
# `k = 0` for the cube.
@inline function ball_shell(b::SevenPatchBall, p)
    p == 1 && return 0, 1, false
    k, s = shell_of(p - 1)
    return k, s, false
end
@inline function ball_shell(b::ThirteenPatchBall, p)
    p == 1 && return 0, 1, false
    p <= 7 && return (shell_of(p - 1)..., false)
    return (shell_of(p - 7)..., true)
end

function patch_roots(b::Ball, p)
    n, m = b.roots[1], b.roots[2]
    k, _, outer = ball_shell(b, p)
    k == 0 && return (n, n, n)
    return ntuple(j -> j == k ? (outer ? b.roots[3] : m) : n, 3)
end

radial_dimension(b::Ball, p) = first(ball_shell(b, p))

# The radial profile of shell `p`, `(k, s, A, A′, A″, B, B′, B″)` at `ξ_k`,
# in `R`.
@inline function shell_profile(b::SevenPatchBall, p, ξ, ::Type{R}) where {R}
    k, s, _ = ball_shell(b, p)
    return k, s, blended_profile(pick(ξ, k), b.roots[2], convert(R, b.R1),
                                 convert(R, b.grading))
end
@inline function shell_profile(b::ThirteenPatchBall, p, ξ, ::Type{R}) where {R}
    k, s, outer = ball_shell(b, p)
    ξk = pick(ξ, k)
    outer || return k, s, blended_profile(ξk, b.roots[2], convert(R, b.Rm), zero(R))
    return k, s, outer_profile(b, ξk, R)
end

# The outer shells' radius at `ξ_k`: linear in `ξ_k` for `growth = 0`,
# what it was before the grading, otherwise graded.
@inline function outer_profile(b::ThirteenPatchBall, ξk, ::Type{R}) where {R}
    m′ = b.roots[3]
    Rm, R1, β = convert(R, b.Rm), convert(R, b.R1), convert(R, b.growth)
    iszero(β) && return radius_profile(ξk, m′, Rm, R1, zero(R))
    return growth_profile(ξk, m′, Rm, R1, convert(R, b.knee), β)
end

@inline function TreeAMR.chart_map(b::Ball, ξ, p)
    ξ, R = evalpoint(b, ξ)
    n = b.roots[1]
    Lc = convert(R, b.Lc)
    p == 1 && return cube_position(Lc, n, ξ)
    k, s, prof = shell_profile(b, p, ξ, R)
    return shell_position(shell_face(Lc, n, ξ, k, s), prof[1], prof[4])
end

@inline function TreeAMR.chart_jacobian(b::Ball, ξ, p)
    ξ, R = evalpoint(b, ξ)
    n = b.roots[1]
    Lc = convert(R, b.Lc)
    p == 1 && return cube_jacobian(Lc, n, R)
    k, s, prof = shell_profile(b, p, ξ, R)
    return shell_jacobian(shell_face(Lc, n, ξ, k, s), k, 2Lc / n, prof)
end

@inline function TreeAMR.chart_hessian(b::Ball, ξ, p)
    ξ, R = evalpoint(b, ξ)
    n = b.roots[1]
    Lc = convert(R, b.Lc)
    p == 1 && return cube_hessian(R)
    k, s, prof = shell_profile(b, p, ξ, R)
    return shell_hessian(shell_face(Lc, n, ξ, k, s), k, 2Lc / n, prof)
end

# The cube if `x` is in it; otherwise the shell over the face `x` is
# parallel to, whose tangential coordinates `c = x/|x_k|` gives, and the
# radial one from `|x|`. A point on the cube's face goes to the cube, one
# on a face between two shells to the shell `ball_face`'s tie rule picks,
# and one within a few roundings of the sphere to the sphere.
@inline function TreeAMR.chart_locate(b::SevenPatchBall{T}, y) where {T}
    R = promote_type(T, typeof(y[1]), typeof(y[2]), typeof(y[3]))
    x = ntuple(i -> convert(R, y[i]), Val(3))
    n, m = b.roots
    Lc, R1 = convert(R, b.Lc), convert(R, b.R1)
    incube, ξ, k, s, axk, nc = ball_face(x, Lc, n, b.turnties)
    incube && return ξ, 1
    inside_sphere(x[1]^2 + x[2]^2 + x[3]^2, R1) || return nothing
    ξk = blended_radial(axk, nc, Lc, m, R1, convert(R, b.grading))
    return with_radial(ξ, ξk, k), shell_index(k, s)
end

@inline function TreeAMR.chart_locate(b::ThirteenPatchBall{T}, y) where {T}
    R = promote_type(T, typeof(y[1]), typeof(y[2]), typeof(y[3]))
    x = ntuple(i -> convert(R, y[i]), Val(3))
    n, m, m′ = b.roots
    Lc, Rm, R1 = convert(R, b.Lc), convert(R, b.Rm), convert(R, b.R1)
    incube, ξ, k, s, axk, nc = ball_face(x, Lc, n, b.turnties)
    incube && return ξ, 1
    r2 = x[1]^2 + x[2]^2 + x[3]^2
    if r2 <= Rm^2
        ξk = blended_radial(axk, nc, Lc, m, Rm, zero(R))
        return with_radial(ξ, ξk, k), shell_index(k, s)
    end
    inside_sphere(r2, R1) || return nothing
    β = convert(R, b.growth)
    ξk = iszero(β) ?
        clamp(m′ * ((sqrt(r2) - Rm) / (R1 - Rm)), zero(R), convert(R, m′)) :
        growth_radial(clamp((sqrt(r2) - Rm) / (R1 - Rm), zero(R), one(R)), m′,
                      convert(R, b.knee), β)
    return with_radial(ξ, ξk, k), 6 + shell_index(k, s)
end

# The seven-patch ball's maps kink at every glue, and no coordinate is
# shared.
chart_aligned(::SevenPatchBall, p, q) = ntuple(_ -> p == q, Val(3))

# On the thirteen-patch ball an outer shell's radial coordinate is a
# function of `|x|` alone, the same on all six, and an inner and an outer
# shell over one face share their tangential coordinates, functions of
# `x/|x|` alone.
function chart_aligned(b::ThirteenPatchBall, p, q)
    p == q && return (true, true, true)
    kp, sp, op = ball_shell(b, p)
    kq, sq, oq = ball_shell(b, q)
    op && oq && return ntuple(e -> e == kq, Val(3))
    kp != 0 && (kp, sp) == (kq, sq) && op != oq && return ntuple(e -> e != kq, Val(3))
    return (false, false, false)
end

# The cube's map is affine; the shells' are not.
affine_patch(::Ball, p) = p == 1

function affine_map(b::Ball, p)
    p == 1 || throw(ArgumentError(
        "patch $p of $(layout_name(b)) is a shell, whose map is not affine; only the " *
        "cube, patch 1, has an affine map"))
    return ntuple(_ -> -b.Lc, Val(3)), 2b.Lc / b.roots[1]
end

# On an outer shell over the face `(k, s)`, `x = r(ξ_k) c/|c|`: the
# Jacobian's columns are `r′ c/|c|` along `k` and `r ∂(c/|c|)/∂ξ_j`
# across it, and `|c/|c| ⋅ (∂_a(c/|c|) × ∂_b(c/|c|))| = (2/n)² |c_k|/|c|³`,
# the gnomonic projection's area element, with `|c_k| = 1`. So `√g = r² r′
# ⋅ (2/n)² (1 + c_a² + c_b²)^{-3/2}`, the angular factor the same on every
# outer shell.
factored_volume(b::ThirteenPatchBall, p) = p >= 8 ? radial_dimension(b, p) : 0
angular_class(::ThirteenPatchBall, p) = p >= 8 ? 8 : p

@inline function radial_volume(b::ThirteenPatchBall, ξk, p)
    R = promote_type(typeof(b.Rm), typeof(ξk))
    if iszero(b.growth)
        Rm, R1 = convert(R, b.Rm), convert(R, b.R1)
        m′ = b.roots[3]
        r = Rm + (R1 - Rm) * (ξk / m′)
        return r^2 * ((R1 - Rm) / m′)
    end
    _, _, _, r, r′, _ = outer_profile(b, convert(R, ξk), R)
    return r^2 * r′
end

@inline angular_volume(b::ThirteenPatchBall, ξ⊥, p) = gnomonic_volume(b.roots[1], ξ⊥)

# The gnomonic projection's area element over a face of `n` roots across,
# `(2/n)² (1 + c_a² + c_b²)^{-3/2}`, the angular factor of `√g` on every
# shell whose `x` is the radius times `c/|c|`.
@inline function gnomonic_volume(n, ξ⊥)
    ca = 2 * ξ⊥[1] / n - 1
    cb = 2 * ξ⊥[2] / n - 1
    q = 1 + ca^2 + cb^2
    return (2 / oftype(ca, n))^2 / (q * sqrt(q))
end

# The glue, both directions of every gluing. The cube's face `(k, s)` onto
# the inner face of shell `p` over it: high to low by the identity for
# `s = 1`, low to low by the reversal of `k` for `s = -1`, since the shell's
# `ξ_k` runs outward either way.
function radial_glue!(glue, p, k, s)
    σ = ntuple(e -> e == k ? s * k : e, 3)
    push!(glue, (from=(1, k, shell_side(s)), to=(p, k, 1), map=σ))
    push!(glue, (from=(p, k, 1), to=(1, k, shell_side(s)), map=σ))
    return glue
end

# Inner shell `p`'s outer face onto outer shell `q`'s inner face, high to
# low by the identity.
function layer_glue!(glue, p, q, k)
    push!(glue, (from=(p, k, 2), to=(q, k, 1), map=(1, 2, 3)))
    push!(glue, (from=(q, k, 1), to=(p, k, 2), map=(1, 2, 3)))
    return glue
end

# Shell `(k, s)`'s faces towards the other shells of its layer, whose
# patch numbers are `index(l, t)`, onto each one's face towards `(k, s)`:
# the radial `k` onto the radial `l`, both outward; the normal `l` onto
# the normal `k`, reversed where both faces are high or both low; the third
# axis onto itself.
function quarter_turns!(glue, index, k, s)
    p = index(k, s)
    for (l, t) in SHELLS
        l == k && continue
        σ = ntuple(e -> e == k ? l : e == l ? (s == t ? -k : k) : e, 3)
        push!(glue, (from=(p, l, shell_side(t)), to=(index(l, t), k, shell_side(s)),
                     map=σ))
    end
    return glue
end

function layout_glue(::SevenPatchBall)
    glue = glue_list(Val(3))
    for (k, s) in SHELLS
        radial_glue!(glue, shell_index(k, s), k, s)
        quarter_turns!(glue, shell_index, k, s)
    end
    return glue
end

function layout_glue(::ThirteenPatchBall)
    glue = glue_list(Val(3))
    outer(k, s) = 6 + shell_index(k, s)
    for (k, s) in SHELLS
        radial_glue!(glue, shell_index(k, s), k, s)
        layer_glue!(glue, shell_index(k, s), outer(k, s), k)
        quarter_turns!(glue, shell_index, k, s)
        quarter_turns!(glue, outer, k, s)
    end
    return glue
end
