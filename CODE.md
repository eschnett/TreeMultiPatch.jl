# TreeMultiPatch.jl — Design

**Status.** Version 0.1, registered in General. The four layouts, their forests,
maps and atlases are implemented and tested, on the CPU and on Metal: step
1 of TreeAMR's M20, the six-patch shell (M6), and the thirteen-patch
ball's graded radius (M7). No application uses the package yet
(`PLAN.md`).

**Contents**

- [What this is](#what-this-is)
- [Code structure](#code-structure)
- [Layouts](#layouts)
  - [The forest and its check](#the-forest-and-its-check)
  - [The annulus](#the-annulus)
  - [The balls](#the-balls)
  - [The six-patch shell](#the-six-patch-shell)
  - [Shell orientation](#shell-orientation)
  - [Symmetric balls](#symmetric-balls)
  - [Ties between shells](#ties-between-shells)
- [The maps](#the-maps)
  - [Number types](#number-types)
  - [Past the box](#past-the-box)
  - [The frame and the logical speed](#the-frame-and-the-logical-speed)
- [The atlas](#the-atlas)
  - [The inverse map](#the-inverse-map)
  - [Aligned coordinates](#aligned-coordinates)
- [Patch properties](#patch-properties)
- [Unified states](#unified-states)
- [What stays in the applications](#what-stays-in-the-applications)
- [Departures from TreeWaveOLDG](#departures-from-treewaveoldg)
- [Tests](#tests)
- [Known limitations and open questions](#known-limitations-and-open-questions)

## What this is

TreeAMR builds forests of patches, logical boxes glued at their faces
(its M17), and keeps its coordinates logical. The map of each box to
physical space, its Jacobian, metric and inverse, belong to whoever owns
the patch system. TreeWaveOLDG owned the annulus and the two balls; every
application on them needs the same maps (TreeWave next, then
TreeGeneralizedHarmonic and TreeGRRMHD), so they live here, in a package
with no physics. TreeAMR stays free of the maps' dependencies, and a new
layout costs no TreeAMR release (TreeAMR's `PLAN.md`, M20, "Why a package
and not TreeAMR").

Dependencies: TreeAMR, through its exports and its public `chart_*`
functions only, with `[compat] TreeAMR = "0.4"`, an ordinary range
over the release that moves to KernelAbstractions 0.10, whose CPU backend
compiles a kernel as device code, as a GPU's does; its API is 0.3's, and
0.3.3 is the first with the unified rule's `isunified` and the fix for a
mirror plane at an interpolated glue ([Unified states](#unified-states));
`chart_aligned` (below, under [The
atlas](#the-atlas)) is there since 0.2.12. A need for an internal would
mean the thing belongs in TreeAMR, exported.
MultiFloats and ForwardDiff are weak dependencies, for the extensions
under [Number types](#number-types).

## Code structure

| File | What |
|---|---|
| `src/TreeMultiPatch.jl` | the module, its exports |
| `src/layout.jl` | `PatchLayout`, `chart_aligned`, `layout_forest`, `check_layout`, the glue's point map, the frame from the Jacobian, `logical_speed`, the patch properties' defaults |
| `src/annulus.jl` | `PolarAnnulus` |
| `src/balls.jl` | `SevenPatchBall`, `ThirteenPatchBall`: the cube, the blended and the outer shells, their glue; the shell routines the six-patch shell shares |
| `src/shell.jl` | `SixPatchShell`: six outer shells between two spheres |
| `src/symmetric.jl` | `SymmetricBall`: a ball reduced by mirrors and turns about `z`, its faces, turned glue and folding atlas |
| `ext/TreeMultiPatchMultiFloatsExt.jl` | `sin`, `cos`, `atan`, `expm1` for MultiFloats' numbers |
| `ext/TreeMultiPatchForwardDiffExt.jl` | the same for ForwardDiff's duals over any number |

Rules that span files:

- **A layout is `isbits`** for an `isbits` parameter type, and everything
  evaluated at a point (`chart_*`, `patch_frame`, `logical_speed`, the
  volume factors) runs in a kernel on any backend: no allocation, no
  global read at run time, and every return type concrete. A run-time
  index into a tuple through `Base.setindex`, or a variable captured by a
  closure and reassigned, infers as `Any` and fails on a device; the
  suite checks the inferred types (`device_tests.jl`).
- **The maps hold no closure and no run-time index.** What `chart_map`,
  `chart_jacobian` and `chart_hessian` evaluate is written with
  `Base.Cartesian.@ntuple`, whose counts are literal, and `ifelse`: no
  `ntuple`, no local function, no broadcast, and `pick(ξ, k)` for `ξ[k]`.
  A closure infers and runs, but Julia's inliner leaves a large one as a
  call, and a device compiler keeps the call: the shells' Hessian, written
  with closures, left 12 in TreeGeneralizedHarmonic's right-hand side, whose
  shell point cost 3.48 ns on an H100 against 2.50 ns without them. A
  run-time index makes a device store the tuple to memory to read it. The
  suite checks both on every layout (`device_tests.jl`). The atlas's
  inverse and the frame, which no right-hand side evaluates at every point
  there, still use `ntuple`.
- **Every map promotes.** It evaluates in `promote_type(T, eltype(ξ))`,
  with derived constants (`π/(2n₁)`, `2Lc/n`, `2/n`, the grading's `e^α − 1`)
  formed in that type at the call, not stored rounded to `T`. One value
  is stored: the thirteen-patch ball's knee `ξg`, which a bisection finds
  from `Rg` at construction. It is a parameter of the map, which
  evaluates exactly in every type, and `r(ξg) = Rg` holds to `T`'s
  rounding ([The balls](#the-balls)).
- **Glue in TreeAMR's form**: `(from = (p, d, side), to = (q, d′, side′),
  map = σ)`, `σ` a signed permutation in scatter form, both directions
  listed ("A multi-patch forest" in TreeAMR's `CODE.md`).

## Layouts

`PatchLayout{D,T}` is the supertype. A layout's patches are boxes
`[0, n₁] × … × [0, n_D]` of `n` roots each, the default extents, so a root
is the unit cube in every patch and every patch has the one cell size
TreeAMR requires. Each layout provides `layout_patches`, `layout_glue`,
the four `chart_*` methods, `chart_aligned` and the patch properties. The
layout is TreeAMR's atlas itself: no wrapper, nothing to keep in step.

### The forest and its check

`layout_forest([T,] layout; N, kwargs...)` is `Forest{T}(layout_patches(
layout); N, glue = layout_glue(layout), kwargs...)`: the forest's own
keywords (`N`, `reflecting`, `outflow`, `leaves`, `comm`), not a scheme's
`P` and `E`, so every application builds the same forest. `N` has no
default. The glue is the layout's, so `glue` is refused, and `extents`,
since the maps are written for the default boxes. The face kinds are the
caller's: on the annulus `reflecting = ((false, false), (true, true))`
makes the walls solid, which is what TreeWaveOLDG's `annulus_forest`
passed; a ball's unglued faces are its outer sphere's, and TreeAMR
refuses a reflecting kind there, since its face kinds are per
`(dim, side)` and the cube is glued on every face.

`check_layout(layout, forest)` refuses a forest that is not the layout's,
saying why: the dimension, the number of patches, a patch's root count or
box, or a face glued otherwise. TreeAMR 0.2 does not export `npatches`,
`patch_roots` or `patch_keywords`, so the check reads the forest through
what it does export: `forest.leaves` (documented as the tree), `patch`,
`block_extent` and `neighbor_keys`. For every leaf on a face of its patch
it asks for the neighbor across: none where the layout leaves the face
unglued, and otherwise the leaf at the image, under the layout's glue
(`glue_point`), of this leaf mirrored across the face, in the patch the
glue names. TreeAMR keeps a glued face conforming, so that neighbor is one
leaf of the same size, and its box is compared exactly. This sees which
patch and face lie across and where, at every level; a turn of the axes
within a single root is invisible at the root level, and shows on a
refined forest (a test refines TreeWaveOLDG's inward glue and is refused).
The forest's face kinds are not checked. The check reads only replicated
state, so it gives the same answer on every rank.

### The annulus

`PolarAnnulus(r0, r1, (n₁, n₂))`: four patches, the angle along dimension
1 and the radius along 2,

    θ = (p − 1)π/2 + θ′ξ₁,   θ′ = (π/2)/n₁,   r = r0 + r′ξ₂,   r′ = (r1 − r0)/n₂

and `x = r(cos θ, sin θ)`, so `√g = r θ′ r′`. The quarter turn is exact:
`(cos θ′ξ₁, sin θ′ξ₁)` turned by `p − 1` quarter turns by swapping and
negating, so no multiple of `π` is rounded, and the four patches are
images of one another bit for bit. Each patch's high face along 1 is glued
to the next one's low face by the identity. The patches are left-handed
(`det ∂x/∂ξ = −r θ′ r′`). The ring has no patch corner.

### The balls

`SevenPatchBall(Lc, R1, (n, m); grading = α)`: patch 1 the cube
`[−Lc, Lc]³` of `n³` roots, `x = (2Lc/n)ξ − Lc`; patches 2–7 the shells
over its faces `(k, s)` in the order `(1,−1), (1,1), (2,−1), (2,1), (3,−1),
(3,1)`, of `m` roots along `k` and `n` across. A shell blends the flat
face into the sphere: with `c_k = s`, `c_j = 2ξ_j/n − 1` and `f = Lc c`,

    η = ξ_k/m,   ρ = (e^{αη} − 1)/(e^α − 1) (ρ = η for α = 0),   x = (1 − ρ) f + ρ R1 f/|f|

`ThirteenPatchBall(Lc, Rm, R1, (n, m, m′))`: the seven-patch ball out to
`|x| = Rm`, ungraded (patches 1–7), and six outer shells over the same
faces (8–13), `x = r(ξ_k) c/|c|`, whose `ξ_k` is a function of `|x|`
alone and whose angles of `x/|x|` alone. `R1 > √3 Lc` (`Rm > √3 Lc` and
`R1 > Rm`), so that the maps are one to one. The radius is `r = Rm + (R1
− Rm)ξ_k/m′` without a grading.

**The graded radius** (`grading = (Rg, β)`, M7, TreeGeneralizedHarmonic's
request for its wave zone and far region): uniform out to about `Rg`,
then growing, smoothly,

    r′ ∝ 1 + u,   u = e^{β(ξ_k − ξg)}
    r = Rm + (R1 − Rm) P(ξ_k)/P(m′),   P = ξ_k + (u − e^{−βξg})/β

so that `r(0) = Rm` and `r(m′) = R1` to rounding in every number type. The spacing is
uniform to within `e^{−β(ξg − ξ_k)}` inside the knee `ξg`, twice the
uniform one there, and grows by `e^β` a root beyond. The constructor
finds the knee from `r(ξg) = Rg` by bisection: `r(ξg)`'s fraction of the
way out, `P(ξg)/P(m′)` with the knee at `ξg`, rises from 0 to 1 as `ξg`
goes from 0 to `m′`. It refuses a grading whose growth from `Rg` to
`R1`, `e^{β(m′ − ξg)}`, would overflow `T`.

- **Smooth, not a line joined to an exponential.** A join that matches
  `r′` alone leaves a jump in `r″`, which is a jump in the Hessian. A
  scheme second order in space, TreeGeneralizedHarmonic's, evaluates the
  Hessian at every point, and a jump there is an error at the join's
  points that does not shrink with the spacing. A layer of shells glued
  at `Rg` would put the kink where the interpolated ghosts already
  handle one, at the price of a new layout; the smooth profile keeps the
  thirteen patches.
- **`P` is written `ξ_k − u (e^{−βξ_k} − 1)/β`**, with `expm1_local`
  ([Number types](#number-types)), which neither cancels near `ξ_k = 0`
  nor overflows where `e^{βξ_k}` would: only `u`, the spacing's growth,
  is formed.
- **The inverse** is Newton's iteration ([The inverse
  map](#the-inverse-map)).
- **Ungraded is what it was:** `grading = nothing` stores `β = 0` and
  takes the linear radius's code, bit for bit.

Every shell is `x = (A(ξ_k) + B(ξ_k)/|f|) f`: `A = 1 − ρ`, `B = Rρ` for a
blended shell, `A = 0`, `B = r` for an outer one. That one form gives the
closed-form inverse (`x` is parallel to `f`) and one routine for the
derivatives of every shell: with `G = A + Bq`, `q = 1/|f|`, `∂_j f = a e_j`
across `k` (`a = 2Lc/n`),

    ∂_e x = ∂_e G f + G ∂_e f
    ∂_e∂_b x = ∂_eb G f + ∂_e G ∂_b f + ∂_b G ∂_e f

with `∂_j q = −a f_j q³` and `∂_ij q = a²(3 f_i f_j q⁵ − δ_ij q³)` across
`k` (`shell_jacobian`, `shell_hessian`; `shell_second` is `∂_eb G`, formed
once for each of its six components). The position keeps TreeWaveOLDG's
expression, `A f + (B/|f|) f`.

The grading is `graded(η, α) -> (ρ, ρ′, ρ″)` and its inverse `ungraded`,
shared with the six-patch shell, and an outer shell's profile is
`radius_profile`, `B = R0 + (R1 − R0)ρ`, the thirteen-patch ball's with
`α = 0`, bit for bit what it was before the grading was added to it.

The glue (`layout_glue`): the cube's face `(k, s)` to the shell's inner
face, high to low by the identity for `s = 1` and low to low by the
reversal `σ[k] = −k` for `s = −1`; each inner shell's outer face to the
outer shell's inner face over the same cube face, high to low by the
identity; and within each layer the quarter turns, shell `(k, s)`'s face
`(l, side(t))` to shell `(l, t)`'s face `(k, side(s))` with `σ[k] = +l`
(radial onto radial, both outward), `σ[l] = −k` where both faces are on
the same side and `+k` otherwise, and the third axis onto itself. The
balls have patch corners at the cube's edges and corners, and the
thirteen-patch ball patch edges along the middle sphere.

### The six-patch shell

`SixPatchShell(R0, R1, (n, m); grading = α)`: the shell `R0 ≤ |x| ≤ R1`,
a ball with a ball excised, as the thirteen-patch ball's outer layer
standing alone. Patches 1–6 are the shells over the faces `(k, s)` in the
balls' order, `m` roots along `k`, `n` across, with `c` as on the balls
and `η`, `ρ` as on the seven-patch ball,

    x = (R0 + (R1 − R0) ρ) c/|c|

the form `x = (A + B/|f|) f` with `A = 0` and `f = c`, the face of the
unit cube, so the balls' `shell_jacobian` and `shell_hessian` serve it with
`a = 2/n`. `ξ_k` is a function of `|x|` alone and the angles of `x/|x|`
alone, as on the thirteen-patch ball's outer shells; the grading widens
the radial elements outward by one ratio, `e^α` from the innermost to the
outermost, for an excision whose resolution falls off with the radius.
`0 < R0 < R1`. The glue is the balls' quarter turns within a layer and
nothing else; the inner sphere is every patch's low face along `k`, the
outer sphere its high face, both unglued and both the boundary hook's.
TreeAMR's face kinds are per `(dim, side)`, and every such face is glued
on four of the six shells, so neither sphere can be given a reflecting
kind; the hook tells them apart by `inner_radius`. Its patch edges are
where two shells meet over the cube's edges, three over its corners,
from sphere to sphere.

The shell reduces by the balls' symmetries (`symmetry`, [Symmetric
balls](#symmetric-balls)), with `n` even, and its `ties` are the balls'
([Ties between shells](#ties-between-shells)): `chart_locate` chooses the
face by the same rule (`largest_dimension`), so the thirteen-patch ball's
outer layer and the shell break a tie alike. Without the cube, the turn's
axis lies on the `z` shells alone, which a quarter turn seams to
themselves.

### Symmetric balls

`SevenPatchBall(…; symmetry)`, `ThirteenPatchBall(…; symmetry)` and
`SixPatchShell(…; symmetry)` give the ball, or the shell, reduced by a
symmetry (TreeAMR's M21, "Symmetries on patches"
in its `CODE.md`): `:bitant`, `:quadrant` and `:octant`, the mirror
planes `z = 0`, `x = y = 0` and all three; `:quarter` and `:half`, the
turns about `z` by 90° and 180°; `:quarter_bitant` and `:half_bitant`,
the turns with the mirror `z = 0`. The layout declares the symmetry and
the forest records what it means, the decision TreeAMR's design took.

A `SymmetricBall` keeps the part of the ball on the positive side of
each mirror plane and of each turn's cut (`x, y ≥ 0` for the quarter
turn, `x ≥ 0` for the half turn): every patch but the shells over a
cut-away face, each cut at the mid-planes of its tangential axes (or the
cube's) that a cut crosses. A reduced patch names its patch of the full
ball and the offset of its box there, so its own box starts at 0 and its
maps are the full ball's at the offset; since every shell's tangential
axes run along `+x_j`, keeping the positive side makes every cut a **low**
face, as TreeAMR's design asks. The roots `n` across the cube and the
shells must be even.

- A mirror cut is a patch's own mirror face, labelled by the axis its
  plane is normal to — a shell's tangential axis `j` is `x_j`, so the
  label is the axis.
- A turn's cut is a seam, glued by a turned entry. Its partner, axis map
  and turn are derived from the maps (`turned_entry`): a point just past
  the cut is folded into the reduced ball, which names the face across
  and the turn, and steps along each axis name the axes across; the
  forest test holds every glued face as the turn's image of the face
  across. The cube's and the `z` shells' seams join a patch to itself;
  the quarter turn joins the `+x` and `+y` shells, the half turn the
  `±y` shells. `layout_forest` declares the turn's plane `(1, 2)`
  (`forest_keywords`).
- The other faces keep the full ball's glue.

`chart_locate` folds any point of the full ball: it mirrors the
negative coordinates of the mirrored axes and turns the point into the
turn's cut (`fold_physical`), locates the image in the full ball, and
returns its position in the reduced patch with the symmetry that
carries it back, `(mirrors, turn)` — the form of TreeAMR's contract
that Erik widened, since a point in a removed shell's wedge lies past
no kept patch's cut within its map's reach. Everything else at a point
delegates to the full ball at the offset; `chart_aligned` is the full
ball's between the full patches. `full` is the ball a run of the reduced
one is the restriction of, so its rule for ties between shells is one
the symmetry keeps (next section).

### Ties between shells

A point on the plane `|x| = |y|` outside the cube lies on the face
between the `x` and the `y` shell, and `chart_locate` must name one.
TreeAMR interpolates a ghost there from the shell named, and the two
shells' interpolants differ by the truncation error: their copies of the
common face are one number, stage A's mean, in the working array and in
every stored state ([Unified states](#unified-states)), but the points
each interpolates from are its own. The shells' diagonal corner ghosts
lie exactly on such ties. So the
discretization has exactly the symmetries of the tie rule, and no rule
keeps all of the ball's: the mirror `x ↔ y` fixes the plane and swaps
the two shells. The balls take `ties`:

- `:mirror`, the default: the `x` shell. It commutes with the mirrors of
  `x`, `y` and `z` and so with the point inversion, but not with the
  quarter turn about `z`, which takes the `x` shell's ties onto the `y`
  shell's. Measured on the seven-patch ball `(2, 1)` at `N = 8` (TreeWave's
  M21 runs): random data and its quarter-turned image evolved apart by
  3e-2 of 1.1 over `t = 2`; a plane wave summed over the turns, which
  has the symmetry, lost it by 6e-4 by `t = 0.25`; and the quarter-turned
  reduced ball differed from the full one by 2e-8 at `t = 0.5`, from
  roundoff, seeming to grow as `e^{25t}` while the asymmetry crossed from
  the shells' edges to the seam.
- `:turn`: the `x` shell where `x` and `y` have the same sign, the `y`
  shell where they do not. It commutes with the quarter turn, and so with
  the half turn and the mirror of `z`, but not with the mirrors of `x` and
  `y`. With it the same runs agree to roundoff.

A tie between `z` and `x` or `y` goes to `x` or `y` under both rules,
which every symmetry the balls reduce by keeps. `SevenPatchBall(…;
symmetry)` gives its `full` the rule the symmetry keeps, `:turn` under
`:quarter` and `:quarter_bitant`, `:mirror` otherwise (both serve the
half turn and the bitant), and refuses one given that does not. A
reduced ball's own run does not depend on the rule, since its atlas
folds every point into the reduced ball first, where the only ties left,
`x = y > 0`, go to the `x` shell under both; it is the full ball, the
reduced one's oracle, that needs the right one. **(open)** A rule-free
alternative would interpolate a tie from both shells and average, which
keeps every symmetry but needs TreeAMR to take two sources per ghost.

### Shell orientation

Every shell's radial coordinate increases outward, including the three
over the cube's low faces, which in TreeWaveOLDG ran inward. So the outer
sphere is the high face along `k` of every outermost shell, and every
inner–outer glue is high to low; a boundary hook or an appendix of closed
ownership (TreeAMR's M20) treats all six shells alike. Within a shell the
tangential axes still run along `x_j` as the cube's do, so only `ξ_k`
flipped on those three shells: their frames are left-handed, which `√g =
|det J|` and the signed cofactors absorb ([The
frame](#the-frame-and-the-logical-speed)). The price is the cube–shell
glue on the low faces, now low to low with `k` reversed, a form TreeAMR's
glue table takes; keeping the frames right-handed instead would have
reversed a tangential axis on those shells and in their glue to the cube.

## The maps

`TreeAMR.chart_map(layout, ξ, p) -> x`, `TreeAMR.chart_jacobian -> J`,
`J[i][a] = ∂xⁱ/∂ξᵃ`, and `TreeAMR.chart_hessian -> H`, `H[i][a][b] =
∂²xⁱ/∂ξᵃ∂ξᵇ`, all as tuples. Both derivatives are written out by hand,
not taken by ForwardDiff inside the package: a device kernel then runs
plain arithmetic, the Hessian is exactly symmetric, and ForwardDiff is
what the tests check them against.

### Number types

A map evaluates in the promotion of the layout's `T` and `ξ`'s type, so
a `Float64` layout whose parameters are exactly representable (`Lc = 1`,
`R1 = 3`, …) gives the same map in `Float64x2` or `BigFloat` to that
type's accuracy, which is what extended-precision tables need; a layout
whose parameters are not exact in `T` is still one map, the one of its
rounded parameters. `PolarAnnulus{U}(annulus)` and its kind give the same
layout in `U`, `Float32` for a device. ForwardDiff differentiates every
map, at any of these types.

MultiFloats defines no `sin`, `cos` or `atan`, which the annulus needs,
and no `expm1`, which the graded radius needs. The package calls its own
`sincos_local`, `atan_local` and `expm1_local`, which are Base's by
default, and the MultiFloats extension gives MultiFloats' numbers a
Taylor series after reduction to the nearest multiple of `π/2`, Newton's
iteration from `Float64`'s angle, and `expm1`'s Taylor series below
`|x| = 1/2` and `exp(x) − 1` above; the ForwardDiff extension applies the
chain rule through `sincos_local` and `expm1_local` of the dual's value,
since ForwardDiff's own rules would call the functions MultiFloats
lacks. Nothing of
Base is extended for a type this package does not own. `sin` and `cos`
are called apart rather than as `sincos`, whose `Float32` method reduces
its argument in `Float64`, which Metal does not have.

### Past the box

TreeAMR's interpolated ghosts sit at the point the target patch's map
names past its box ("Finite differences across a glue" in TreeAMR's
`CODE.md`), so every map continues past it: the annulus's `θ` and `r`
are the same lines continued, the shells' `c_j` past `±1` continue the
face's plane, `η < 0` reaches into the cube and `η > 1` past the sphere,
and the cube is affine; the six-patch shell's radius continues along its
graded line below `R0` and past `R1`, and the thirteen-patch ball's
graded radius along its curve past `Rm` and `R1`. The tests take the derivatives, the
frame and the Piola identity half a root past every box. Three limits:
the annulus's continuation below its inner wall and the six-patch
shell's below its inner sphere hold while `r > 0`, and a blended shell's
into the cube while `G > 0`; all are far beyond
any ghost region at the sizes applications run (the alignment test runs
three spacings past at 6 and 8 points per root).

### The frame and the logical speed

`patch_frame(layout, ξ, p) -> (√g, S)`, with `√g = |det J|` and the area
vectors `S[d] = √g ∇ξ^d`, `S[d][i] = √g ∂ξ^d/∂xⁱ`: the rows of
`sign(det J) · adj J`, in 3D `±(∂_e x × ∂_f x)` for `(d, e, f)` cyclic.
No division, so `Σ_d ∂_d S[d] = 0`, the Piola identity a flux-form scheme
relies on to keep a constant constant, holds to the rounding of the
products (measured below 1e-14 relative). The sign makes `S[d] ⋅ ∂_d x =
√g > 0` on the left-handed patches too. `volume_element` and
`area_vectors` are its two halves.

`logical_speed(layout, ξ, p)` is `√λ_max(g^{ab})`, `g^{ab} = S[a] ⋅ S[b]/g`,
the largest speed of light in logical coordinates; a scheme's step is
its logical one over the largest of these at its points, which is
TreeWaveOLDG's `oldg_timestep` rule. The eigenvalue is closed-form: in 2D
directly, in 3D by Smith's trigonometric formula, the diagonal case (the
cube) exactly. It needs `acos` and `cos`, so not MultiFloats, which a
time step does not need.

## The atlas

### The inverse map

`TreeAMR.chart_locate(layout, x) -> (ξ, p)` or `nothing`, in closed
form but for the graded radius, with `ξ` clamped into `p`'s closed box as
TreeAMR's contract asks:

- **The annulus.** The quadrant from the signs of `x` alone, `x` turned
  back by whole quarter turns, then `ξ₁ = atan(y′, x′)/θ′` and
  `ξ₂ = (r − r0)/r′`. A point on a glue goes to the patch whose low face it
  is.
- **The balls.** The cube if `max|x_k| ≤ Lc`. Otherwise `k` is the
  dimension of largest `|x_k|`, a tie broken by `ties`, and `s` its sign, and since a shell's `x`
  is parallel to its `f`, `c = x/|x_k|` gives the tangential coordinates.
  A blended shell then has `|x_k| = G Lc`, so
  `ρ = (|x_k|/Lc − 1)/(R/(Lc|c|) − 1)` and `η` inverts the grading; an
  outer shell has `ρ = (|x| − Rm)/(R1 − Rm)`, and `ξ_k = m′ρ` without a
  grading. On the thirteen-patch ball `|x| ≤ Rm` chooses the inner layer.
- **The graded radius.** `ξ_k` is the root of `P(ξ_k) = ρ P(m′)`. `P` is
  increasing and convex, and `P ≥ ξ_k` and `P ≥ (u − e^{−βξg})/β` for
  `ξ_k ≥ 0`, so the smaller of those two bounds' roots lies above `P`'s,
  and Newton's iteration from it falls monotonically onto the root. It
  stops where rounding stops the fall, at most 64 steps, isbits and
  without allocation; across the radii of TreeGeneralizedHarmonic's ball
  (`Rm = 40`, `Rg = 560`, `R1 = 1060`, `m′ = 160`, `β = 1/2`) it takes at
  most 8 and returns `ξ_k` to `10⁻¹⁵`.
- **The six-patch shell.** `nothing` unless `R0 ≤ |x| ≤ R1` (the origin
  among them, before `x/|x_k|` is formed); then the shell by the balls'
  rule, its tangential coordinates from `c = x/|x_k|`, and
  `ξ_k = m · ungraded((|x| − R0)/(R1 − R0), α)`.

A point within eight roundings of a boundary (the annulus's walls, the
spheres) is on it; anything farther out is `nothing`, which TreeAMR
reads as beyond an outer face, the boundary hook's. A ghost across an
outer face lies a spacing or more out, far beyond that tolerance. On a face
between the cube and a shell the cube is returned, between two shells the
one [Ties between shells](#ties-between-shells) names; the tests check that
the patch returned holds the `ξ` in its closed box and maps it back to `x`.

### Aligned coordinates

`chart_aligned(layout, p, q) -> NTuple{D,Bool}`: along which dimensions of
`q` a point at a node of `p`'s grid lands on a node of `q`'s grid at the
same level, so that TreeAMR's interpolation there has width one. The
contract is TreeAMR's (its `src/glue.jl` on the M20 branch). Declared:

- **Thirteen-patch ball**: between two outer shells, the radius of `q`,
  since `ξ_k` is the one function of `|x|` on all six, graded or not; between an inner and an
  outer shell over the same face, both angles of `q`, since both layers'
  tangential coordinates are `n(c_j + 1)/2` of `x/|x|`.
- **Six-patch shell**: the radius of `q` between any two shells, since
  `ξ_k` is the one function of `|x|` on all six, graded or not.
- **Annulus**: both dimensions for every pair, since `θ` is linear
  through every glue and `r` the same function of `ξ₂` on every patch.
- **Seven-patch ball**: nothing between different patches; its maps kink
  at every glue.
- `p == q` is aligned along every dimension.

`chart_aligned` here *is* `TreeAMR.chart_aligned`, imported, and these
are its methods, which TreeAMR's glue schedule finds with `hasmethod`. A
function of this package's own with the same contract would compile and
pass its own tests, and the schedule would never see it; a test checks
that the two are one.

## Patch properties

- `affine_patch(layout, p)`: the cube on the balls; no patch of the
  annulus or the six-patch shell. `affine_map(layout, p) -> (origin, scale)` for it, `x = origin
  + scale ⋅ ξ`, the same expression as `chart_map`, bit for bit.
- `factored_volume(layout, p) -> k`, with `radial_volume(layout, ξ_k, p)`,
  `angular_volume(layout, ξ_⊥, p)` and `angular_class(layout, p)`: the
  thirteen-patch ball's outer shells and the six-patch shell's, `√g = r²
  r′ ⋅ (2/n)²(1 + c_a² + c_b²)^{−3/2}` (`gnomonic_volume`), one angular
  class, `r′ = dr/dξ_k` graded on the shell and on a graded thirteen-patch
  ball; the annulus, `√g = (r r′) ⋅ θ′`, one
  class. `0` on the cube, whose `√g` is constant, and on the blended
  shells, whose `√g` does not factorize.
- `radial_dimension(layout, p)`: the shell's `k`, `0` for the cube, `2`
  on the annulus. With every radial coordinate outward, the outer
  boundary is the high face along it of every outermost shell, and an
  inner boundary, the shell's sphere or the annulus's wall, the low face.
- `inner_radius(layout)` and `outer_radius(layout)`: `R0` and `R1` of the
  shell, `0` and `R1` of a ball, the annulus's `r0` and `r1`.

## Unified states

Every state an application stores is unified at all times: every copy of
a shared point holds the value the fill would give it (TreeAMR's rule,
Erik's decision of 2026-12-01, in TreeAMR's `docs/src/unified.md`). The
calls are TreeAMR's and the applications': every right-hand side ends
with `unify!(du, fs, schedule)`, every other writer of a state unifies
after it writes, and `isunified` checks with zero tolerance. Nothing in
this package writes a state.

The shared points are the layouts', though: the glues a set is
interpolated at (`glue = :interpolate`), where every patch holding a
point keeps a primary of its own and stage A averages them; the reduced
balls' turned seams; and their mirror planes, where an odd variable is
zero at every copy, also where the plane meets a glue. That last holds
from TreeAMR 0.3.3, this package's floor: before it, stage P zeroed only the
lowest patch's copy there and stage A averaged the zero with the others,
so every fill halved an odd variable on the plane instead of zeroing it,
and `unify!` was not idempotent. Under TreeAMR 0.3.1 random data on the
seven-patch ball `(2, 1)` reduced by the bitant kept 0.44 on `z = 0`
after a fill at `N = 4`, and 0.47 on the thirteen-patch ball `(2, 1, 1)`;
both are zero now. `unified_tests.jl` holds the rule on every layout
([Tests](#tests)).

## What stays in the applications

The scheme: TreeWaveOLDG's flux coefficients `A_d = S[d] ⋅ S[d]/√g` and
its per-dimension `jacobian_factor` (the annulus's are its
`angular_volume` and `radial_volume`), its truncation tables, its
Cartesian gradient set, its rule that only affine patches refine and the
refined-cube builder that follows from it; every application's exact
solutions, boundary hooks and time-step driver; and keeping its states
unified ([Unified states](#unified-states)).

## Departures from TreeWaveOLDG

TreeWaveOLDG's `src/geometry.jl` is the origin. What changed:

- **The shells over the cube's low faces run outward**, `η = ξ_k/m` on
  every shell where those had `1 − ξ_k/m` ([Shell
  orientation](#shell-orientation)). Their glue changes with it: the
  cube–shell glue on the low faces is low to low with `σ[k] = −k`, where
  it was low to high by the identity, and in the quarter turns
  `σ[k] = +l` always, where it was `±l` by `s == t`. The physical points
  are the same; on those three shells `ξ_k` is now `m − ξ_k`.
- **The builders take the forest's keywords and return the forest**:
  `layout_forest(layout; N, …)` in place of `annulus_forest(T, P, E; …)
  -> (forest, geometry)` and its kind; the layout is built first and
  passed. No `refined` keyword: refining the cube is TreeWaveOLDG's rule,
  and `leaves` passes through. The annulus's walls are not made
  reflecting by default.
- **The annulus's quarter turns are exact**, rotations of `(cos θ′ξ₁, sin
  θ′ξ₁)`, where TreeWaveOLDG took `cos((p − 1)π/2 + θ′ξ₁)` with `π/2`
  rounded; positions differ by rounding, the four patches are now
  bitwise images of one another. `θ′` is `T(π)/(2n₁)` formed at the call,
  equal to TreeWaveOLDG's rounded `BigFloat` value for `n₁` a power of two
  and within an ulp otherwise.
- **The frame is analytic**: the Jacobian written out and the area
  vectors its cofactors, where TreeWaveOLDG took ForwardDiff's Jacobian
  and `inv`. They agree to rounding; the Piola identity now holds to the
  rounding of the products.
- **One supertype**, `PatchLayout`, for TreeWaveOLDG's `Geometry` and
  `FullGeometry`, which are its scheme's distinction (a diagonal metric
  or not). `geometry_frame` is `patch_frame`, `physical_coordinates` is
  `TreeAMR.chart_map`, `check_geometry(geo, forest)` is
  `check_layout(layout, forest)`. `geometry_terms` and `jacobian_factor`
  are the scheme's and stay there.
- **The annulus declares its factorization** (`factored_volume = 2`),
  which TreeWaveOLDG's default left at 0; its diagonal path never read
  it.
- **Parameters are stored as given**, and constants derived from them
  formed at the call in the evaluation type ([Number
  types](#number-types)); TreeWaveOLDG's annulus stored `θ′` and `r′`
  rounded to `T`.

## Tests

The suite follows TreeAMR's `TESTING.md`: tiers, a core budget, the
machine-wide lock, and the layout over processes, all from TreeAMR's
shared test code (`test/shared/TreeTests.jl`), which `test/runtests.jl`
includes from the TreeAMR it tests against; `test/test_groups.jl` lists
every test file with its weight and tier. Every file is in the quick
tier: the local run took 85 s on the laptop on 2026-12-13, in one
process, since a suite of a minute or so is not worth a second one,
against a budget of five minutes. The gate tier adds the gate's runs:
`jobs/gate.toml`, bounds-checked at one thread and on four threads, and
`jobs/gate-gpu.toml`, the kernel test on CUDA. No file starts
subprocesses, so there is no MPI or thread-independence run.

Each file runs on its own after `test/helpers/layouts.jl`, which holds the layouts under
test (each at its default shape and at one whose roots differ along every
dimension, a graded seven-patch ball, a graded thirteen-patch ball and a
graded shell among them),
random points in and half a root past a box, and Gauss–Legendre
quadrature.

| File | What it asserts |
|---|---|
| `map_tests.jl` | `isbits`; the Jacobian to 1e-14 and the Hessian to 1e-13 against ForwardDiff, half a root past every box; the frame against `|det J| J⁻¹`; `Σ_d ∂_d S[d] = 0` to 1e-14 of `∂S`; `Float64x2` against `BigFloat` to 1e-29, with ForwardDiff over `Float64x2`; the volume factors; `logical_speed` against `eigvals`; `affine_map`; outward radial axes; `inner_radius` and `outer_radius`; the graded radius at `Rm`, `Rg` and `R1`, uniform inside the knee to within `e^{−β(ξg − ξ_k)}`, twice it at the knee, growing by `e^β` a root beyond, its knee in `Float32`, and inverted; the constructors' refusals |
| `atlas_tests.jl` | `chart_locate` inverts `chart_map` inside, on faces, edges and corners, and past the boxes; a point just past a glued face is in the patch the glue names; points outside the domain, inside the shell's inner sphere and the shell's origin are `nothing`; every declared alignment to 1e-12 of a spacing at the ghosts three spacings past each box, at 6 and 8 points per root, vertex- and cell-centered, every declared pair reached; an undeclared coordinate off the nodes somewhere; the declarations named in TreeAMR's plan; `chart_aligned` is TreeAMR's |
| `forest_tests.jl` | each forest builds, uniform and refined, and passes its check; keywords pass through, `glue` and `extents` refused; the check refuses other layouts, roots, a cut ring and TreeWaveOLDG's inward glue, at the root level and refined; a glued face is one surface under both maps; the outer boundary is the outermost shells' high faces, the shell's inner sphere every patch's low face; a reflecting kind refused on the balls and the shell |
| `volume_tests.jl` | `√g` integrates to `π(r1² − r0²)`, `4πR³/3` and `4π(R1³ − R0³)/3` to 1e-13, 1e-12 and 1e-12, the cube to `(2Lc)³`, each layer's shells alike |
| `symmetric_tests.jl` | every symmetry of the graded seven-patch ball, the graded thirteen-patch ball and the graded six-patch shell: the forest builds and passes its check, with its patches, mirror labels and turn; every glued face one surface, or a turned one the turn's image of the face across, to 1e-12; every point of the full ball, the removed shells' wedges included, folded into a kept box and carried back by the reported symmetry, to 1e-12; `√g` integrating to the kept share of the volume; plain bits and concrete types; the tie rule on all three; and TreeAMR's interpolated ghosts on the reduced seven-patch ball and shell equal to the full ones' to 1e-12 |
| `unified_tests.jl` | on the annulus, both balls, a graded thirteen-patch ball, the shell, the seven-patch ball under every symmetry, the thirteen-patch ball under the bitant and the shell under the octant and the quarter turn, a vertex set interpolated across the glues at `N = 4`: `unify!` idempotent, on random data that is not unified; an odd variable exactly zero at every copy on every mirror plane after `unify!` and after a fill; a state unified bit for bit through three RK4 steps whose right-hand side, an index-space Laplacian, ends with `unify!(du)`, and not without it, except on the annulus, whose aligned glue gives a point's copies one stencil |
| `device_tests.jl` | every map, `chart_locate` included, in a KernelAbstractions kernel against the host; every map infers a concrete type in `Float32`; the position, the Jacobian and the Hessian of every layout, and of the balls and the shell under the half bitant, leave no call to this package's functions or `ntuple` and no run-time tuple index in Julia's optimized code |

The kernel test runs on the CPU backend in the suite, in `Float64` to
1e-12 of the host's values: from TreeAMR 0.4 (KernelAbstractions 0.10)
the CPU backend is PoCL, which compiles the kernel as device code with
its own math library, so the CPU is held to a device's bound rather than
to the host's own rounding. On a device it runs from an environment that
has the device package, since the test environment does not (a scratch
environment that develops this checkout and adds the device package and
the test dependencies; stacking the global environment onto `test` mixes
KernelAbstractions versions): on Metal in `Float32`, to 1e-4 of the
`Float64` values, and on CUDA, the gate's device half, in `Float32` to
the same bound and in `Float64` to 1e-12, since a device's `sin`, `sqrt`
and `exp` round differently from the host's and the Hessian compounds
them:

```bash
TREEMULTIPATCH_TEST_BACKEND=metal julia --project=<env> test/runtests.jl device_tests
```

It passed on 2026-12-13 with Metal 1.11.1, all nine layouts, the graded
thirteen-patch ball's Newton inverse among them.

## Known limitations and open questions

- **The check cannot see a turn within a single root** at the root
  level, since it reads the glue through neighbors; TreeAMR exporting
  `patch_keywords` (with `npatches`, `patch_roots`, `patch_extents`)
  would let it compare the glue tables directly. **(open)**
- **`logical_speed` needs `acos`**, so it does not run in MultiFloats.
- **No equiangular shells**, and no grading on the thirteen-patch ball's
  inner shells, as in TreeWaveOLDG. Its outer shells' radius is linear or
  the smooth uniform-then-growing one; the six-patch shell's radius takes
  the seven-patch ball's exponential grading, which grows from its inner
  sphere on.
- **The graded radius has one growth rate.** A second, steeper one beyond
  TreeGeneralizedHarmonic's `r_res` would save little: at 5 % a cell the
  spacing covers the far region in tens of planes. **(open, if a
  measurement asks for it)**
- **No per-patch face kinds** in TreeAMR: with the outer sphere now
  every outermost shell's high face, the unglued faces of a ball are all
  `(p, k, 2)`, but the cube is glued on all six faces, so a per
  `(dim, side)` kind still cannot reach them; nor the six-patch shell's
  spheres, `(p, k, 1)` and `(p, k, 2)`, since every `(dim, side)` is glued
  on four of its shells.
