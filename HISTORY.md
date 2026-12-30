# TreeMultiPatch.jl — History

**Contents**

- [Origin](#origin)
- [Layouts](#layouts)
- [The maps](#the-maps)
- [The atlas](#the-atlas)
- [Tests](#tests)
- [Milestones](#milestones)
  - [M1 — The layouts, their maps and atlases](#m1--the-layouts-their-maps-and-atlases)
  - [M21 — Symmetric balls (TreeAMR's M21 step 5)](#m21--symmetric-balls-treeamrs-m21-step-5)
  - [M5 — Unified states](#m5--unified-states)
  - [M6 — The six-patch shell](#m6--the-six-patch-shell)
  - [M7 — A graded radius on the thirteen-patch ball](#m7--a-graded-radius-on-the-thirteen-patch-ball)
  - [TreeAMR 0.4](#treeamr-04)
  - [Maps without closures](#maps-without-closures)

## Origin

Planned in TreeAMR's M20 (proposed 2026-11-22, its decisions taken
2026-11-23 by Erik): the patch systems move out of TreeWaveOLDG's
`src/geometry.jl` into a package of their own, so that every application
on them shares one copy, TreeAMR keeps logical coordinates only, and the
maps' dependencies stay out of TreeAMR. Created 2026-11-23 as M20's
step 1.

## Layouts

**Shell orientation** (Erik, M20's plan). TreeWaveOLDG's shells over the
cube's low faces ran inward, which made every cube–shell glue the
identity. M20 wanted the outer sphere to be every shell's high face, for
the boundary hook and for the appendix of closed ownership, so all six
shells now run outward. Of the two ways to do it, flipping `ξ_k` alone
(left-handed frames on three shells, the cube–shell glue on the low faces
low to low with `k` reversed) and flipping a tangential axis too (all
frames right-handed, a tangential reversal in the glue to the cube), the
first was taken: the tangential coordinates stay those of the cube's
face on all six shells, so the thirteen-patch ball's inner and outer
layers share them with no reversal, and `√g = |det J|` absorbs the sign.

**The forest check through exports only.** TreeWaveOLDG compared
`TreeAMR.patch_keywords(forest).glue` with its own glue list; that and
`npatches`, `patch_roots`, `patch_extents` are TreeAMR internals in 0.2,
and the package takes TreeAMR's exports only. The check walks the leaves
and their neighbors across each patch face instead. What that cannot see
is recorded under "Known limitations" in `CODE.md`.

**The builders.** TreeWaveOLDG's `annulus_forest(T, P, E; …)` built
`N = E(P + 1)` and returned the forest with its geometry, and refined the
balls' cubes under its affine-only rule. Here the layout is built first,
and `layout_forest` takes the forest's keywords, since `P` and `E` are
the scheme's and so is the refinement rule.

## The maps

**Analytic derivatives.** TreeWaveOLDG formed the balls' frame from
ForwardDiff's Jacobian and `inv`. The derivatives here are written out,
for both shell kinds at once through `x = (A + B/|f|) f`: no dual numbers
in a device kernel, an exactly symmetric Hessian (one rounding in
`3 f_e f_b` was found by the test and ordered away), and area vectors as
cofactors, with no division, so that the Piola identity holds to the
products' rounding.

**Trigonometry for MultiFloats.** The annulus's map needs `sin` and
`cos`, which MultiFloats 3.3 does not define (`sin`, `cos`, `atan`,
`expm1`, `log1p` are missing; `sqrt`, `exp`, `log` are there). Extending
Base for MultiFloats' type would be piracy, so the package calls its own
`sincos_local`, which the extensions specialize. The graded shells keep
TreeWaveOLDG's `exp(αη) − 1` rather than `expm1` for the same reason.

**A device kernel's types.** The first Metal run compiled the annulus and
refused both balls with "unsupported dynamic function invocation": the
balls' `chart_locate` rebound `x` inside a closure that read it, which
boxes it, and set the radial coordinate with `Base.setindex` at a
run-time index, which infers a tuple of `Any`. Both run on the CPU. The
suite now asserts concrete inferred types for every map.

## The atlas

**`chart_aligned` before TreeAMR has it.** TreeAMR's `chart_aligned` is
on its M20 branch, not in 0.2.10. The package defines its own function of
that contract, and imports TreeAMR's instead when `isdefined(TreeAMR,
:chart_aligned)` at compile time, so that against the branch, and
against the release that has it, the methods are TreeAMR's with no
change here.

**The floor raised to 0.2.12** (2026-11-25, Erik's decision, before
registration). `[compat] TreeAMR = "0.2"` admitted 0.2.0 to 0.2.8, which
do not have the public `chart_*` functions (0.2.9 made them public), and
0.2.9 to 0.2.11, whose lack of `chart_aligned` left the methods on a
function of this package that no glue schedule calls. TreeAMR 0.2.12,
registered that day, declares it; the floor is now 0.2.12, and the
conditional import and the test's branch for a TreeAMR without it are
gone.

## Tests

On 2026-12-04, at Erik's request, the suite moved to the tiers and runs
of TreeAMR's `TESTING.md`, taking its layout, tiers and lock from
TreeAMR's shared test code (in TreeAMR from 0.3.4, the bound
`test/Project.toml` now sets; the package itself still accepts 0.3.3).
Before, `runtests.jl` included every file in one process, about 35 s,
and CI ran it in every cell: a pull request in two Linux cells, at one
thread and at four (1–3 min a job on GitHub). Now:

- **Every file is in the quick tier**, and the suite runs in one process,
  55 s on the laptop: under a minute is not worth a second process,
  which would compile the layouts again.
- **CI** runs the quick tier on a pull request and on `main` in one job,
  and the gate tier on a daily schedule (when `main` changed, and every
  Monday) on Linux at one and four threads, macOS and a coverage cell on
  Linux without forced bounds checks. The four-thread cell moved from
  the pull request to the schedule and the gate.
- **The gate**, `jobs/gate.toml` (bounds-checked, and on four threads)
  and `jobs/gate-gpu.toml`, submitted and collected by `ci/gate.sh`,
  which runs TreeAMR's script on this repository.
- **The kernel test learned CUDA**, in `Float64` and `Float32`, for the
  gate's device half: before, it knew the CPU and Metal, and no device
  ran it in `Float64`. On a device, `Float64` is compared with the host's
  `Float64` values to 1e-12, not to 4 ulps of the host's run, which only
  the CPU backend, running the host's own libm, can promise.

## Milestones

### M1 — The layouts, their maps and atlases

2026-11-23. `PolarAnnulus`, `SevenPatchBall` and `ThirteenPatchBall` with
their glue, `layout_forest`, `check_layout`, the four `chart_*` methods,
`chart_aligned`, the frame, `logical_speed` and the patch properties; the
shells reoriented outward. Every item of M20 step 1's *Done when* holds:
the derivatives agree with ForwardDiff's half a root past every box (the
Jacobian to 1e-14, the Hessian to 1e-13, relative); `Σ_d ∂_d S[d]` is
below 1e-14 of `∂S`; `chart_locate` inverts `chart_map` inside, on faces,
edges and corners, and past the boxes; every declared alignment holds to
1e-12 of a spacing at the ghosts three spacings past each box; `√g`
integrates to each volume to 1e-12; each forest builds, uniform and
refined, and passes its check; the maps run in a kernel on the CPU and,
in `Float32`, on Metal (Metal 1.12.1). The suite takes about 35 s.

### M21 — Symmetric balls (TreeAMR's M21 step 5)

2026-11-25. `SymmetricBall`, built by the balls' `symmetry` keyword:
seven reductions of both balls, as sub-boxes of the full ball's patches
with the full maps, mirror faces at the mirror cuts and turned glue at
the turns' seams, derived from the maps. Starting it showed that a point
in a removed shell's wedge lies past no kept patch's cut within reach of
its map, so the logical fold of TreeAMR's design could not reach it; Erik
widened TreeAMR's atlas contract so that `chart_locate` may return the
image's position with the symmetry, which this atlas does for every
point. Measured, for every symmetry of the graded seven-patch and the
thirteen-patch ball: glued faces one surface, or the turn's image, to
1e-12; every point of the full ball folded and carried back to 1e-12; the
kept share of the volume to 1e-11 relative (8 Gauss points per root left
7e-11 on the graded ball, 12 as `volume_tests.jl` uses); TreeAMR's
interpolated ghosts on the reduced seven-patch ball equal to the full
ball's to 1e-12. The suite, 111,456 assertions with these, against
TreeAMR's M21 checkout.

*Ties between shells* (2026-11-25, found by TreeWave's M21 runs). The
seven-patch ball reduced by a quarter turn drifted from the full ball,
from roundoff at `t = 0.05` to 2e-8 at `t = 0.5`, seemingly exponential,
largest where the `+z` shell's seam meets its glue to the `+y` shell; the
octant and the half turn agreed to roundoff. The cause was the full ball:
`ball_face` broke a tie `|x| = |y|` toward the `x` shell, which commutes
with the mirrors but not with the turn, and the shells' diagonal corner
ghosts lie on such ties, so the full ball's run was not symmetric under
the turn (random data and its turned image 3e-2 apart after `t = 2`); the
"growth" was that asymmetry crossing from the shells' edges to the seam.
No rule keeps both the mirrors and the turn, so the balls took `ties`,
`:mirror` (the old rule, the default, bit for bit) or `:turn`, and a
reduced ball's `full` the rule its symmetry keeps; the constructors refuse
the other. Averaging the two shells at a tie, which would need TreeAMR
to take two sources per ghost, was left open.

*On closed blocks* (2026-11-30). TreeAMR's M21 was put on hold behind
its M22 and redone on closed blocks, with the keyword shapes this layout
already used (`mirror` per patch, a glue entry's `turn`, `rotating = (1,
2)` or `halfturn = (1, 2)` by labels). The branch was merged onto `main`
(TreeAMR 0.3) unchanged but for `[sources]`: every cut is still a low
face, which closed blocks no longer ask for but do not mind. The suite,
112,240 assertions, passes against TreeAMR's closed-block M21 checkout,
the reduced seven-patch ball's interpolated ghosts within 1e-12 of the
full ball's under all seven symmetries.

### M5 — Unified states

2026-12-01. TreeAMR's rule that every state an application stores is
unified at all times (Erik's decision that day, replacing the rule that
a reader settles a state before reading it). This package writes no
state, so the rule asks nothing of its code; its layouts hold the shared
points the rule is about, and `unified_tests.jl` checks it on each: the
annulus, both balls, the seven-patch ball under all seven symmetries and
the thirteen-patch ball under the bitant, the case where
TreeGeneralizedHarmonic found the mirror plane halved. Against TreeAMR's
`main`: `unify!` idempotent, an odd variable exactly zero on every mirror
plane, and a state unified bit for bit through three RK4 steps ending
with `unify!(du)`; without it the copies drift apart at the first step
on every ball, while the annulus's aligned glue keeps them equal. Against
TreeAMR 0.3.1, from before the fix, the reduced seven-patch and
thirteen-patch balls' `unify!` was not idempotent and random data kept
0.44 and 0.47 on `z = 0` after a fill. The *Ties between shells* text
said the two shells' copies of their common face differ by the
truncation error, which was true before closed blocks; the copies are
one number, and the interpolants from either shell differ. TreeAMR
released them that day as 0.3.3; `[compat] TreeAMR` rose to `"0.3.3"`,
the `[sources]` entries that had taken its `main` went, and the version
to 0.1.2.

### M6 — The six-patch shell

2026-12-12. Erik asked for a six-patch system, a ball with a ball
excised, and chose that day: the name `SixPatchShell`; its radius linear
in `ξ_k` with the seven-patch ball's exponential grading as an option,
rather than linear only or logarithmic, so that every shell keeps one
function of `|x|` (the radius aligned across every glue, `√g` factored)
and an excision can still be resolved more finely near the hole; and its
symmetric reductions in the same change. It is the thirteen-patch ball's
outer layer standing alone, so the balls' shell routines serve it: the
grading and its inverse came out of the blended shells (`graded`,
`ungraded`), the outer shells' profile took the grading
(`radius_profile`, the thirteen-patch ball's bits unchanged), the
gnomonic area element became `gnomonic_volume`, and the face choice by
the tie rule `largest_dimension`. `inner_radius` was added for the
boundary hook, which fills both spheres, since no face kind per `(dim,
side)` reaches either. `SymmetricBall` needed no change but its words:
it already cut shells by their `(k, s)`. Every test of the other
layouts holds on the shell at `(2, 1)` and graded at `(3, 2)`, within the
same bounds: the derivatives against ForwardDiff half a root past every
box, the atlas inside, on faces and past the boxes, with both spheres'
outsides `nothing`; the radius aligned between every glued pair; `√g`
integrating to `4π(R1³ − R0³)/3` to 1e-12; all seven symmetries of the
graded shell `(2, 3)`, and TreeAMR's interpolated ghosts on the reduced
shell `(2, 1)` within 1e-12 of the full shell's under all seven; the
unified rule on the shell and on its octant and quarter turn. The local
run, 139,778 assertions, took 58 s; the kernel test passed on Metal
(1.11.1), the shell's maps and atlas in `Float32` among them.

### M7 — A graded radius on the thirteen-patch ball

2026-12-13. TreeGeneralizedHarmonic asked for a graded radius on the
thirteen-patch ball's outer shells, for the binary's ball: the radial
spacing uniform at `M/2` through the extraction radii out to `r_res =
(T + R_ext)/2`, and free to grow beyond, where a reflection cannot return
to `R_ext` in time. The seven-patch ball's exponential grading, which M6
gave the outer shells' profile, grows from the inner sphere on: at `M/2`
on `Rm = 32` with `R1 = 1060` it is `1.6 M` at 100 M. Three ways were
weighed: a line joined to an exponential at `Rg`, which leaves a jump in
`r″` and so in the Hessian that a scheme second order in space evaluates
at every point, an error at the join that does not shrink with the
spacing; a second layer of outer shells glued at `Rg`, which puts the
kink where the interpolated ghosts already handle one, at the price of a
new layout; and one smooth profile. Erik chose the smooth one,
`grading = (Rg, β)` with `r′ ∝ 1 + e^{β(ξ_k − ξg)}`, the constructor
finding the knee `ξg` from `Rg`, and the inverse by Newton's iteration.

`r` is normalized by `P(m′)`, so that both spheres hold in every number
type; the knee is the one value stored rather than formed at the call,
since finding it is a bisection, and `r(ξg) = Rg` holds to `T`'s rounding.
MultiFloats has no `expm1`, which `P` needs near `ξ_k = 0`, so it joined
`sincos_local` and `atan_local` as `expm1_local`, with a series in the
MultiFloats extension and the chain rule in the ForwardDiff one. A first
check of the refusals found that a growth rate of `10³⁰` in `Float32`
drove the bisection to the outer sphere without overflowing `P(m′)` there;
the constructor now checks that the knee found puts `Rg` on the radius.

The graded ball `(4, 2, 3)`, `grading = (3, 1.5)`, joined the layouts
under test, and replaced the ungraded one in the symmetric tests, as the
graded seven-patch ball and shell had; a graded `(2, 1, 1)` joined the
unified tests. A test of the profile at TreeGeneralizedHarmonic's radii
(`Rm = 40`, `Rg = 560`, `R1 = 1060`, `m′ = 160`, `β = 1/2`) checks the
spacing uniform inside the knee to `e^{−β(ξg − ξ_k)}`, twice it at the
knee, growing by `e^β` a root beyond, and the inverse to `10⁻¹⁴`. The
local run, 171,307 assertions, took 85 s; the kernel test passed on Metal
(1.11.1), the graded ball's maps and Newton inverse in `Float32` among
them. The version is 0.1.4.

### TreeAMR 0.4

2026-12-15. TreeAMR 0.4.0 moved to KernelAbstractions 0.10, whose CPU
backend, PoCL, compiles a kernel as device code; its API is 0.3's.
Everything in `src/` at a point already ran in a kernel on Metal and
CUDA, so the package's change was the bound: `[compat] TreeAMR` rose
from `"0.3.3"` to `"0.4"`, the test environment's from `"0.3.4"` to
`"0.4"` beside `KernelAbstractions = "0.10"`; the two environments took
TreeAMR from its pull request's branch through `[sources]` until 0.4.0
was registered the same day, and the suite then passed against the
registered release. Two tests had relied on the CPU running a kernel as
plain Julia. The RK4 test's data multiplied its mirror factors by `prod`
over `1:D`, a reduction over a range, which PoCL refuses ("Recursion
detected", `mapreduce_impl`); it multiplies over a tuple. And the kernel
test held the CPU to the host's values within 4 ulps, "the same code on
the same libm", which no longer holds: the graded seven-patch ball
came out 4.5 ulps from the host's. The CPU now meets a device's
`Float64` bound, 1e-12 of the `Float64` values. The version is 0.1.5.

### Maps without closures

2026-12-30. TreeGeneralizedHarmonic measured its right-hand side on the
thirteen-patch ball on an H100 and found a shell point at 3.48 ns, about
1.4 ns of it the map: the compiled kernel kept 12 calls into the closures of
`shell_hessian`, which used `ntuple` and the local functions `ddq` and
`ddG`. Its prototype of the same terms without closures brought the point
to 2.50 ns. The maps here were rewritten that way: `@ntuple` and `ifelse`
for `ntuple`, branches and the cube's broadcast, `shell_second` for `ddG`
(called for the six components of the symmetric `∂_eb G` rather than nine),
and `pick` for the run-time `ξ[k]`; `evalpoint` and `SymmetricBall`'s
`full_point` alike, so that the annulus and the six-patch shell gained it
too.

No value changed. The old and the new maps agreed bit for bit, signed
zeros included, in 6.5 million values: both balls and the six-patch shell,
graded and not, whole and under all seven symmetries, and the annulus, on
every patch, at random points half a root past the boxes and at nodes, in
`Float64`, `Float32`, `Float64x2`, `BigFloat` and ForwardDiff's duals over
`Float64` and `Float64x2`. GPUCompiler's PTX for the Hessian alone went
from 7 or 8 functions with 52 to 66 calls to one function without a call
or a stack (the device's `sqrt`, `exp` and `expm1` replaced by inlined
stand-ins, compiled on a laptop, not run). `device_tests.jl` now asserts
that Julia's optimized code of the three maps has no call left; on the old
maps it finds three closures in each shell's Hessian and the run-time
index. The quick tier's 171,395 assertions passed on the laptop, and the
kernel test on Metal (1.13.0). The time on a GPU is
TreeGeneralizedHarmonic's to measure. The version is 0.1.6.
