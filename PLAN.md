# TreeMultiPatch.jl — Plan

**Contents**

- [Milestones](#milestones)
  - [M1 — The layouts, their maps and atlases](#m1--the-layouts-their-maps-and-atlases)
  - [M2 — TreeWaveOLDG and TreeWave on TreeMultiPatch](#m2--treewaveoldg-and-treewave-on-treemultipatch)
  - [M3 — Release](#m3--release)
  - [M4 — Symmetric balls](#m4--symmetric-balls)
  - [M5 — Unified states](#m5--unified-states)
  - [M6 — The six-patch shell](#m6--the-six-patch-shell)
  - [M7 — A graded radius on the thirteen-patch ball](#m7--a-graded-radius-on-the-thirteen-patch-ball)

The package is TreeAMR's M20 step 1; its milestones follow that plan
(TreeAMR's `PLAN.md`, "M20 — TreeMultiPatch, and finite differences on
patches").

## Milestones

### M1 — The layouts, their maps and atlases

Done 2026-11-23; the design is in [CODE.md](CODE.md), the record in
[HISTORY.md](HISTORY.md#m1--the-layouts-their-maps-and-atlases).

### M2 — TreeWaveOLDG and TreeWave on TreeMultiPatch

TreeAMR's M20 steps 2, 3 and 5, in those packages. What this package
owes them, if they ask:

- whatever TreeWaveOLDG's port turns up missing: the port replaces
  `annulus_forest(T, P, E; …)` and its kind by `layout_forest(layout;
  N = E(P+1), …)`, `geometry_frame` by `patch_frame`,
  `physical_coordinates` by `TreeAMR.chart_map`, and recomputes its
  flux coefficients and `jacobian_factor` from the frame and the volume
  factors; the three shells over the cube's low faces now run outward
  (CODE.md, "Departures from TreeWaveOLDG").

*Done when* TreeWaveOLDG's convergence tables and energies on the
annulus and both balls are what they were, and TreeWave's annulus and
seven-patch ball run on these layouts.

### M3 — Release

Register TreeMultiPatch (Erik's step), 0.1.1 first. Its
`[compat] TreeAMR` was `"0.3.1"`, the release that carries TreeAMR's M21
(M4), taken from General; it is `"0.3.3"` since M5.

*Done when* TreeMultiPatch is registered and TreeWaveOLDG and TreeWave
resolve it.

### M4 — Symmetric balls

TreeAMR's M21 step 5. Done 2026-11-25 on TreeAMR 0.2.12, and again
2026-11-30 on closed blocks: the balls reduced by mirrors and turns about
`z` (`SymmetricBall`), on the branch `eschnett-claude/m21-closed-blocks`,
against TreeAMR's M21 checkout; the design is in
[CODE.md](CODE.md#symmetric-balls), the record in
[HISTORY.md](HISTORY.md#m21--symmetric-balls-treeamrs-m21-step-5).

### M5 — Unified states

TreeAMR's rule that every stored state is unified (Erik's decision of
2026-12-01). Done 2026-12-01 on TreeAMR 0.3.3, the release that carries
the rule's `isunified` and the fix for an odd variable on a mirror plane
at an interpolated glue: the suite holds the rule on every layout
(`unified_tests.jl`), and `[compat] TreeAMR = "0.3.3"`, so that no
reduced ball runs with the mirror plane halved, in version 0.1.2. The
design is in [CODE.md](CODE.md#unified-states), the record in
[HISTORY.md](HISTORY.md#m5--unified-states). Registering 0.1.2 is
Erik's step.

### M6 — The six-patch shell

A ball with a ball excised, for an excised black hole: `SixPatchShell(R0,
R1, (n, m); grading)`, the thirteen-patch ball's outer layer standing
alone, its radius graded as the seven-patch ball's, reduced by the balls'
symmetries, with `inner_radius` for the boundary hook (Erik's request and
choices of 2026-12-12). The design is in
[CODE.md](CODE.md#the-six-patch-shell).

*Done when* the shell passes every test the other layouts do (the maps
against ForwardDiff past the box, the atlas, the alignment of its radius,
its forest and both spheres unglued, its volume), every symmetry of it
the reduced-ball tests, its interpolated ghosts reduced equal to the full
shell's, and the unified rule on it; the local run and the gate pass on
the pull request; version 0.1.3 is registered (Erik's step).

### M7 — A graded radius on the thirteen-patch ball

TreeGeneralizedHarmonic's request (its `CODE.md`, "Upstream
prerequisites", item 8; its `PLAN.md`, steps B5 and H5): the outer
shells' radial spacing uniform through its wave zone and growing beyond.
`ThirteenPatchBall(…; grading = (Rg, β))`, the smooth profile `r′ ∝ 1 +
e^{β(ξ_k − ξg)}` (Erik's choice of 2026-12-13, over the seven-patch ball's
exponential grading and over a second layer of shells glued at `Rg`).
The design is in [CODE.md](CODE.md#the-balls).

*Done when* the graded ball passes every test the other layouts do (the
maps against ForwardDiff past the box, `Float64x2` against `BigFloat`, the
atlas, the alignment of its radius, its volume, every symmetry, the
unified rule), the profile's own claims hold (uniform inside the knee,
`e^β` a root beyond, `Rg` on the knee), the ungraded ball is unchanged;
the local run and the gate pass on the pull request; version 0.1.4 is
registered (Erik's step).
