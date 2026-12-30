# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**Contents**

- [Read first, and where things go](#read-first-and-where-things-go)
- [What this is](#what-this-is)
- [Commands](#commands)
- [Rules and sharp edges](#rules-and-sharp-edges)
- [Repository facts](#repository-facts)

## Read first, and where things go

Read `CODE.md` before changing anything non-trivial: it says why things
are the way they are. The files split as in TreeAMR (its `CLAUDE.md`):
`README.md` for users, `CODE.md` the current design in the present tense,
`PLAN.md` the milestones, `HISTORY.md` who decided what and when, and the
records of finished milestones. Every fact lives in one file. Keep the
tables of contents current. The conventions are TreeAMR's: 4-space
indent, about 90 columns, prose-first docstrings, `ArgumentError`s that
say why, testsets named as claims, each opening with a comment naming
the failure it guards.

## What this is

The multi-patch layouts of TreeAMR's forests of patches (TreeAMR's M20):
the annulus and the two balls, their glue, maps, frames and atlases. No
physics.

## Commands

The tests run in tiers, each within a budget, by the rules of TreeAMR's
`TESTING.md`, which hold for every Tree* repository; `CODE.md`, "Tests",
says what is in which tier here. The tier variable is
`TREEMULTIPATCH_TEST_TIER` (`quick` unless set; `gate`, `full`). A run
sizes itself by its core budget (`TREE_TEST_CORES`, three unless set),
never by the machine, and takes the machine-wide test lock, waiting for
it while another run holds it. The layout over processes, the tiers and
the lock are TreeAMR's shared test code, `test/shared/TreeTests.jl`,
which `runtests.jl` includes from the TreeAMR it tests against.

**Before opening a pull request, run the local run**: the quick tier,
one process of one thread (55 s; the budget is 5 min):

```bash
JULIA_NUM_PRECOMPILE_TASKS=3 julia --project=. -e 'using Pkg; Pkg.test()'
```

One file or several, after the helpers, in one process:

```bash
julia --project=test test/runtests.jl atlas_tests
```

The local run's device half: the kernel test on Metal, from a scratch
environment that develops this checkout and adds Metal and the test
dependencies; the test environment must not gain a device package
(`CODE.md`, "Tests"):

```bash
TREEMULTIPATCH_TEST_BACKEND=metal julia --project=<env> test/runtests.jl device_tests
```

**Before a merge, the gate**: the gate tier on a cluster, on the pull
request's head commit, as `jobs/gate.toml` (a CPU node: bounds-checked,
and on threads) and `jobs/gate-gpu.toml` (the kernel test on CUDA, in
`Float64` and `Float32`). `ci/gate.sh` finds TreeAMR's script in the
test environment, which must be instantiated, and runs it on this
repository: it snapshots the commit, submits both and reports; with
`--post` it sets the commit status `gate`, which a session may do on the
head commit of a pull request it opened and nowhere else. `TESTING.md`
is the standing answer for these jobs:

```bash
ci/gate.sh submit --site symmetry --post
```

```bash
ci/gate.sh collect --site symmetry --post
```

## Rules and sharp edges

- **TreeAMR's exports and public `chart_*` only**, `[compat] TreeAMR =
  "0.4"`, KernelAbstractions 0.10, whose CPU backend compiles a kernel as
  device code (`CODE.md`, "Unified states"). Needing an internal means it belongs in
  TreeAMR, exported.
- **Everything at a point runs in a kernel**: `isbits` layouts, no
  allocation, concrete inferred types. No `Base.setindex` at a run-time
  index, no variable both captured by a closure and reassigned; the
  suite checks the types ("Code structure" in `CODE.md`).
- **No closure in a map** (`chart_map`, `chart_jacobian`,
  `chart_hessian` and what they call): `@ntuple` and `ifelse`, not
  `ntuple`, a local function or a broadcast, and `pick(ξ, k)`, not `ξ[k]`,
  at a run-time `k`; the suite checks it ("Code structure" in `CODE.md`).
- **Every map promotes** to the evaluation type and forms its constants
  there, and calls `sincos_local`/`atan_local`, not `sin`/`cos`/`sincos`
  (`CODE.md`, "Number types").
- **Maps hold past the box**: a change to a map is tested half a root
  past every box.
- **Every radial coordinate runs outward**; a glue change is tested by
  "A glued face is one surface under both patches' maps".
- **Every stored state is unified** (TreeAMR's rule of 2026-12-01,
  `CODE.md`, "Unified states"): a change to a glue, a seam or a mirror is
  tested by `unified_tests`, which checks it with zero tolerance.
- **The scheme stays in the application** (`CODE.md`, "What stays in the
  applications").

## Repository facts

- Remote: `github.com/eschnett/TreeMultiPatch.jl`, branch `main`.
  Registered in General from 0.1.1. TreeAMR comes from General, bounded
  by `[compat]` alone; a branch that needs an unreleased TreeAMR takes it
  through `[sources]` until the release, and removes the entry with it.
- CI (`.github/workflows/CI.yml`) tests on Julia 1.13. A pull request
  and a push to `main` run the quick tier on Linux, bounds checks forced,
  in one job; the gate tier and coverage (Codecov, through
  the `CODECOV_TOKEN` secret) run on a schedule, daily when `main`
  changed and every Monday, and Markdown-only changes run nothing
  (`HISTORY.md`, "Tests"). So **run the local run before opening a pull
  request**, which is the only arm64 and macOS run there is, **and
  the gate before it is merged** ("Commands"). TagBot (`TagBot.yml`) tags each registered version and needs
  a write deploy key behind the `DOCUMENTER_KEY` secret, as in TreeAMR.
- `Manifest.toml` files are gitignored; `test/Project.toml` locates the
  package through `[sources]`, and bounds TreeAMR at `0.4` and
  KernelAbstractions at `0.10`.
- Julia 1.13, the floor of every Tree* package.
