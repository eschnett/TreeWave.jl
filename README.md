# TreeWave.jl

[![CI](https://github.com/eschnett/TreeWave.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/eschnett/TreeWave.jl/actions/workflows/CI.yml)
[![codecov](https://codecov.io/gh/eschnett/TreeWave.jl/graph/badge.svg?token=VBEVO2ZL6E)](https://codecov.io/gh/eschnett/TreeWave.jl)

`TreeWave` solves the scalar wave equation in 2nd-order form, as a
sample application for
[TreeAMR](https://github.com/eschnett/TreeAMR.jl).

**Contents**

- [What it solves](#what-it-solves)
- [Running it](#running-it)
- [Threads and devices](#threads-and-devices)
- [Design](#design)

## What it solves

That is `∂ₜu = v`, `∂ₜv = ∇²u` on a periodic box, with three initial
conditions: a standing sine mode, used to measure convergence order; a
travelling super-Gaussian pulse, used to exercise a refined region that
follows it; and a 2D radial blast wave, whose feature loses amplitude as
it spreads and whose refined region therefore has to grow.

Every driver takes the floating-point type to run in as a leading
argument, defaulting to `Float64` — `track_pulse(Float32, Val(1))` — so a
case can be run in single precision on a device with no hardware fp64, or
in a MultiFloats software type. See "Precision" in [CODE.md](CODE.md) for
what that does and does not buy.

The values sit on **cell boundaries**: every driver takes a `centering`
keyword defaulting to `vertexcentered(D)`, which is the natural layout for
a wave equation and the one where restriction across a coarse-fine
interface is exact injection — so only the prolongation order enters the
global convergence rate, and one ghost plane suffices at order 4 where
cell centring needs two. `cellcentered(D)` runs the same studies for
comparison, and does so in the tests' gate tier. "Centerings" in [CODE.md](CODE.md) has what
changes and what, measurably, does not.

On TreeAMR's forests of patches, with the maps of
[TreeMultiPatch](https://github.com/eschnett/TreeMultiPatch.jl), the same
equation runs in each patch's logical coordinates through the metric,
vertex-centred only: `annulus_errors` evolves the rotating Bessel mode on
the four-patch annulus, with Neumann walls, and `ball_errors` a plane
wave on the seven-patch ball, whose ghosts across its kinked glues
TreeAMR interpolates; both converge at second order. "Patches" in
[CODE.md](CODE.md) has the scheme.

## Running it

```bash
julia --project=. -e 'using Pkg; Pkg.test()'   # the quick tier of the tests
julia --project=bin bin/visualize.jl           # solution, error, error norms
julia --project=bin bin/visualize.jl --type=f32   # the same run, single precision
julia --project=bin bin/visualize.jl --centering=cell   # and the other layout
julia --project=bin bin/visualize2d.jl         # the blast wave and its mesh
julia -t auto --project=. bin/benchmark.jl     # where the time goes
```

The blast wave also runs in a web browser, drawn live on its adapting mesh:
[demo/wasm](demo/wasm/README.md) has the program, the page and how to build
them.

## Threads and devices

It runs threaded with nothing to configure: start Julia with `-t` and
every loop over blocks — TreeAMR's and this package's — is parallel, and
the answer is bit-identical whatever the thread count. What that does and
does not buy is measured under "Multi-threading" in [CODE.md](CODE.md).

It also runs on a GPU with nothing to configure but where the storage
goes: every driver takes a KernelAbstractions `backend` alongside its
type, and both viewers and the benchmark take `--backend=cuda|metal`. No
device package is a dependency of this one. "Running on a device" in
[CODE.md](CODE.md) has what that buys on an M3 Pro and on an H200, both
tables, and the reason they differ.

A bare `Pkg.test()` runs the quick tier on a budget of three cores;
`TREEWAVE_TEST_TIER=gate` runs everything, and is meant for a cluster
node. The tiers follow TreeAMR's
[`TESTING.md`](https://github.com/eschnett/TreeAMR.jl/blob/main/TESTING.md);
"Tests" in [CODE.md](CODE.md) says what is in which.

## Design

See [CODE.md](CODE.md) for the design and the measured results, and
[HISTORY.md](HISTORY.md) for how it got there.
