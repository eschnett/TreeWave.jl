# TreeWave.jl — History

How the package got where it is. [CODE.md](CODE.md) describes the
current design; this file keeps what changed, when and why, the
measurements that later ones replaced, and the dependency history,
ordered by `CODE.md`'s sections.

The milestone numbers here and in `CODE.md` are TreeAMR's, not this
package's. **M5** threads both halves of what TreeAMR owns: every
per-cell kernel and every host-side pass over blocks. **M6** makes the
*storage* decide where the work runs: `backend` is a keyword on
`FieldSet`. **M7** (TreeAMR 0.1.5) is distributed meshes. **M8** is
centerings — `fs.G` per dimension on the field set, and vertex-like
layouts — and, as its other half, conservation at coarse-fine faces
(`InterfaceSchedule`, `restrict_interfaces!`).

**Contents**

- [Goals](#goals)
  - [The one exception to "public API only"](#the-one-exception-to-public-api-only)
  - [The order of the milestones](#the-order-of-the-milestones)
- [Initial conditions](#initial-conditions)
  - [The pulse's sign bug](#the-pulses-sign-bug)
- [Centerings](#centerings)
  - [What the M8 port changed](#what-the-m8-port-changed)
  - [Closed blocks](#closed-blocks)
  - [Every stored state unified](#every-stored-state-unified)
- [Patches](#patches)
  - [M20 step 3: the annulus](#m20-step-3-the-annulus)
  - [M20 step 5: the seven-patch ball](#m20-step-5-the-seven-patch-ball)
  - [M21 step 6: the symmetric balls](#m21-step-6-the-symmetric-balls)
- [The refinement criterion](#the-refinement-criterion)
  - [The blast wave's calibration recipe](#the-blast-waves-calibration-recipe)
- [Multi-threading](#multi-threading)
  - [Threading the application's own loops](#threading-the-applications-own-loops)
  - [Page interleaving, read the wrong way round](#page-interleaving-read-the-wrong-way-round)
  - [The refinement flags' scaling](#the-refinement-flags-scaling)
- [Running on a device](#running-on-a-device)
  - [The diagnostics move to `mesh_mapreduce`](#the-diagnostics-move-to-mesh_mapreduce)
  - [The diagnostics move to `mesh_fold`](#the-diagnostics-move-to-mesh_fold)
  - [M3 Pro timings before M8](#m3-pro-timings-before-m8)
- [Driving a run from a script](#driving-a-run-from-a-script)
  - [The viewers stopped watching through `observer`](#the-viewers-stopped-watching-through-observer)
- [In a web browser](#in-a-web-browser)
- [Tests](#tests)
  - [Test tiers and budgets](#test-tiers-and-budgets)
- [Measured results](#measured-results)
  - [The blast wave's L2 rate](#the-blast-waves-l2-rate)
- [Dependencies and the Julia floor](#dependencies-and-the-julia-floor)
  - [The Julia floor](#the-julia-floor)
  - [The TreeAMR bound](#the-treeamr-bound)
  - [From two branch pins to one bound](#from-two-branch-pins-to-one-bound)
  - [Two CI tiers](#two-ci-tiers)
  - [Precompiled code and mixed runners](#precompiled-code-and-mixed-runners)

## Goals

### The one exception to "public API only"

Nothing here uses anything but TreeAMR's public API
([CODE.md](CODE.md#goals)). There was exactly one exception, and
recording it rather than quietly taking it is what got it fixed:
`TreeAMR.block_partials`, the per-block reduction every diagnostic
upstream is built on, was unexported and ought not to have been.
Upstream agreed, and it is now public as `block_mapreduce` — with a
better signature than the one this package was reaching for — and its
whole-mesh form `mesh_mapreduce` is what the diagnostics here now call.

Using it was the one documented exception to the "public API only" rule,
with a request to make upstream. Upstream took the request and, in taking
it, found three things wrong with the signature this package had been
working around — worth recording, because finding them is the argument
for reporting an internal you depend on rather than quietly depending on
it:

- It took a host block-reducer *and* a kernel-form fold, which had to
  agree and which nothing checked. Every call here passed both, spelled
  twice (`w -> maximum(abs, w)` and `(a, x) -> max(a, abs(x))`). They can
  disagree: upstream measured a 3.0e-15 divergence in `D = 1` with a
  scalar variable selection, where the host view goes `IndexLinear` and
  `sum` turns pairwise. The public form is `mapreduce`-shaped, so the
  four call sites here each collapsed to one line.
- It took a bare array plus the matching ghost offset. Every call here
  passed `fs.work, fs; g=G`, and getting `g` wrong would have read the
  ghosts silently. The public form takes the field set and works it out.
- Its variable selection meant different things on the two backends. The
  public form refuses anything a kernel cannot take, with a reason.

### The order of the milestones

The last three goals in [CODE.md](CODE.md#goals) were reached in order:
the caller's floating-point type first, the caller's storage one
milestone later, and the caller's values — centerings — a milestone later
again. The order of the first two was not arbitrary — a device port on
top of a `Float64`-only application would have been a rewrite rather than
a keyword, and the `Float32` work was where the stray `Float64` literals
were found while they were still cheap to find.

## Initial conditions

### The pulse's sign bug

The load-bearing minus sign on the pulse's `∂ₜu`
([CODE.md](CODE.md#travelling-super-gaussian-pulse-srcsupergaussianjl))
was a real bug in the first draft of this package, introduced when
TreeAMR's closed-form Gaussian derivative was replaced by a call to
`dsupergaussian` and the sign that had been folded into the algebra was
lost. The measured L∞ error at the pulse test's finest mesh was 110
before the fix and 43 after, against 0.09 once the resolution question —
the order `n`, in the same section of `CODE.md` — was also settled — the
sign fix alone was not enough to make the error small, which is why both
had to be found.

## Centerings

### What the M8 port changed

`coordinates(fs, b, idx)` replaced `cell_center` in M8. Since M8, `fs.G`
is an `NTuple{D,Int}`; a schedule is built from the field set and takes
the backend with the rest of the layout; `hostcopy` copies the ghost
width and the centering as well as the forest; and `test/device_tests.jl`
compares the two forms of the refinement criterion on both centerings as
well as at two precisions. [CODE.md](CODE.md#centerings) describes all of
these as they are.

### Closed blocks

TreeAMR 0.3 (its M22, closed blocks) gives a block both face planes of a
vertex-like dimension, a point on a block face a copy on every block
holding it; the appendix of M20, the derived high wall point and the
`closed` and `appendix` keywords are gone. Ported in TreeAMR's M22 step
10 (2026-11-26):

- The Löhner sweep walks the closed box and reports the cells touching
  the firing points, as `firing_boxes` does.
- The patch right-hand side lost its `isowned` test and its `appendix`
  keywords; `owned_points` and the ball's symmetry check walk the closed
  box, once per patch holding a point; the metric is placed by
  `nodeposition`.
- The reductions say `primaries`: `true` for `blast_coverage`'s count,
  `false` for the maxima.
- The drivers measure `unified(u, fs, schedule)`. Without it the
  vertex-centred sine wave at prolongation order 2 measured L2 0.211,
  0.144, 0.100 and L∞ 1.58, 1.57, 1.57 at `N = 8, 16, 32` in 1D, a rate
  of 0.54 where TreeAMR's own copy of the study gave 1.0: the coarse
  copy of each coarse-fine face point, integrated with the coarse
  stencil and never read, was what the norm saw. Unified, the numbers
  are TreeAMR's to the last bit (L2 0.0736, 0.0377, 0.0191).
- The state-length test now asserts `(N + 1)^D` per block for a
  vertex-centred set, where it asserted `N^D` and equality with the
  cell-centred state.
- The ball's energy from random data (`ball_energies(N = 8, every =
  10)`), M20's code against the port, `t = 0, 10, …, 160`:
  314.3 → 297.1, 0.312 → 0.409, 0.0878 → 0.108, 0.0467 → 0.0517,
  0.0289 → 0.0275, 0.0202 → 0.0165, 0.0149 → 0.0115, 0.0122 → 0.00779,
  0.00992 → 0.00592, 0.00783 → 0.00488, 0.00687 → 0.00383, 0.00603 →
  0.00287, 0.00509 → 0.00284, 0.00439 → 0.00208, 0.00392 → 0.00223,
  0.00345 → 0.00202, 0.00310 → 0.00188. Bounded by the initial energy
  in both; M20's decreases at every sample after the first, the port's
  rises once, by 7 %, between `t = 130` and 140. The test's claim, to
  `t = 40`, holds in both. The data differ from the first sample on:
  the state is longer, so the same seed fills it differently.
- That port left the outer sphere evolved: its plane, a ghost plane
  under half-open ownership that the hook wrote, became an own point
  that the hook no longer touched, so the closed ball was no longer
  Dirichlet there. The review asked for the energy to `t = 640`; with
  the hooks made `wall = :prescribed` and the state settled by a fill
  (`patch_evolve`), and both runs given the same physical data (every
  point of patch `q` at integer position `I` a hashed value of `(q, I,
  variable)`), M20 against the port: `E(0)` 316.5 → 280.4, `E(10)` 0.5022
  → 0.5016, `E(160)` 0.00826 → 0.00910, `E(320)` 0.00287 → 0.00318,
  `E(640)` 0.000530 → 0.000592; `E(320)/E(160)` 0.347 → 0.350,
  `E(640)/E(480)` 0.436 → 0.437. Both rise at the same three samples,
  `t = 470`, 500 and 530, by at most 0.1 %, and fall on average
  throughout. The initial energies differ in the data the first fill
  leaves, not in the quadrature: by region, with the scheme's weights,
  M20 against the port, the glued face points 70.2 → 43.6, the points
  next to a face 137.1 → 128.3, the sphere 10.8 → 10.1 and the interior
  98.4 → 98.4 (bit for bit), over volumes identical to the last digit
  (112.420 in all, `patch_volume` too). Every patch holding a glued
  point draws its own value there; M20 evolved each patch's copy as
  drawn, and the closed fill makes the copies their mean (stage A),
  which lowers the variance of independent draws, so the glued faces and
  the gradients next to them carry less energy.

The numbers under "Measured results" in `CODE.md` were not measured
again for the port; the suite's asserted rates hold.

### Every stored state unified

Erik's decision of 2026-12-01, TreeAMR's `docs/src/unified.md`: every
state an application stores is unified at all times, every copy of a
shared point holding the value the fill would give it. It replaces the
convention of 2026-11-27, "settle or `unify!` a state before reading
it", which the drivers followed through `unified(u, fs, schedule)`, a
`unify!` on a copy, and the ball through a fill and a `gather!` at the
end of `patch_evolve`. That convention was nothing anyone enforced, and
in TreeGeneralizedHarmonic a recorded state was never settled.

- Both right-hand sides end with `unify!(du, fs, schedule)`. On patches,
  where the ball's hooks are `wall = :prescribed`, `du` on the sphere is
  first the hook's rate (`wall_rate`, `hook_rate`), since `unify!` runs
  no hook; the wall is found once as the points a fill with a hook of
  ones writes (`prescribed_walls`).
- Initial data is unified on writing: `initial_state` (`gather!`, then
  `unify!`) on the flat box and the annulus, `settled_state` (a fill with
  the hook, then `gather!`) for the ball's exact and random data. The
  adaptive drivers and the viewers fill after rebuilding the schedule on
  a regrid, before the next `gather!`. The change was written against
  TreeAMR 0.3.2 and filled after `adapt_to_initial_data!` too; 0.3.3,
  released the same day, ends that function with a fill, so the bound
  went to `"0.3.3"` and the extra fill was dropped.
- `unified` is gone, from the exports too, and so is `patch_evolve`'s
  closing settle; the drivers read the integrator's state as it is.
- The version went from 0.1.1 to 0.2.0: removing an exported name, and
  requiring `wall_rate` of a `PatchWaveProblem` whose hook prescribes
  the wall, break callers, which in a `0.x` series is a minor bump.
- `test/unified_tests.jl` checks the rule after every RK4 step at zero
  tolerance with TreeAMR's `isunified` (0.3.3). TreeAMR's
  other change of that day, stage P projecting every patch's copy on a
  mirror plane at an interpolated glue, does not reach this package: `u`
  and `v` are even, and an even variable is not projected.

Every number the drivers measure was the same to the 11 digits printed,
`HEAD` (8cbc626) against the change, on the CPU at one thread: the
sine wave in 1D at `N = 8, 16, 32` and in 2D, cell-centred too; the
annulus at `N = 8, 16`; the ball's L2, L∞ and near-glue L∞ at `N = 8,
16` with and without dissipation; the ball's energies to `t = 40`; the
pulse's and the blast wave's worst error, tracking, coverage and block
count. That is what the rule's argument predicts: the trajectory is the
one settled at the end, to rounding, and the drivers already measured a
settled state. Only numbers that are rounding to begin with moved: the
quarter turn's asymmetry at `N = 8`, `t = 2`, 9.4e-16 → 7.8e-16, and
the octant against its full ball 4.3e-14 → 3.5e-14 of a scale of 8.8.
On the sphere the state is now the hook's integrated rate rather than
the hook's value, 6e-10 apart at `dt = 1/32` in the unified test, below
the scheme's error by six orders. On TreeAMR 0.3.3, without the fill
after `adapt_to_initial_data!`, every one of these numbers is the same
bit for bit as on 0.3.2 with it.

## Patches

### M20 step 3: the annulus

TreeAMR's M20 brings TreeWave's scalar wave to the patch systems that
TreeWaveOLDG runs, as the simplified version of what
TreeGeneralizedHarmonic needs; the plan is in TreeAMR's `PLAN.md`, under
M20. Step 3, 2026-11-24, is the four-patch annulus with copied ghosts and
no TreeAMR change: the Laplacian through TreeMultiPatch's metric, and the
rotating Bessel mode converging at second order ([CODE.md](CODE.md#patches)
has the scheme, "Measured results" the numbers). Step 2, TreeWaveOLDG on
TreeMultiPatch, was set aside for the moment, since another session was
changing TreeWaveOLDG.

Erik decided that the wave equation on patches is vertex-centred only:
the cell-centred derivatives the flat box keeps as a comparison are not
carried over to patches.

TreeMultiPatch is not registered yet, so `Project.toml` and
`test/Project.toml` reached it through a `[sources]` path, relative to
this branch's worktree; on 2026-11-25, once it had a repository, the
path became its GitHub `main`, which CI can reach. Registering it is
M20's step 6, after which the entry gives way to a `[compat]` bound like
TreeAMR's.

### M20 step 5: the seven-patch ball

Step 5, 2026-11-24, ahead of step 2 as step 3 was: a plane wave on the
seven-patch ball, interpolated across every glue with closed ownership
and the appendix, TreeAMR's M20 step 4, which was not released yet, so
`[sources]` named TreeAMR's M20 checkout on this branch until 0.2.12
([The TreeAMR bound](#the-treeamr-bound)). The right-hand
side gained the appendix, Kreiss–Oliger dissipation of the scheme's
order plus one, and a boundary hook that follows the time; the ball
gained the energy and volume by each patch's trapezoidal rule and the
symmetry measurement ([CODE.md](CODE.md#the-seven-patch-ball-srcballjl)).
PLAN.md's criteria, and where each is met: the L2 error and the L∞ error
near the glues converge at second order, 2.02 and 2.21 without
dissipation, faster at `ε = 1/2` where the dissipation's third-order
error dominates (`ball_tests.jl`); the energy of the closed ball falls
monotonically over 33 crossings at `ε = 1/2`; the volume from the
quadrature converges at 2.00; a solution and its image under point
inversion evolve into each other's images to rounding; and the
difference from the mirror image, measured, is rounding as well, at
7.4e−16, as TreeAMR's prototype found for closed ownership. Unlike the
prototype's fourth-order scheme, this one was stable at `ε = 0.1`; at
`ε = 0` it was not.

### M21 step 6: the symmetric balls

2026-11-25, against TreeAMR's and TreeMultiPatch's M21 checkouts through
`[sources]`. `ball_problem` took `symmetry` and `refine`, `SymmetricWave`
and `ball_symmetric_difference` the comparison of a reduced ball's run
with the full ball's. The octant and the half turn agreed to rounding at
once; the quarter turn did not, from 3e-15 at `t = 0.05` to 2e-8 at `t =
0.5`, about `e^{25t}`, largest where the `+z` shell's seam meets its
kinked glue to the `+y` shell beside the cube. The right-hand side at
`t = 0` agreed with the full ball's to 1e-15 of its scale even for a
plane wave of `|k| ≈ 75`, at grid scale, so the reduced operator was
right; what was not symmetric was the full ball. Its run of the turned
wave sum lost the quarter-turn symmetry by 6e-4 by `t = 0.25`, first at
the `+z` shell's edges where three shells meet: TreeMultiPatch's atlas
broke a tie `|x| = |y|` toward the `x` shell, the shells' diagonal corner
ghosts lie on such ties, and the two shells' copies of their face differ
by the scheme's error. The rule commutes with the mirrors and not with
the turn, and the apparent growth was that asymmetry crossing to the
seam. Erik suggested, while this was being found, a 2D model and the
eigenvalues of the operator; the eigenvalues, at `N = 6`, confirmed that
the reduced ball has no growing mode at `ε = 1/2`. TreeMultiPatch's
balls took `ties`, `:mirror` the old rule and `:turn` one that commutes
with the turn, a reduced ball's `full` the one
its symmetry keeps, and this comparison runs against `full`. All seven
reductions then agreed to rounding over `t = 2`, and each reduced ball's
energy fell at every sample to `t = 40`.

Refined about the origin they did not, and cannot as TreeAMR stands: a
vertex-like set's coarse–fine face belongs to the fine block on its low
side and to the coarse block on its high side, so the refined full ball
is not symmetric (TreeAMR's own **(open)** item under "Centerings").
Measured at `roots = (4, 2)`, `refine = 1/2`, `t = 2`: 2.5e-5, 5.0e-5 and
8.4e-5 of scales 2.8, 5.6 and 8.9 for the bitant, the quadrant and the
octant. `roots = (4, 1)`, which the step's plan had in mind, is refused:
a shell's ghosts reach `x = 1/2` into the cube, the refined blocks' face.
Erik then chose, the same day, to redesign TreeAMR's ownership so that a
refined mesh keeps its symmetries, a breaking change to TreeAMR, and put
step 6 on hold until it lands rather than relax its criterion.

*On closed blocks* (2026-11-30). With TreeAMR's M22 released (0.3) and
its M21 redone on it, the branch was merged onto the 0.3 port and the
comparison's point walk taken from the appendix to the closed boxes.
Uniform, the seven reductions agree with their full balls as before, to
rounding. Refined at `roots = (4, 2)`, `refine = 1/2`, `t = 2`, they now
agree to rounding too: 2.4e-14, 2.3e-14, 3.0e-14, 2.5e-14, 2.2e-14,
3.0e-14 and 2.9e-14 of the scale for the bitant, the quadrant, the
octant, the quarter and half turns, and the two turns with the bitant.
The refined quarter turn first stopped in TreeAMR, its stage A taking a
point on the turned seams alone, beside a coarser block along the axis,
for a point on a kinked glue; fixed there. And the tie rule stopped
mattering: under `ties = :mirror` the full ball's run and its turned
image now agree to 9e-16 at `t = 2` (3e-2 before), since stage A makes
the two shells' copies of their face one number.

## The refinement criterion

### The blast wave's calibration recipe

The blast wave's calibration — max τ on uniform meshes at `t = 0.4`,
under [Measured results](CODE.md#measured-results) in `CODE.md` — did not
have to be redone for the second layout, but it had to be *re*measured to
say so, and the recipe is recorded there because the earlier entry did
not state it and reproducing it took a second attempt.

## Multi-threading

### Threading the application's own loops

With TreeAMR's M5, the two passes that call code living here — the
initial-data callback given to `fill_by_coordinates!` and the flag
function given to `flag_blocks` — were parallelized by updating the
dependency and changing nothing. That also made the package most of the
way ready for TreeAMR's M6: its initial data already ran inside a kernel
that reaches the geometry through per-block
`block_origins`/`block_spacings` arrays rather than through the tree,
which is the shape a device demands.

The four loops M5 did not reach
([CODE.md](CODE.md#what-was-left-for-the-application-to-thread)) were
measured before they were touched — 0.98×, 1.01× and 0.98× at eight
threads for the three the benchmark already covered, which is the flat
line a serial loop should give and the check that the benchmark reads
what it claims to.

The four loops that were this package's own to thread, at 8 threads on a
12-core laptop and 1.8M cells: the Hankel table 0.98× → 6.1×, the
amplitude scales 1.01× → 4.1×, the coverage reduction → 1.8×, the Hankel
contraction 0.98× → 1.1×. The last two are memory-bound and saturate; the
numbers are recorded so that a future "why is this only 2×" has an answer
already measured.

### Page interleaving, read the wrong way round

An earlier reading of the thread-scaling table
([CODE.md](CODE.md#what-it-buys-and-what-caps-it)) said interleaving the
pages did not help. That earlier entry recorded "the RHS is *slower*
interleaved (0.033 s against 0.047)" and concluded that TreeAMR's 2–6×
did not reproduce downstream. The two seconds in it are almost exactly
what the current sweep measures for the RHS at 64 threads — but they are
the *interleaved* figure first, so they say the opposite of the sentence
around them. The conclusion was drawn from a transposition, and it is
withdrawn. What the sweep shows — smaller than upstream's 2–6× and in the
same direction — is the unremarkable answer the first reading turned
into a puzzle.

### The refinement flags' scaling

The refinement flags are the row of the thread-scaling table that
changed, and the port is not why: where it now has 3.9× at 8 threads,
falling to 3.35 at 64, the entry previously recorded 8.00× and 33.9×.
That was worth attributing rather than overwriting, so it was measured
directly: the pre-M8 package, at its own TreeAMR pin and cell-centred,
was run beside the post-M8 one **in a single job on a single node**, and

| phase | pre-M8, cell | this, vertex |
|---|---|---|
| `refine_flags`, 1 → 16 threads | 2.378 → 0.664 s (3.58×) | 2.388 → 0.697 s (3.43×) |
| `initial_data`, 1 → 16 | 3.071 → 0.191 s (16.1×) | 3.069 → 0.193 s (15.9×) |
| `rhs`, 1 → 16 | 0.582 → 0.0474 s (12.3×) | 0.613 → 0.0533 s (11.5×) |

— so the old figure does not reproduce for the *old code* either, on this
machine today. Whatever changed is the machine or the Julia version, not
M8 and not the stagger. Recorded as a number that moved and is only half
explained, rather than quietly replaced.

## Running on a device

### The diagnostics move to `mesh_mapreduce`

`field_scales`, `blast_coverage` and `track_pulse`'s tracking measure
called `block_mapreduce` and combined its per-block vector here until
TreeAMR 0.1.5, and the part that needed the *tree* — which blocks are
refined, which are at the finest level — indexed that vector by block.
On one process that is the same answer, which is why the host-side
combine went unnoticed until TreeAMR's M7 (0.1.5, distributed meshes)
audited the downstreams and found that it would not stay so;
[CODE.md](CODE.md#what-an-application-has-to-do-that-the-mesh-does-not)
has why. Every replacement is exact, so the numbers did not move. The
fine count in `blast_coverage` used to reuse the hot count's per-block
vector, and is now a third pass.

`block_mapreduce` was the unexported `TreeAMR.block_partials` until
upstream exported it; see
[The one exception to "public API only"](#the-one-exception-to-public-api-only).

### The diagnostics move to `mesh_fold`

Until TreeAMR 0.2.6 a reduction saw one value at a time and nothing else,
so every number a diagnostic needed was a sweep of its own, and the
part that needed the tree entered as a 0/1 per-block `weight` that
scaled a block's value after the fact: `field_scales` was one
`mesh_mapreduce` per variable, `track_pulse`'s tracking measure two (the
whole peak, and the refined peak with `weight = level(key) > 0`), and
`blast_coverage` three (the peak, the hot count, and the fine count with
`weight = Int(level(key) == finest)`). The fine count's weight had to be
an `Int` with an integer `init` — TreeAMR's docstring asked for a
floating-point one, since a weight is usually a volume, and a `0.0`
would have put a `Float64` accumulator in a kernel Metal cannot run.

TreeAMR 0.2.6 (M15, 2026-10-22, designed with TreeGeneralizedHarmonic)
added folds over points, which hand the callback every selected variable
and a per-block tag, so on 2026-10-26 each diagnostic became one fold:
`blast_coverage` keeps a separate sweep for its peak, which the counts
need first, and the weights became `Bool` tags. Every value is a maximum
or an integer count, so nothing moved, and `test/threading_tests.jl`'s
bit-for-bit comparison against the serial loops passed unchanged. The
bound went to `"0.2.6"` with it ([The TreeAMR bound](#the-treeamr-bound)).

### M3 Pro timings before M8

The M3 Pro tables in
[CODE.md](CODE.md#what-it-buys-on-this-hardware-and-what-it-does-not)
are lower across the board than the ones recorded there before M8, on
both layouts and on both backends — the eight-thread host column most of
all (a `step` of 0.244 against 0.348). That is the machine and the Julia
version, not the port: the cell-centred column *is* the pre-M8
configuration, and it moved by the same amount.

## Driving a run from a script

### The viewers stopped watching through `observer`

Until 2026-11-06 the viewers contained no time loop of their own. They
called `wave_errors`, `track_pulse` and `track_blast` with an `observer`
callback that built each frame, on the argument that three
near-identical loops in `src/` were enough and a fourth in `bin/` would be
the one to drift out of step.

On 2026-11-06 Erik had the viewers rewritten in the form TreeGRRMHD's
coupled runs take — a script owns the loop and the packages supply the
pieces — so that they serve as good, simple examples of driving the
package, with the command line and other incidental complexity kept apart
from the run. The runs moved into `bin/visualize.jl` and
`bin/visualize2d.jl`, the command line into `bin/options.jl` and the
records and figures into `bin/figure1d.jl` and `bin/figure2d.jl`;
`chunk_count` and `chunk_bounds` became `public`, and `bin/Project.toml`
gained the two ODE packages. The drift is now a cost accepted rather than
avoided, and the drivers keep `observer` for the tests.

The runs did not change: each script's run was checked against its
driver's, bit for bit, at every frame. Only the τ panels moved, because
the record now draws the run's own τ. Through the observer, the 1D figure
had drawn τ against scales re-measured at every frame and across ghosts
left by the last RK stage, and the 2D figure against scales measured once
more after the initial adaptation — under `--frozen-scales` frozen there,
not where the run froze them. Of CI's eight figures, the three 1D pulse
renders and the cell-centred blast wave differ in their τ panels and
nowhere else; the other four are identical byte for byte. Two flags went:
`--dim=`, which accepted only 1, and the 2D viewer's `--n=`, which the
blast wave's exact solution rejects for anything but 1.

## In a web browser

The browser demo in `demo/wasm/` was made on 2027-01-01, out of
[TreeAMR.jl#86](https://github.com/eschnett/TreeAMR.jl/issues/86), which asked
whether TreeAMR could run as WebAssembly without PoCL. Erik asked for a proof of
concept with TreeAMR and TreeWave that draws the solution while it runs, and
chose this repository for it rather than TreeAMR, which does not depend on this
package.

- *Whisk, not WasmTarget.* WasmTarget refuses a program with calls it cannot
  resolve, and TreeAMR has such calls on purpose; Whisk compiles what a warm-up
  run reached. It builds on Linux x86-64 only, so the module was built on
  Symmetry and run in Chrome 159 on macOS.
- *A missing method stopped the first version* after 23 to 77 random pulses, in
  each of three browsers: on a mesh where every block was marked,
  `refine_flags` returned a vector of another element type than the warm-up had
  seen. With one element type and random pulses in the warm-up, 261 pulses in
  three browsers ran without a failure.

- *TreeAMR's internals.* The first version replaced two internal functions
  of TreeAMR 0.4.5, `launch_transfer!` and `check_fold`, which made calls
  that only a compiler can resolve at run time. TreeAMR 0.4.6, released the
  same day, has them fixed (eschnett/TreeAMR.jl#114), and the demo moved to
  it before it was merged.
- *Appearance.* It was drawn in a diverging map of its own at first; Erik
  asked for a light mode and for plasma.
- The version went from 0.2.0 to 0.2.1 with it (2027-01-01): no name of the
  package changes, and the TreeAMR bound rises within the `0.4` series.

## Tests

### Test tiers and budgets

On 2026-12-02 Erik put every Tree* repository on three nested test tiers
(`quick`, `gate`, `full`) and five runs with budgets; the rules are
TreeAMR's `TESTING.md`, and TreeAMR's `HISTORY.md` ("Development
environment and CI") has why. TreeWave was converted the same day as the
pilot for the other nine repositories, chosen as small but
representative: twelve test files, a pull-request CI of 11 to 17 minutes
in two Linux cells plus a viewer job of 6 to 8, a device backend switch,
and no MPI test. The suite had grown from 3–6 min in a CI cell on
2026-11-05 to 10m25 of tests in the one-thread Linux cell on 2026-12-02
(run 46790905942), mostly with the seven-patch ball and its reductions
(M20, M21).

What was built. `test/runtests.jl` includes TreeAMR's shared
`TreeTests`, from TreeAMR's GitHub `main` through `test/Project.toml`'s
`[sources]` until a release ships it, and lays a run out over processes
by a copy of TreeAMR's `test/test_groups.jl`, which the shared module
does not have. The files already ran on their own but for one import:
`threading_tests.jl` took `besselj0` from `runtests.jl`.
`ball_tests.jl`, 200 of the suite's 400 s on the laptop, was split in
three. `@tier_each`, a tier per iteration of a `for` testset, was added
locally (`test/helpers/tiers.jl`), since the shared `@tier` marks a whole
testset and the quick tier's rule, one instantiation a claim, is about
iterations here: `D = 1` and not 2, `Float32` and not `Float64` or
`Float32x2`, one reduced ball of seven. The thread-independence test's
second thread count became the budget's, two to four, where it had been
the machine's up to four. The quick CI job runs in two halves, as
TreeAMR's does; the viewer, macOS and coverage (moved to Linux) went to
the schedule, which became daily when `main` changed and weekly
regardless.

Measured on Symmetry (CODE.md, "Tests", has the table): the gate's CPU
node in 317 s bounds-checked and 111 s on four threads (job 623906), the
device tests on an H200 in 204 s (job 623907), the quick tier
bounds-checked on three cores in 198 s with placeholder weights (job
623908) and 195 s with the measured ones (job 623959; CI's halves 121
and 77 s). The weights balanced the three groups (94–117 s against
77–121 s) without shortening the slowest by much. On the laptop the
quick tier took 98 s, 116 s bounds-checked, and 107 s with the final
weights, and the device tests on Metal 80 s.

Tried and dropped: one quick CI job with the threading test after the
groups (195 s of tests on Symmetry where the two halves are 121 and 77 s
apart); the cell-centred studies at `D = 1` in the quick tier, since they
are the other centering of the vertex-centred claims and the cell-centred
code still runs there through `device_tests.jl` and `unified_tests.jl`.

The local copies went on 2026-12-04 (Erik's request that day), with
TreeAMR 0.3.4, the first release that ships the shared module, which by
then had all three: the layout over processes (`suite_plan`,
`run_suite` and their helpers, now taking the file list and the
runner's path), `@tier_each`, and the gate script, which works on the
repository it is called in. `test/test_groups.jl` kept the list of files,
`SPAWNING_CORES` and its own minimum weight for a group, 30 s, half the
shared default; `test/helpers/` went; and `ci/gate.sh` became the two
lines of TreeAMR's TESTING.md that run TreeAMR's script from the test
environment's TreeAMR.

The gate's first measurements, on 2026-12-02 with TreeAMR 0.3 (jobs
623906 and 623907), were 317 s bounds-checked at one thread, 111 s on
four threads and 204 s for `device_tests.jl` on CUDA. On 2026-12-15,
against TreeAMR 0.4.0 and KernelAbstractions 0.10's PoCL backend, they
were 289, 129 and 175 s.

## Measured results

### The blast wave's L2 rate

The blast wave's uniform-mesh L2 rate, 1.98 under
[Measured results](CODE.md#measured-results) in `CODE.md`, was recorded
there as 1.99 before: the same 1.985, rounded the other way.

## Dependencies and the Julia floor

### The Julia floor

Erik raised the floor to Julia 1.13 from 1.11 on 2026-10-16 across all
the Tree* packages: supporting the older versions slowed development and
was not useful at the moment. Nothing in the code was specific to 1.11;
the raise removed the second end of the CI matrix, and moved
`bin/benchmark.sbatch` from the cluster's `julia/1.11.2` module to
juliaup's 1.13. Before that, the floor followed `[sources]`, a 1.11 key.
It was 1.11 first while TreeAMR was unregistered: a clean checkout could
not resolve at all without a `[sources]` entry to locate TreeAMR —
`Manifest.toml` is not tracked, and `Project.toml` alone carries only a
UUID — which is also why CI was impossible before it. When TreeAMR was
registered the entry went and the floor dropped to the LTS, 1.10, and it
went back to 1.11 on 2026-09-25 across all the Tree* packages, so that
any of them could depend on an unregistered package through `[sources]`
without touching the floor again; 1.13 keeps that.

### The TreeAMR bound

The `[compat]` bound on TreeAMR ([CODE.md](CODE.md#file-layout)) was
`"0.1.0"` until the diagnostics moved to `mesh_mapreduce`, which 0.1.2
added, and `"0.1.2"` until TreeAMR 0.2.0, whose only break moved the
checkpoint functions out into the companion package TreeIOHDF5; nothing
here writes checkpoints, so the change was the bound alone. It was
`"0.2"` until 2026-10-26, when the diagnostics moved to the folds over
points that 0.2.6 added ([The diagnostics move to
`mesh_fold`](#the-diagnostics-move-to-mesh_fold)). The other floors
(SciMLBase, OrdinaryDiffEqLowOrderRK, SpecialFunctions, and MultiFloats
for the tests) were left where they were, since nothing newer from them
is used; the same update resolved SciMLBase 3.58.0,
OrdinaryDiffEqLowOrderRK 2.2.6, SpecialFunctions 2.9.1 and TreeAMR
0.2.6. KernelAbstractions stayed at 0.9.45: 0.10 was out, but every
TreeAMR release so far admits only `0.9.42-0.9` and `1`. It was
`"0.2.6"` until 2026-11-25, when TreeAMR 0.2.12 was registered with
the ghosts interpolated across a glue that the seven-patch ball (TreeAMR's
M20 step 5) needs; the `[sources]` path to TreeAMR's M20 checkout, which
the ball had used until then, went with it. It was `"0.3.1"` from
2026-11-30, when closed blocks (TreeAMR's M22) and M21 were registered
and both packages came from General, until 2026-12-01, when TreeAMR 0.3.3
added `isunified` and ended `adapt_to_initial_data!` with a fill ([Every
stored state unified](#every-stored-state-unified)). It was `"0.3.3"`
until 2026-12-04, when TreeAMR 0.3.4 shipped the shared test module the
suite includes, and the test environment's `[sources]` entry for
TreeAMR's GitHub `main`, there since the tiers ([Test tiers and
budgets](#test-tiers-and-budgets)), went with it. It was `"0.3.4"`
until 2026-12-15, when TreeAMR 0.4.0 moved to KernelAbstractions 0.10,
whose CPU backend (PoCL) compiles a kernel as device code; the
KernelAbstractions bound rose from `"0.9.42"` to `"0.10"` with it.
TreeAMR's API did not change, and a gate run against its branch failed
only where the annulus's Bessel mode, a call into libm's `jn` and `yn`,
was a `fill_by_coordinates!` callback; it moved to a host fill,
`fill_on_host!` ([CODE.md](CODE.md#callbacks-become-kernel-arguments)).
TreeMultiPatch, which bounded TreeAMR at `"0.3.3"`, raised its bound to
`"0.4"` in step, in its 0.1.5. The two came from their branches through
`[sources]` until both were registered; then both entries went, and
TreeMultiPatch, which had come from its GitHub `main` through
`[sources]` since 2026-11-25 although General had it from 0.1.1, took
an ordinary `[compat]` bound, `"0.1.5"`, like TreeAMR's. TreeAMR's was `"0.4"`
until 2027-01-01, when the browser demo ([In a web
browser](#in-a-web-browser)) came to need 0.4.6.

### From two branch pins to one bound

Before the single `[compat]` bound, the version lived in two `[sources]`
entries that had to be changed together: two `rev = "main"` pins, one in
the root `Project.toml` and one in `bin/Project.toml`, and the standing
hazard was updating the first and leaving the viewer resolving a branch
that no longer existed. Both are gone.

### Two CI tiers

On 2026-11-05 Erik moved all eight Tree* repositories to two CI tiers at
once; TreeAMR's `HISTORY.md` ("Development environment and CI") has the
measurements across them. A pull request runs the Linux cells only,
uninstrumented; a push to `main`, a weekly schedule and a manual dispatch
add the macOS cell and its coverage; Markdown and `docs/` changes and
tags run nothing. The suite itself took 3–6 min here, so the gain is the
skipped runs (24 of the last 33 commits on `main` touched only Markdown)
and the macOS slots the account shares across the repositories. The
change also found that the serial Linux cell had not run since the
matrix went to 1.13 alone (2026-10-16): with one version left, the
threaded `include` entry, against a matrix with no `threads` key, merged
into that cell instead of adding one, so CI ran macOS at one thread and
Linux at four only. `threads: [1]` is now a key, and the entry adds the cell.

### Precompiled code and mixed runners

On 2026-11-06 Erik noticed that the figure job spent 4–7 min
precompiling on every run, cache or no cache. The logs showed the cache
restoring (259 MB, from the previous run) and Julia then rebuilding 352
of the environment's 392 packages; the 40 that survived were the ones
that ship precompiled with Julia. The same happened, intermittently, to
the Linux test cells: in run 42248805669 the serial cell rebuilt 1
package after its cache hit and the threaded cell rebuilt all 111, within
minutes and with the same packages. The
explanation that fits is that GitHub's `ubuntu-latest` runners have
different x86 CPUs, Julia built precompiled code for `native` because
`JULIA_CPU_TARGET` was unset, and the cache key names no CPU, so a cache
saved on one CPU model was refused on another. Both Linux jobs now set
`JULIA_CPU_TARGET=x86-64-v3` and print the runner's CPU, which was not
logged before, so the explanation is not yet confirmed. The official
x86_64 builds' list of targets (`generic;sandybridge,…;haswell,…;
x86-64-v4,…`) was considered first and dropped: it compiles every
package once per entry, for AVX-512 code that CI's timings do not need.

The first run on the pull request (42274671921) rebuilt nothing: it
restored the `native` caches saved by `main` and kept them, on both of
the CPU models it got (AMD EPYC 9V74 and 7763). So Julia does not refuse
a cached file for having been built for a different target, only for
needing instructions the CPU running it lacks, and the old caches would
have gone on being restored, then refused on a different CPU model.
Since then the target is part of the cache key. The same logs also
showed the macOS cell rebuilding all 111 packages after a cache hit
(run 42271594359), with the same Julia and the same package versions.
GitHub documents every arm64 macOS label as an Apple M1, so that rebuild
looked as if it might have another cause; macOS was given `apple-m1`
anyway, as the oldest Apple Silicon a cache could be loaded on. It turned
out to be the same cause (below). Checked locally on an M3 Pro
with Julia 1.13.3: an invalid `JULIA_CPU_TARGET` fails precompilation
outright, and a package built for `apple-m1` is loaded again, without
rebuilding, under `apple-m1`, `apple-m4` and `native` alike, which is
the same leniency the pull request's first run showed on Linux.

Run 42276620551 confirmed it on Linux. Its first attempt found no cache
under the new key and rebuilt everything, on AMD EPYC 9V74 (viewer and
threaded cell) and 9V45 (serial cell). The re-run restored those caches
on an Intel Xeon Platinum 8573C (viewer), a 9V74 and a 9V45, and rebuilt
nothing: the viewer's instantiate step took 7 s against 328 s, and the
viewer job 5 m 29 in all.

On `main`, after the merge, run 42282036280 confirmed it on both systems.
Its first attempt found no cache, since `main` cannot read a pull
request's caches, and rebuilt everything; its macOS cell, now printing
its CPU, was an Apple M1 (Virtual). The re-run restored those caches and
rebuilt nothing, on an Intel Xeon Platinum 8573C (viewer), AMD EPYC 9V74
and 9V45, and, on macOS, an **Apple M2 Pro (Virtual)**. So GitHub's
macOS runners are not all M1, whatever its documentation says, and a
`native` cache built on one kind would be refused by the other, the
likely explanation of the rebuild in run 42271594359, whose CPU was not
logged.

Two smaller things turned up in the same logs. A push to `main` on
2026-11-06 found no cache at all, because the last `main` caches dated
from 2026-10-26 and GitHub evicts a cache unused for seven days; the
weekly schedule added the day before should keep them alive, with no
margin, since the schedule's period equals the eviction window. And even
on a cache that was accepted, Makie rebuilt (~190 s) whenever a
dependency such as `ChainRulesCore` had a new release, since `bin/`'s
`Manifest.toml` is not committed and CI resolves against the current
registry.
