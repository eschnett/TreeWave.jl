# Every stored state is unified at all times (TreeAMR's rule, Erik's
# decision of 2026-12-01): every copy of a shared point holds the value
# the fill would give it. Each right-hand side ends with `unify!(du)` and
# every other writer unifies after it writes, and nothing else in the
# suite would notice one that did not: a right-hand side reads only the
# filled working array, which the fill unifies on every call, so a
# stale copy changes no error a driver measures until something reads
# the state itself. See "The right-hand-side contract" in `CODE.md`.

using OrdinaryDiffEqLowOrderRK: RK4
using SciMLBase: ODEProblem, solve
using TreeMultiPatch: PolarAnnulus, SevenPatchBall, layout_forest, radial_dimension

# Every step of a fixed-step RK4 run of `p` from the unified `u0`.
function rk4_states(rhs!, u0, p, tend, nsteps)
    sol = solve(ODEProblem(rhs!, u0, (zero(tend), tend), p), RK4();
                dt=tend / nsteps, adaptive=false)
    return sol.u
end

# `wave_rhs!` without its last line: the control, whose copies drift.
function rhs_without_unify!(du, u, p::WaveProblem, t)
    scatter!(p.fs, u)
    fill_ghosts!(p.fs, p.schedule)
    map_blocks!(TreeWave.wave_rhs_kernel!, p.fs, statearray(du, p.fs), p.fs.work,
                p.spacings, p.valD, p.valG)
    return nothing
end

# `D = 1` in the quick tier, `D = 2` in the gate's (CODE.md, "Tests").
@tier_each (D == 1 ? :quick : :gate) @testset "The state stays unified at every step on a refined periodic box: D=$D" for
        D in (1, 2)
    # Coarse-fine faces, same-level faces and the periodic wrap, where
    # data written from positions disagrees in the last bit. A copy at a
    # coarse-fine face drifts by the coarse grid's truncation error if
    # `du` is not unified; the control shows that the check sees it.
    forest = wave_forest(Val(D), 8)
    fs = FieldSet(forest, 2; G=1, centering=vertexcentered(D))
    p = WaveProblem(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4)))
    fill_by_coordinates!(wave_exact(D, 1.0, 1, 0.0), fs)
    u0 = initial_state(fs, p.schedule)
    @test isunified(u0, fs, p.schedule)
    us = rk4_states(wave_rhs!, u0, p, 0.25, 16)
    @test all(u -> isunified(u, fs, p.schedule), us)
    control = rk4_states(rhs_without_unify!, u0, p, 0.25, 16)
    @test !isunified(control[end], fs, p.schedule)
    # The unified run is the control's, settled at the end, to rounding.
    @test maximum(abs, us[end] .- unify!(copy(control[end]), fs, p.schedule)) < 1e-14
end

@testset "Initial data across a periodic wrap is unified by initial_state" begin
    # The copies of a point at `x = 0` and at `x = L` are written from two
    # positions; for data that is not periodic to the last bit they differ,
    # and `gather!` alone keeps both.
    forest = wave_forest(Val(1), 8)
    fs = FieldSet(forest, 2; G=1, centering=vertexcentered(1))
    schedule = GhostSchedule(fs, Operators(prolongation=4, restriction=4))
    fill_by_coordinates!(AllVariables(x -> (x[1], x[1])), fs)
    u = statevector(fs)
    gather!(u, fs)
    @test !isunified(u, fs, schedule)
    @test isunified(initial_state(fs, schedule), fs, schedule)
end

@testset "A cell-centred state is unified trivially" begin
    # No point is shared, so `unify!` does nothing and the right-hand
    # side may end with it whatever the centering.
    forest = wave_forest(Val(1), 8)
    fs = FieldSet(forest, 2; G=2, centering=cellcentered(1))
    p = WaveProblem(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4)))
    fill_by_coordinates!(wave_exact(1, 1.0, 1, 0.0), fs)
    u0 = initial_state(fs, p.schedule)
    us = rk4_states(wave_rhs!, u0, p, 0.25, 8)
    @test all(u -> isunified(u, fs, p.schedule), us)
end

@testset "A regridding run's state is unified at every chunk" begin
    # `regrid!` holds no schedule for the new mesh, so the state gathered
    # after it is the transfer's until a fill unifies it, and without that
    # fill the next chunk's copies stay apart. `adapt_to_initial_data!`
    # ends with one (TreeAMR 0.3.3), which the first sample checks.
    ok = Bool[]
    ops = Operators(prolongation=4, restriction=4)
    observer(fs, t, u) = push!(ok, isunified(u, fs, GhostSchedule(fs, ops)))
    r = track_pulse(Val(1); roots=8, N=8, σ=0.08, chunk=0.02, t_end=0.2,
                    ops=ops, observer=observer)
    @test length(ok) == 11
    @test all(ok)
end

@testset "The state stays unified at every step on the annulus" begin
    # Four patches glued by the identity, and reflecting walls.
    layout = PolarAnnulus(1.0, 2.0, (2, 1))
    forest = annulus_forest(layout; N=8)
    fs = FieldSet(forest, 2; G=1, centering=vertexcentered(2),
                  parity=TreeWave.ANNULUS_PARITY)
    p = PatchWaveProblem(fs, GhostSchedule(fs, Operators(prolongation=4, restriction=4)),
                         layout; dissipation=0)
    k = annulus_wavenumber(1, 1, 1.0, 2.0)
    fill_by_coordinates!(annulus_exact(layout, 1, k, 0), fs)
    u0 = initial_state(fs, p.schedule)
    us = rk4_states(wave_rhs!, u0, p, 0.25, 8)
    @test all(u -> isunified(u, fs, p.schedule), us)
end

@testset "The prescribed wall is the points on the ball's outer sphere" begin
    # `PatchWaveProblem` finds the wall as the points a fill with the hook
    # writes; on the seven-patch ball that is the top radial plane of every
    # shell, every copy of it, and nothing else.
    wave = PlaneWave((1.1, -0.7, 0.5), 0.3)
    N = 8
    p, layout = ball_problem(; N=N, boundary=l -> PlaneWaveHook(l, wave))
    mask = statearray(p.walls.mask, p.fs)
    @test all(x -> x == 0 || x == 1, mask)
    expected = true
    TreeWave.each_point(p.fs) do b, i, q, I
        k = q >= 2 ? radial_dimension(layout, q) : 0
        onwall = k != 0 && I[k] == TreeWave.patch_points(layout, q, N)[k]
        expected &= all(==(onwall), mask[i..., :, b])
    end
    @test expected
    @test any(!iszero, mask)
end

@testset "The ball's state stays unified at every step, its wall the hook's" begin
    # Interpolated glues, whose copies become their mean, and the
    # prescribed outer sphere: `du` there is the hook's rate, so the state
    # follows the hook to the time integration's error, and its copies
    # across a glue, whose positions differ in the last bit, stay one
    # number. Without the rate the wall drifts by the scheme's error.
    wave = PlaneWave((1.1, -0.7, 0.5), 0.3)
    p, layout = ball_problem(; N=8, boundary=l -> PlaneWaveHook(l, wave))
    u0 = TreeWave.settled_state(p, TreeWave.filled_state(ball_exact(layout, wave, 0.0),
                                                        p.fs), 0.0)
    @test isunified(u0, p.fs, p.schedule)
    tend = 0.25
    us = rk4_states(wave_rhs!, u0, p, tend, 8)
    @test all(u -> isunified(u, p.fs, p.schedule), us)
    exact = TreeWave.filled_state(ball_exact(layout, wave, tend), p.fs)
    onwall = p.walls.mask .== 1
    # The rate depends on `t` alone there, so RK4 is Simpson's rule:
    # measured 6.1e-10 at `dt = 1/32`, against the scheme's 1e-3 inside.
    @test maximum(abs, (us[end] .- exact)[onwall]) < 2e-9
end

# The unrefined reduction in the quick tier, the refined one in the gate's.
@tier_each (sym === :quarter_bitant ? :quick : :gate) @testset "A reduced ball's state stays unified at every step: $sym" for
        (sym, kw) in ((:quarter_bitant, (; roots=(2, 1))),
                      (:octant, (; roots=(4, 2), refine=1 / 2)))
    # Mirror planes, a turned seam and, refined, coarse-fine faces across
    # both, on the closed ball.
    p, _ = ball_problem(; N=8, boundary=_ -> TreeWave.zero_hook, symmetry=sym, kw...)
    u = statevector(p.fs)
    u .= 2 .* rand(TreeWave.Xoshiro(1), length(u)) .- 1
    u0 = TreeWave.settled_state(p, u, 0.0)
    us = rk4_states(wave_rhs!, u0, p, 0.25, 8)
    @test all(u -> isunified(u, p.fs, p.schedule), us)
    # The sphere stays the hook's zero, bit for bit: its rate is zero.
    @test all(iszero, us[end][p.walls.mask .== 1])
end

@testset "A prescribed wall needs its rate, and only a prescribed wall has one" begin
    layout = SevenPatchBall(1.0, 3.0, (1, 1))
    forest = layout_forest(layout; N=8)
    fs = FieldSet(forest, 2; G=2, centering=vertexcentered(3), glue=:interpolate)
    schedule = GhostSchedule(fs, Operators(prolongation=4, restriction=4, glue=4);
                             atlas=layout)
    @test_throws "needs `wall_rate`" PatchWaveProblem(
        fs, schedule, layout; dissipation=0.5, boundary=TreeWave.zero_hook)
    @test_throws "for a hook with wall = :prescribed" PatchWaveProblem(
        fs, schedule, layout; dissipation=0.5, boundary=nothing,
        wall_rate=TreeWave.hook_rate(TreeWave.zero_hook))
end
