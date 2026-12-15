"""
    TreeWave

The scalar wave equation in 2nd-order form, as a sample application for
[TreeAMR](https://github.com/eschnett/TreeAMR.jl):

    ∂ₜu = v
    ∂ₜv = ∇²u                    (wave speed c = 1)

TreeAMR supplies the mesh and its operations and deliberately contains no
physics, so this package is where the physics lives — and where the
`scatter!` → `fill_ghosts!` → `map_blocks!` right-hand-side pattern,
the operator-order requirement, and the regrid-and-restart loop are shown
end to end.

Three initial conditions are provided, each measuring something the
others cannot: a standing sine mode (an exact solution, so convergence
order can be measured) in `sinewave.jl`; a travelling super-Gaussian pulse
(a localized feature, so a moving refined region can be exercised) in
`supergaussian.jl`; and a radial blast wave (a feature that loses
amplitude as it spreads, so the refinement criterion's fixed noise floor
is put under real strain) in `blast.jl`. The refinement criterion that
drives the adaptive runs is in `refinement.jl`.

Every driver takes the floating-point type it computes in, the
KernelAbstractions backend it runs on, and the centering its values sit
at, so the same study runs at `Float32` on a GPU as at `Float64` on the
host, and vertex-centred as cell-centred. The default is vertex — the
natural layout for a wave equation, and the one where restriction across
a coarse-fine interface is exact injection — with the cell-centred study
kept beside it as the comparison. See "Precision", "Running on a device"
and "Centerings" in `CODE.md`.

See `CODE.md` in the package root for the design document, and `bin/` for
a CairoMakie viewer.
"""
module TreeWave

using TreeAMR

using KernelAbstractions: @kernel, @index, @Const, Backend, CPU, get_backend,
                          allocate, supports_float64, synchronize
using OrdinaryDiffEqLowOrderRK: RK4
using SciMLBase: ODEProblem, solve
using SpecialFunctions: besselj0, besselj, bessely
using TreeAMR: chart_map
using TreeMultiPatch: PolarAnnulus, SevenPatchBall, layout_forest, layout_patches,
                      patch_frame, logical_speed, volume_element, radial_dimension
using Random: Xoshiro

# Devices
export hostcopy, fill_on_host!

# Evolution system
export WaveProblem, wave_rhs!, initial_state, convergence_rate

# Initial condition: standing sine mode
export wave_omega, wave_exact, wave_forest, wave_errors

# Initial condition: travelling super-Gaussian pulse
export supergaussian, dsupergaussian, pulse_exact, track_pulse, uniform_pulse

# Initial condition: radial blast wave
export blast_initial, blast_reference, blast_radial_table, blast_exact,
       blast_coverage, track_blast, uniform_blast

# The wave equation on a forest of patches, and the annulus
export PatchWaveProblem, patch_timestep, fill_stored!
export annulus_wavenumber, annulus_exact, annulus_forest, annulus_errors
export PlaneWave, PlaneWaveHook, SymmetricWave, ball_symmetric_difference, ball_exact, ball_problem, ball_errors, ball_energies,
       ball_asymmetry, patch_energy, patch_volume, patch_quadrature, owned_points

# Refinement criterion
export lohner, field_scales, cell_indicator, refine_mark, refine_flags,
       firing_flags, refinement_buffer

# Thread-scaling measurement
export benchmark_phases, benchmark_driver

# The regrid cadence, for a script that owns its loop (the viewers in
# `bin/`); public rather than exported, so they are called qualified.
public chunk_count, chunk_bounds

include("precision.jl")
include("device.jl")
include("evolution.jl")
include("refinement.jl")
include("sinewave.jl")
include("supergaussian.jl")
include("blast.jl")
include("benchmark.jl")
include("patches.jl")
include("annulus.jl")
include("ball.jl")

end
