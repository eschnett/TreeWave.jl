# The seven-patch ball reduced by a symmetry and refined once about the
# origin (TreeAMR's M21, step 6), against its full ball. Split from
# `ball_tests.jl`: each of the two is a 3D evolution of three levels, the
# longest runs of the suite, and the gate tier's only (CODE.md, "Tests").
# See "The seven-patch ball" in `CODE.md`.

@testset "A reduced ball refined about the origin is the full ball's, restricted: $sym" for
        sym in (:octant, :quarter)
    # The same, with the cube refined once about the origin, coarse-fine
    # faces across the mirror planes and the turn's seams and along its
    # axis. On half-open blocks a vertex-like set's coarse-fine faces were
    # asymmetric, the high face's fine points prolonged, and the reduced
    # ball differed by 2.5e-5 to 8.4e-5 of the scale; on closed blocks the
    # fine block is the authority on both faces alike. Measured, all seven
    # reductions within 2.2e-14 to 3.1e-14 of the scale over t = 2.
    r = ball_symmetric_difference(; N=8, symmetry=sym, tend=2, roots=(4, 2), refine=1/2)
    @test r.difference < 1e-13 * r.scale
end
