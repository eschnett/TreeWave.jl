# The wave equation on the seven-patch ball reduced by a symmetry
# (TreeAMR's M21, step 6): mirror faces and turned seams, each reduced
# ball's run against its full ball's, and its energy. Split from
# `ball_tests.jl`, which has the full ball, so that no file holds the
# gate's run up on its own; the reductions refined about the origin are
# `ball_refined_tests.jl`. See "The seven-patch ball" in `CODE.md`.

# One reduction in the quick tier, the smallest with a turned seam beside
# the mirrors; the other six in the gate's (CODE.md, "Tests").
@tier_each (sym === :quarter_bitant ? :quick : :gate) @testset "Each reduced ball's run is the full ball's, restricted: $sym" for
        sym in (:bitant, :quadrant, :octant, :quarter, :half, :quarter_bitant, :half_bitant)
    # TreeAMR's M21 on the wave equation: the plane wave summed over the
    # symmetry's images, run on the reduced ball (mirror faces, turned
    # seams, ghosts folded across both beside the kinked glues) and on its
    # full ball, which takes the tie rule the symmetry keeps. A mirrored or
    # turned copy with the wrong sign or axes, a fold to the wrong image, or
    # a seam plane evolved with another stencil than the full ball's
    # interior one, shows as the scheme's error and grows; measured 5e-15
    # to 6e-15 of the scale over t = 2.
    r = ball_symmetric_difference(; N=8, symmetry=sym, tend=2)
    @test r.difference < 2e-14 * r.scale
end

@tier_each (sym === :quarter_bitant ? :quick : :gate) @testset "A reduced ball's energy stays bounded too: $sym" for
        sym in (:octant, :quarter_bitant)
    # As on the full ball, random data on the closed reduced ball, now with
    # mirror faces and a turned seam beside the cube's corners (TreeAMR's
    # M21). A seam plane evolved with the wrong stencil, or a mirrored or
    # turned ghost of the wrong sign, feeds the corners' instability. The
    # two smallest reductions, one with mirrors only and one with the
    # turn; measured, every reduction's energy falls at every sample, to
    # about 1e-4 of its start by t = 40.
    ts, Es = ball_energies(; N=8, tend=40, every=10, roots=(2, 1), symmetry=sym)
    @test all(<=(Es[1]), Es)
    @test all(i -> Es[i + 1] <= Es[i], 2:length(Es) - 1)
end
