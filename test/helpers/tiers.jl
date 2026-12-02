# A tier per iteration of a `for` testset: the quick tier keeps every
# claim at its cheapest instantiation (one dimension, one centering, one
# float type) and leaves the others to the gate (TESTING.md, "Assigning a
# test to a tier"), and here the instantiations are the iterations of one
# testset. TreeAMR's `@tier` marks a whole testset, and in a tier that
# leaves it out does not run its loop, so it cannot say "D = 1 here, D = 2
# in the gate". This is the local stand-in until the shared module can
# (CODE.md, "Tests").

"""
    @tier_each tier @testset "name \$x" for x in xs … end

The `for` testset with `tier`, an expression of the loop variables,
evaluated for each iteration: an iteration whose tier this run holds
runs, and one it does not is a testset of the same name holding one
skipped test, listed by `report_left_out` with its name interpolated, as
`@tier` does for a whole testset.
"""
macro tier_each(tier, ex)
    ex isa Expr && ex.head === :macrocall && ex.args[1] === Symbol("@testset") &&
        ex.args[end] isa Expr && ex.args[end].head === :for ||
        error("@tier_each marks a `for` testset: " *
              "`@tier_each (D == 1 ? :quick : :gate) @testset \"name \$D\" for D in (1, 2) … end`")
    name = nothing
    for arg in ex.args[2:(end - 1)]
        if arg isa String || (arg isa Expr && arg.head === :string)
            name = arg
            break
        end
    end
    name === nothing && error("@tier_each needs a testset whose name is written as a string")
    loop = ex.args[end]
    body = loop.args[2]
    t = gensym("tier")
    skip = Expr(:macrocall, GlobalRef(Test, Symbol("@test_skip")), __source__,
                "left out of this tier")
    loop.args[2] = quote
        $t = $tier
        if $(GlobalRef(TreeTests, :tier_runs))($t)
            $body
        else
            $(GlobalRef(TreeTests, :left_out!))($name, $t)
            $skip
        end
    end
    return esc(ex)
end
