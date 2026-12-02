# The evolution system: the right-hand side of the wave equation in
# 2nd-order form, and the container the integrator carries for it.
#
#     ∂ₜu = v
#     ∂ₜv = ∇²u                    (wave speed c = 1)
#
# Variable 1 is `u`, variable 2 is `v`. The Laplacian is the standard
# 2nd-order centered 3-point stencil per dimension, so the RHS needs only
# a one-cell stencil — but see "Operator order" in `CODE.md` for why the
# ghost width is nonetheless 1 (vertex-centred) or 2 (cell-centred) on a
# refined mesh.
#
# Nothing here knows the centering. The kernel reads its own point and
# its two neighbours a spacing away, which is the same stencil wherever
# those points sit, so `wave_rhs_kernel!` takes no `Val(C)` — the whole
# of the staggered port, in this file, is that `G` is a tuple.

@kernel function wave_rhs_kernel!(du, @Const(work), @Const(spacings),
                                  ::Val{D}, ::Val{G}) where {D,G}
    I = @index(Global, NTuple)                 # (i1..iD, block)
    b = I[D + 1]
    inner = ntuple(d -> I[d], Val(D))          # state-layout index
    c = ntuple(d -> I[d] + G[d], Val(D))       # working-array index

    # `@inbounds` below is an assertion, not a hope: `map_blocks!` runs the
    # global index over the owned range and nothing else, and the stencil
    # reaches one point past `c`, which is what `G >= 1` guarantees is
    # there. It is worth the noise because the checks were not a constant
    # factor per load — they kept this stencil from vectorizing at all —
    # and it stays honest because CI runs the suite with
    # `--check-bounds=yes`, which overrides every `@inbounds` here and
    # re-checks each index. See "What bounds checking costs" in `CODE.md`.
    @inbounds u0 = work[c..., 1, b]
    laplacian = zero(eltype(du))
    @inbounds for d in 1:D
        up = Base.setindex(c, c[d] + 1, d)
        um = Base.setindex(c, c[d] - 1, d)
        laplacian += work[up..., 1, b] - 2 * u0 + work[um..., 1, b]
    end
    @inbounds h = spacings[b]

    @inbounds du[inner..., 1, b] = work[c..., 2, b]
    @inbounds du[inner..., 2, b] = laplacian / (h * h)
end

"""
Everything the right-hand side needs, built once. The application writes
`f!` itself and calls scatter -> fill_ghosts -> map_blocks explicitly.

The spacings are the one thing the kernel reads that the mesh does not
hand it, so they are also the one thing this application has to place
itself: they follow the field set onto its backend. Nothing in the kernel
above changes for a device — that is the whole point of writing the RHS
as a kernel in the first place — but a host `Vector` of spacings would
be the wrong memory, and `V` is a type parameter rather than
`Vector{T}` so that it can be the right one.

`G` is an `NTuple{D,Int}` from TreeAMR's M8 on, because the ghost width
belongs to the field set and is one width per dimension. It is read from
`fs`, never from the forest, which no longer carries it.
"""
struct WaveProblem{T,D,G,F,S,V}
    fs::F
    schedule::S
    spacings::V                  # per block, wherever the kernel runs
    valD::Val{D}
    valG::Val{G}
end

# D and G are carried as Val parameters so the kernel specializes on
# them once, rather than rebuilding them at every RHS evaluation.
function WaveProblem(fs::FieldSet{T,D}, schedule) where {T,D}
    G = fs.G
    spacings = to_backend(get_backend(fs.work), block_spacings(fs.forest, T))
    return WaveProblem{T,D,G,typeof(fs),typeof(schedule),typeof(spacings)}(
        fs, schedule, spacings, Val(D), Val(G))
end

# The last line keeps the rule that every stored state is unified
# (TreeAMR's, 2026-12-01; "The right-hand-side contract" in `CODE.md`):
# the kernel writes every copy of a shared point from its own block's
# stencil, and `unify!` gives the secondaries of `du` their primary's
# value, so a state that starts unified stays so bit for bit under an
# explicit Runge–Kutta step. On a cell-centred set it does nothing.
function wave_rhs!(du, u, p, t)
    scatter!(p.fs, u)
    fill_ghosts!(p.fs, p.schedule)
    map_blocks!(wave_rhs_kernel!, p.fs, statearray(du, p.fs), p.fs.work,
                p.spacings, p.valD, p.valG)
    unify!(du, p.fs, p.schedule)
    return nothing
end

"""
    initial_state(fs, schedule)

The state vector of `fs`'s owned points, unified: `gather!` and then
TreeAMR's `unify!`, for initial data, which `fill_by_coordinates!` writes
from each copy's own position. Every state is unified at all times
(TreeAMR's rule, 2026-12-01), and data written from positions need not
be: a point's copies across a periodic wrap are at different positions,
and data that is not periodic to the last bit disagrees there.
"""
function initial_state(fs, schedule)
    u = statevector(fs)
    gather!(u, fs)
    return unify!(u, fs, schedule)
end

"""Least-squares convergence rate of `errs` against spacings `hs`."""
function convergence_rate(hs, errs)
    x = log.(hs)
    y = log.(errs)
    n = length(x)
    x̄, ȳ = sum(x) / n, sum(y) / n
    return sum((x .- x̄) .* (y .- ȳ)) / sum((x .- x̄) .^ 2)
end
