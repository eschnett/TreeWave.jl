# TreeWave on an adaptive TreeAMR mesh, as a program for a web page.
#
# The equation, its right-hand side, the initial pulse and the refinement
# criterion are TreeWave's; the mesh, the ghost exchange and the regridding are
# TreeAMR's. This file owns the loop, as TreeWave's viewers do: it advances a
# few steps when the page asks, regrids on TreeWave's cadence, and leaves a
# picture of the solution and the list of blocks in memory for the page to read.
using TreeAMR
using TreeWave
include("hostkernels.jl")

const N = 8                       # cells along a block's edge
const G = 2
const CFL = 0.25
const OPS = Operators(prolongation=4, restriction=4)

mutable struct Sim{F<:FieldSet,S,P}
    fs::F
    schedule::S
    problem::P
    u::Vector{Float64}
    k1::Vector{Float64}
    k2::Vector{Float64}
    k3::Vector{Float64}
    k4::Vector{Float64}
    tmp::Vector{Float64}
    cap::Int                      # the finest level allowed
    chunk::Float64                # time between regrids
    buffer::Int
    t::Float64
    tregrid::Float64              # the next regrid
    steps::Int
    regrids::Int
end

newset(forest) = FieldSet(forest, 2; G=G, centering=vertexcentered(2))

# Regrid whenever a wave has crossed six cells of the finest level, which with
# TreeWave's margin of one more stays within one block.
regrid_interval(forest, cap) = (N - 2) * spacing(forest, cap)

# TreeWave's criterion. Its noise floor `ε` and its lower threshold are raised a
# little over its defaults, so that the faint wake behind the ring is let go.
#
# This is TreeWave's `refine_flags`, with one element type for the vector
# whatever the verdicts are. `refine_flags` narrows the type to the values it
# finds, so that a mesh on which every block is marked gives another type than
# one where some are not, and with it methods that a module built without having
# seen that case does not contain.
const Mark = Union{RegridFlag,Tuple{RegridFlag,NTuple{2,UnitRange{Int}}}}
function flags(fs, cap)
    scales = field_scales(fs)
    marks = Vector{Mark}(undef, nblocks(fs))
    for b in 1:nblocks(fs)
        marks[b] = refine_mark(fs, b, blockkey(fs, b); scales=scales,
                               refine_tol=0.3, coarsen_tol=0.1,
                               maxlevel_cap=cap, ε=0.02)
    end
    return marks
end

function Sim(roots::Int, cap::Int, x::Float64, y::Float64, width::Float64)
    forest = Forest((roots, roots); N=N, periodic=(true, true),
                    extents=((0.0, 1.0), (0.0, 1.0)))
    fs = newset(forest)
    initial = blast_initial(2, 1.0, (x, y), width)
    chunk = regrid_interval(forest, cap)
    buffer = refinement_buffer(forest, cap, chunk)
    fill_by_coordinates!(initial, fs)
    schedule, _, _ = adapt_to_initial_data!(fs, OPS; initial=initial,
                                            flags=f -> flags(f, cap), buffer=buffer,
                                            maxpasses=8)
    u = initial_state(fs, schedule)
    work() = similar(u)
    return Sim(fs, schedule, WaveProblem(fs, schedule), u,
               work(), work(), work(), work(), work(),
               cap, chunk, buffer, 0.0, chunk, 0, 0)
end

# After the mesh changed: a schedule and a right-hand side for the new one, and
# the state read back from the transferred field set.
function rebuild!(s::Sim)
    s.schedule = GhostSchedule(s.fs, OPS)
    fill_ghosts!(s.fs, s.schedule)
    s.problem = WaveProblem(s.fs, s.schedule)
    s.u = initial_state(s.fs, s.schedule)
    for name in (:k1, :k2, :k3, :k4, :tmp)
        resize!(getfield(s, name)::Vector{Float64}, length(s.u))
    end
    return s
end

function rk4_step!(s::Sim, dt)
    (; u, k1, k2, k3, k4, tmp, problem, t) = s
    wave_rhs!(k1, u, problem, t)
    @. tmp = u + dt / 2 * k1
    wave_rhs!(k2, tmp, problem, t + dt / 2)
    @. tmp = u + dt / 2 * k2
    wave_rhs!(k3, tmp, problem, t + dt / 2)
    @. tmp = u + dt * k3
    wave_rhs!(k4, tmp, problem, t + dt)
    @. u += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    s.t += dt
    s.steps += 1
    return s
end

function sync!(s::Sim)
    scatter!(s.fs, s.u)
    fill_ghosts!(s.fs, s.schedule)
    return s
end

function adapt!(s::Sim)
    sync!(s)
    regrid!(s.fs.forest, s.fs => s.schedule; flags=flags(s.fs, s.cap),
            buffer=s.buffer) && rebuild!(s)
    s.regrids += 1
    s.tregrid = s.t + s.chunk
    return s
end

function advance!(s::Sim, nsteps::Int)
    for _ in 1:nsteps
        rk4_step!(s, CFL * minimum_spacing(s.fs.forest))
        s.t >= s.tregrid && adapt!(s)
    end
    return s
end

# Drop another pulse into the running solution. The mesh is refined for the sum
# first, one level a pass, and the pulse is then sampled on the final mesh, not
# interpolated from a coarse one.
function add_pulse!(s::Sim, x::Float64, y::Float64, width::Float64,
                    amplitude::Float64)
    pulse = blast_initial(2, 1.0, (x, y), width)
    forest = s.fs.forest
    sync!(s)
    for _ in 1:(s.cap + 1)
        total = newset(forest)
        fill_by_coordinates!(pulse, total)
        total.work .= s.fs.work .+ amplitude .* total.work
        fill_ghosts!(total, s.schedule)
        regrid!(forest, s.fs => s.schedule; flags=flags(total, s.cap),
                buffer=s.buffer) || break
        rebuild!(s)
        sync!(s)
    end
    extra = newset(forest)
    fill_by_coordinates!(pulse, extra)
    s.u .+= amplitude .* initial_state(extra, s.schedule)
    s.tregrid = s.t + s.chunk
    return s
end

# What the page reads: `W × W` values of u, bilinear between a block's nodes,
# row 1 at the bottom; and four numbers a block, its lower corner, its edge
# length and its level.
const RASTER = Float32[]
const BLOCKS = Float32[]
const POINTS = Float64[]
const INFO = zeros(Float64, 8)

function render!(s::Sim, W::Int)
    scatter!(s.fs, s.u)
    fs, forest = s.fs, s.fs.forest
    resize!(RASTER, W * W)
    resize!(BLOCKS, 4 * nblocks(fs))
    work = fs.work
    peak = 0.0
    for b in 1:nblocks(fs)
        key = blockkey(fs, b)
        (x0, x1), (y0, y1) = block_extent(forest, key)
        h = (x1 - x0) / N
        BLOCKS[4b - 3], BLOCKS[4b - 2] = x0, y0
        BLOCKS[4b - 1], BLOCKS[4b] = x1 - x0, level(key)
        # the pixels whose centres lie in this block
        i0, i1 = ceil(Int, x0 * W + 0.5), min(W, ceil(Int, x1 * W - 0.5))
        j0, j1 = ceil(Int, y0 * W + 0.5), min(W, ceil(Int, y1 * W - 0.5))
        @inbounds for j in j0:j1
            sy = ((j - 0.5) / W - y0) / h
            cy = clamp(floor(Int, sy), 0, N - 1)
            fy = sy - cy
            for i in i0:i1
                sx = ((i - 0.5) / W - x0) / h
                cx = clamp(floor(Int, sx), 0, N - 1)
                fx = sx - cx
                a, c = G + 1 + cx, G + 1 + cy
                lower = (1 - fx) * work[a, c, 1, b] + fx * work[a+1, c, 1, b]
                upper = (1 - fx) * work[a, c+1, 1, b] + fx * work[a+1, c+1, 1, b]
                v = (1 - fy) * lower + fy * upper
                RASTER[(j - 1) * W + i] = v
                peak = max(peak, abs(v))
            end
        end
    end
    INFO[1] = s.t
    INFO[2] = s.steps
    INFO[3] = nblocks(fs)
    INFO[4] = nblocks(fs) * N^2
    INFO[5] = maxlevel(forest)
    INFO[6] = peak
    INFO[7] = s.regrids
    INFO[8] = CFL * minimum_spacing(forest)
    return nblocks(fs)
end

# Every stored point, for a file: x, y, level, u, ∂ₜu.
function export_points!(s::Sim)
    scatter!(s.fs, s.u)
    fs, forest = s.fs, s.fs.forest
    empty!(POINTS)
    for b in 1:nblocks(fs)
        key = blockkey(fs, b)
        (x0, x1), (y0, _) = block_extent(forest, key)
        h = (x1 - x0) / N
        for j in 0:N, i in 0:N
            push!(POINTS, x0 + i * h, y0 + j * h, level(key),
                  fs.work[G+1+i, G+1+j, 1, b], fs.work[G+1+i, G+1+j, 2, b])
        end
    end
    return length(POINTS) ÷ 5
end

# The entry points the page calls.
const SIM = Ref{Any}(nothing)

Base.@ccallable function demo_init(roots::Int64, cap::Int64, x::Float64, y::Float64,
                                   width::Float64)::Int64
    SIM[] = Sim(Int(roots), Int(cap), x, y, width)
    return 0
end
Base.@ccallable function demo_advance(nsteps::Int64)::Int64
    advance!(SIM[], Int(nsteps))
    return 0
end
Base.@ccallable function demo_pulse(x::Float64, y::Float64, width::Float64,
                                    amplitude::Float64)::Int64
    add_pulse!(SIM[], x, y, width, amplitude)
    return 0
end
Base.@ccallable demo_render(w::Int64)::Int64 = Int64(render!(SIM[], Int(w))::Int)
Base.@ccallable demo_points()::Int64 = Int64(export_points!(SIM[])::Int)
Base.@ccallable demo_raster_ptr()::Ptr{Float32} = pointer(RASTER)
Base.@ccallable demo_blocks_ptr()::Ptr{Float32} = pointer(BLOCKS)
Base.@ccallable demo_points_ptr()::Ptr{Float64} = pointer(POINTS)
Base.@ccallable demo_info_ptr()::Ptr{Float64} = pointer(INFO)
