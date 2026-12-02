# The test files, the tier of each, and how a run splits them over
# processes (CODE.md, "Tests"; TreeAMR's TESTING.md for the rules). Every
# test file runs on its own after the helper files, so any split of them
# is a correct one: the weights below only balance it.
#
# The layout code is TreeAMR's `test/test_groups.jl` (`suite_plan`,
# `pack_groups`, `start_test_process`, `collect_test_processes`,
# `run_suite`), cut down: the shared module `TreeTests` has the budget,
# the tiers and the lock but not this, so every repository that splits
# its suite over processes keeps a copy until it does.

# The helper files every test process includes, after `TreeTests`, in
# this order. They call nothing at include time.
const TEST_HELPERS = ["helpers/tiers.jl"]

# A test file: its seconds alone in a process at one thread, compilation
# included (the weight a split balances), the first tier that runs it,
# and whether it starts subprocesses of its own, which count against the
# core budget. A file in the quick tier may still leave testsets, or
# iterations of one, to a later tier (`@tier`, `@tier_each`). A new file
# starts in `:quick`, and moves when the quick run is measured over its
# budget (TESTING.md, "Budgets").
testfile(name, seconds, tier=:quick; spawns=false) = (; name, seconds, tier, spawns)

# Every test file, in the order a single process runs them. The seconds
# are the gate tier's, each file alone in a process under
# `--check-bounds=yes` at one thread on Symmetry (an EPYC 7543 node, the
# gate's run of job 623906, 2026-12-02), which is close to what a GitHub
# runner takes; the laptop without bounds checks takes half. They need
# refreshing only when the groups come out badly unbalanced.
const TEST_FILES = [testfile("refinement_tests", 21),
                    testfile("sinewave_tests", 49),
                    testfile("supergaussian_tests", 26),
                    testfile("blast_tests", 28),
                    testfile("sinewave_cell_tests", 44, :gate),
                    testfile("supergaussian_cell_tests", 25, :gate),
                    testfile("blast_cell_tests", 23, :gate),
                    testfile("patch_tests", 24),
                    testfile("ball_tests", 152),
                    testfile("ball_reduced_tests", 170),
                    testfile("ball_refined_tests", 312, :gate),
                    testfile("unified_tests", 76),
                    testfile("type_tests", 94),
                    testfile("device_tests", 37),
                    testfile("threading_tests", 82; spawns=true)]

# The files this run's tier holds, and those it leaves out.
tier_files() = filter(f -> tier_runs(f.tier), TEST_FILES)
left_out_files() = [f.name => f.tier for f in TEST_FILES if !tier_runs(f.tier)]

# The files `*_tests.jl` beside this one that `TEST_FILES` does not name.
unlisted_test_files() =
    setdiff(filter(endswith("_tests.jl"), readdir(@__DIR__)),
            [f.name * ".jl" for f in TEST_FILES])

# The test files named on the command line, with or without `.jl` and a
# `test/` prefix, checked against the list so that a typo fails at once
# rather than after the package has loaded. A file named is run whatever
# its tier.
function selected_test_files(args)
    names = [replace(basename(a), r"\.jl$" => "") for a in args]
    known = [f.name for f in TEST_FILES]
    for n in names
        n in known ||
            throw(ArgumentError("$n is not a test file of this suite; the files are " *
                                join(known, ", ")))
    end
    return names
end

# The cores set aside for the process that runs the files with
# subprocesses, where it runs beside the groups: the thread workload's
# subprocess at up to four threads (`threading_tests.jl`).
const SPAWNING_CORES = 4

# How a run is laid out within its core budget (`core_budget`, three
# unless `TREE_TEST_CORES` says otherwise): the plain files in groups, one
# process a group, and the file that starts a subprocess in a process of
# its own, after the groups, so that its subprocess does not come on top
# of them. On a budget of twice `SPAWNING_CORES` or more that process runs
# beside the groups instead. A group lighter than half a minute of weight
# is not worth a process, since each pays the shared compilation again.
# `TREEWAVE_TEST_GROUPS` sets the number of groups by hand.
function suite_plan(files; budget=core_budget(), threads=Threads.nthreads(), env=ENV)
    plain = [f for f in files if !f.spawns]
    spawning = [f.name for f in files if f.spawns]
    beside = !isempty(spawning) && !isempty(plain) && budget >= 2 * SPAWNING_CORES
    processes, each = split_budget(beside ? budget - SPAWNING_CORES : budget, threads)
    choice = get(env, "TREEWAVE_TEST_GROUPS", "")
    n = if isempty(choice)
        min(processes, max(1, sum(f -> f.seconds, plain; init=0) ÷ 30))
    else
        m = tryparse(Int, choice)
        m !== nothing && m >= 1 ||
            throw(ArgumentError("TREEWAVE_TEST_GROUPS must be a positive integer, the " *
                                "number of processes to run the plain files in; got " *
                                choice))
        m
    end
    return (; groups=pack_groups(plain, n), spawning, beside, threads=each, budget)
end

# The files split into `n` groups: heaviest first, each into the group
# with the least weight so far, ties to the lowest group; within a group
# the files keep the serial order. Deterministic, so a failure reproduces
# in the same group.
function pack_groups(files, n)
    n >= 1 || throw(ArgumentError("a suite runs in at least one group; got $n"))
    order = sortperm([f.seconds for f in files]; rev=true, alg=MergeSort)
    loads = zeros(Int, n)
    members = [Int[] for _ in 1:n]
    for i in order
        g = argmin(loads)
        push!(members[g], i)
        loads[g] += files[i].seconds
    end
    return [[files[i].name for i in sort(m)] for m in members if !isempty(m)]
end

# One process running `files`: `runtests.jl <files…>` with this process's
# flags (`Base.julia_cmd()` carries `--check-bounds` and `--code-coverage`
# but not the threads), its project and `threads` threads. Its output goes
# to a file the child writes directly, so that stdout and stderr
# interleave as on a terminal.
function start_test_process(label, files, threads)
    project = Base.active_project()
    script = joinpath(@__DIR__, "runtests.jl")
    path, io = mktemp()
    counts = "$threads,$(Threads.nthreads(:interactive))"
    cmd = `$(Base.julia_cmd()) --threads=$counts --project=$project $script $files`
    proc = run(pipeline(cmd; stdout=io, stderr=io); wait=false)
    return (; label, files, proc, path, io, start=time())
end

# Waits for `jobs`, reporting each as it finishes: its files, its wall
# time and its output. A process passes if it exits successfully, which a
# failing or erroring test prevents.
function collect_test_processes(jobs)
    finished = Channel{Any}(length(jobs))
    for j in jobs
        errormonitor(@async (wait(j.proc); put!(finished, j)))
    end
    for _ in jobs
        j = take!(finished)
        close(j.io)
        seconds = round(Int, time() - j.start)
        println("\n── $(j.label), $seconds s: ", join(j.files, " "))
        print(read(j.path, String))
        flush(stdout)          # before the summary's stderr, under `Pkg.test`
        rm(j.path; force=true)
        @test success(j.proc)
    end
    return nothing
end

# Runs the suite as `plan` lays it out. This process only starts the
# others and waits: it has loaded neither TreeWave nor the helpers, so it
# does not count against the budget.
function run_suite(plan)
    (; groups, spawning, beside, threads) = plan
    running = Any[]
    atexit() do
        for j in running
            process_running(j.proc) && kill(j.proc)
        end
    end
    start(label, files) = (push!(running, start_test_process(label, files, threads));
                           last(running))
    jobs = [start("Group $i of $(length(groups))", files)
            for (i, files) in enumerate(groups)]
    label = "The files with subprocesses"
    beside && push!(jobs, start(label, spawning))
    collect_test_processes(jobs)
    !beside && !isempty(spawning) && collect_test_processes([start(label, spawning)])
    return nothing
end
