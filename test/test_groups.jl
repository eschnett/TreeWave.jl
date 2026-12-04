# The test files, the tier of each, and how a run splits them over
# processes (CODE.md, "Tests"; TreeAMR's TESTING.md for the rules). Every
# test file runs on its own, so any split of them is a correct one: the
# weights below only balance it. The layout itself is the shared
# module's, `TreeTests` (`testfile`, `suite_plan`, `run_suite`); what is
# TreeWave's is the list, and the cores its one subprocess uses.

# A test file (`testfile`): its seconds alone in a process at one thread,
# compilation included (the weight a split balances), the first tier that
# runs it, and whether it starts subprocesses of its own, which count
# against the core budget. A file in the quick tier may still leave
# testsets, or iterations of one, to a later tier (`@tier`, `@tier_each`).
# A new file starts in `:quick`, and moves when the quick run is measured
# over its budget (TESTING.md, "Budgets").
#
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

# The cores set aside for the process that runs the files with
# subprocesses, where it runs beside the groups: the thread workload's
# subprocess at up to four threads (`threading_tests.jl`).
const SPAWNING_CORES = 4

# A group lighter than half a minute of weight is not worth a process,
# since each pays the shared compilation again. The suite is small, so
# this is half the shared module's default. `TREEWAVE_TEST_GROUPS` sets
# the number of groups by hand.
const GROUP_SECONDS = 30
