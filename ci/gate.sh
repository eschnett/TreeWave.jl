#!/bin/bash
# The gate run of one commit on a cluster, reported as a GitHub commit
# status (TreeAMR's TESTING.md, "Gate, on a cluster"; adapted from
# TreeAMR's `ci/gate.sh`, whose structure it keeps so that the two read
# alike).
#
#   ci/gate.sh submit  [--site SITE] [--gpu-site SITE] [--no-gpu] [--study NAME] [--post] [REV]
#   ci/gate.sh collect [--site SITE] [--gpu-site SITE] [--no-gpu] [--study NAME] [--post] [REV]
#
# `submit` snapshots the commit REV (`HEAD`), not the working tree, as the
# SimLaunch study `treewave-gate-<sha>`, prepares it on the site and submits
# `jobs/gate.toml` there and `jobs/gate-gpu.toml` on the GPU site (the same
# site, or `trillium-gpu` for `trillium`). `collect` looks once: while a job
# is queued or running it says so and exits with 3; otherwise it prints each
# run's line and exits with 0 if every run passed and 1 if not. `--study`
# names the study, and `submit` then uses a snapshot of that name if there
# is one: a snapshot of a working tree, to try the gate before a commit.
#
# With `--post` the commit's status `gate` is set: pending by `submit`, then
# success or failure by `collect`, with the site, the runs that did not
# pass and each run's time. A
# status is public, so nothing is posted without `--post`; a session posts
# only on the head commit of a pull request it opened (TESTING.md). The
# status belongs to the commit: a new push needs a new gate run.
#
# The job's queue wait and the preparation are not part of the gate's
# budget of ten minutes; each run's own time is, and is in its line. To
# cancel a gate job use `simlaunch cancel`, never `scancel`.

set -euo pipefail

action="${1:-}"; shift || true
site=symmetry
gpu_site=""
gpu=1
post=0
study=""
rev=HEAD
while [ $# -gt 0 ]; do
    case "$1" in
        --site) site="$2"; shift 2 ;;
        --gpu-site) gpu_site="$2"; shift 2 ;;
        --no-gpu) gpu=0; shift ;;
        --study) study="$2"; shift 2 ;;
        --post) post=1; shift ;;
        -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
        -*) echo "gate.sh: unknown option $1" >&2; exit 2 ;;
        *) rev="$1"; shift ;;
    esac
done
if [ -z "$gpu_site" ]; then
    case "$site" in
        trillium) gpu_site=trillium-gpu ;;
        *) gpu_site="$site" ;;
    esac
fi

root=$(git rev-parse --show-toplevel)
sha=$(git rev-parse --verify "$rev^{commit}")
[ -n "$study" ] || study="treewave-gate-${sha:0:10}"
context=gate

# The specs and the site of each: the CPU node's, and the GPU's.
specs=("jobs/gate.toml:$site")
[ "$gpu" = 1 ] && specs+=("jobs/gate-gpu.toml:$gpu_site")

post_status() {  # state description
    [ "$post" = 1 ] || return 0
    local repo
    repo=$(gh repo view --json nameWithOwner --jq .nameWithOwner)
    gh api "repos/$repo/commits/$sha" --silent ||
        { echo "gate.sh: $sha is not on GitHub; push it first" >&2; exit 1; }
    gh api "repos/$repo/statuses/$sha" -f state="$1" -f context="$context" \
        -f description="${2:0:140}" --silent
    echo "gate.sh: posted $context = $1 on $sha"
}

case "$action" in
submit)
    cd "$root"
    if simlaunch studies | grep -qx "$study"; then
        echo "gate.sh: using the snapshot $study that is there"
    else
        simlaunch snapshot . --study "$study" --rev "$sha" --note "the gate of $sha"
    fi
    for entry in "${specs[@]}"; do
        spec=${entry%%:*}; where=${entry##*:}
        simlaunch prepare "$study" --site "$where" --spec "$spec"
        simlaunch submit "$study" "$spec" --site "$where"
    done
    post_status pending "queued on $site"
    echo "gate.sh: submitted as the study $study; then: ci/gate.sh collect --site $site $sha"
    ;;
collect)
    cd "$root"
    passed=1
    lines=""
    for entry in "${specs[@]}"; do
        spec=${entry%%:*}; where=${entry##*:}
        set +e
        simlaunch wait "$study" "$spec" --site "$where" --once >/dev/null 2>&1
        code=$?
        set -e
        case "$code" in
            0) ;;
            1) passed=0 ;;
            3) echo "gate.sh: $spec on $where is still queued or running" >&2; exit 3 ;;
            *) echo "gate.sh: could not read $spec on $where (simlaunch wait: $code)" >&2
               exit 2 ;;
        esac
        lines+=$(simlaunch after "$study" "$spec" --site "$where" 2>/dev/null |
                 grep '^gate ' || true)$'\n'
    done
    printf '%s' "$lines"
    # Each run as "label state seconds", from the runs' lines; a run that
    # printed no last line was cancelled, or ran out of time. The
    # description says "passed" or names the runs that did not pass, once,
    # then each run's time: a status holds 140 characters, and "passed"
    # after each of six runs did not fit.
    runs=$(printf '%s' "$lines" |
           sed -n -e 's/^gate gate-\(gpu-\)\{0,1\}\([a-z0-9-]*\): .*: \([A-Za-z]*\) in \([0-9]*\) s$/\2 \3 \4/p' \
                  -e 's/^gate gate-\(gpu-\)\{0,1\}\([a-z0-9-]*\): *$/\2 unfinished 0/p')
    times=$(printf '%s\n' "$runs" |
            awk 'NF && $2 != "unfinished" { printf "%s%s %s s", sep, $1, $3; sep = ", " }')
    bad=$(printf '%s\n' "$runs" |
          awk 'NF && $2 != "passed" { printf "%s%s", sep, $1; sep = ", " }')
    if [ "$passed" = 1 ]; then
        state=success
        description="$site: passed; ${times:-no run reported its time}"
    else
        state=failure
        description="$site: FAILED${bad:+ ($bad)}; ${times:-no run reported its time}"
    fi
    echo "gate.sh: $state: $description"
    post_status "$state" "$description"
    [ "$passed" = 1 ]
    ;;
*)
    sed -n '2,28p' "$0"
    exit 2
    ;;
esac
