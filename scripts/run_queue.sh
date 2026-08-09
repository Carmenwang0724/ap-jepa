#!/usr/bin/env bash
#
# run_queue.sh: dispatch a list of independent jobs across GPU slots.
#
# This project's runs are ~1.1M-parameter CNNs on 64x64 images. A single run does
# not come close to saturating an A100, so the right parallelism is one process
# per run pinned to one GPU, NOT DDP across cards.
#
# Usage:
#   ./scripts/run_queue.sh jobs.txt
#   AP_SLOTS="0 0 1 1 2 2 3 3 4 4 5 5 6 6 7 7" ./scripts/run_queue.sh jobs.txt
#   AP_DRY_RUN=1 ./scripts/run_queue.sh jobs.txt
#
# jobs.txt: one shell command per line. Blank lines and lines starting with # are
# skipped. Each line runs with CUDA_VISIBLE_DEVICES pinned to one physical GPU.
#
# Environment:
#   AP_SLOTS      space separated GPU ids, one entry per concurrent slot.
#                 Repeat an id to run several jobs on the same card.
#                 Default: "0 1 2 3 4 5 6 7"
#   AP_LOG_DIR    where per-job logs go. Default: scripts/logs/<timestamp>
#   AP_STATE_DIR  where completion markers go. Default: .queue_state
#   AP_DRY_RUN    if set to 1, print the dispatch plan and exit without running
#
# Resume: a job that exits 0 gets a marker in AP_STATE_DIR keyed by a checksum of
# its command line. Re-running the same jobs file skips completed jobs. Markers
# are keyed by command text, not line number, so reordering the file is safe.
# To force a full re-run: rm -rf .queue_state

set -uo pipefail
set -m   # job control: each background job becomes its own process group leader,
         # so the interrupt handler can kill a job's whole process tree.

JOBS_FILE=${1:-}
if [[ -z "$JOBS_FILE" || ! -f "$JOBS_FILE" ]]; then
    echo "usage: $0 <jobs.txt>" >&2
    echo "       see scripts/jobs.example.txt for the format" >&2
    exit 2
fi

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SLOTS_SPEC=${AP_SLOTS:-"0 1 2 3 4 5 6 7"}
LOG_DIR=${AP_LOG_DIR:-"$REPO_ROOT/scripts/logs/$(date +%Y%m%d-%H%M%S)"}
STATE_DIR=${AP_STATE_DIR:-"$REPO_ROOT/.queue_state"}
DRY_RUN=${AP_DRY_RUN:-0}

read -r -a SLOTS <<< "$SLOTS_SPEC"
N_SLOTS=${#SLOTS[@]}
if (( N_SLOTS == 0 )); then echo "AP_SLOTS is empty" >&2; exit 2; fi

mkdir -p "$LOG_DIR" "$STATE_DIR"

job_id() {  # stable id from the command text. NOTE: print, not printf %d --
    # mawk clamps numeric formatting at 2^31-1, which collided every job whose
    # CRC exceeded INT32_MAX onto the id 2147483647 (seen live in the first
    # pilot: two different jobs shared that id, entangling their logs and
    # producing false skips on resume).
    printf '%s' "$1" | cksum | awk '{print $1}'
}

echo "[queue] repo      : $REPO_ROOT"
echo "[queue] jobs file : $JOBS_FILE"
echo "[queue] slots     : $N_SLOTS  (gpus: $SLOTS_SPEC)"
echo "[queue] logs      : $LOG_DIR"
echo "[queue] state     : $STATE_DIR"
echo

# ---------------------------------------------------------------- dry run ----
if [[ "$DRY_RUN" == "1" ]]; then
    n=0; skipped=0
    while IFS= read -r cmd || [[ -n "$cmd" ]]; do
        [[ -z "${cmd//[[:space:]]/}" ]] && continue
        [[ "${cmd#"${cmd%%[![:space:]]*}"}" == \#* ]] && continue
        id=$(job_id "$cmd")
        if [[ -f "$STATE_DIR/$id.done" ]]; then
            printf '  [done]  %s  %s\n' "$id" "$cmd"; skipped=$((skipped+1))
        else
            printf '  [queue] %s  gpu=%s  %s\n' "$id" "${SLOTS[$((n % N_SLOTS))]}" "$cmd"; n=$((n+1))
        fi
    done < "$JOBS_FILE"
    echo
    echo "[queue] DRY RUN: $n to run, $skipped already complete."
    echo "[queue] gpu assignment above is illustrative; real dispatch is to whichever slot frees first."
    exit 0
fi

# ------------------------------------------------------------ slot tokens ----
FIFO=$(mktemp -u "${TMPDIR:-/tmp}/ap_queue.XXXXXX")
mkfifo "$FIFO"
exec 9<>"$FIFO"
rm -f "$FIFO"
for ((i = 0; i < N_SLOTS; i++)); do printf '%s\n' "$i" >&9; done

CHILDREN=()
interrupted=0

cleanup() {
    (( interrupted )) && return
    interrupted=1
    echo
    echo "[queue] interrupted, terminating running jobs..."
    for pid in "${CHILDREN[@]}"; do
        kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    done
    sleep 2
    for pid in "${CHILDREN[@]}"; do
        kill -KILL -- "-$pid" 2>/dev/null || true
    done
    echo "[queue] done. completed jobs are recorded in $STATE_DIR, rerun to resume."
    exit 130
}
trap cleanup INT TERM

# --------------------------------------------------------------- dispatch ----
launched=0; skipped=0
while IFS= read -r cmd || [[ -n "$cmd" ]]; do
    [[ -z "${cmd//[[:space:]]/}" ]] && continue
    [[ "${cmd#"${cmd%%[![:space:]]*}"}" == \#* ]] && continue

    id=$(job_id "$cmd")
    if [[ -f "$STATE_DIR/$id.done" ]]; then
        echo "[skip ] $id (already complete)"
        skipped=$((skipped+1))
        continue
    fi

    read -r slot <&9              # blocks until a slot frees
    gpu=${SLOTS[$slot]}
    log="$LOG_DIR/${id}.log"

    {
        {
            echo "### job     : $id"
            echo "### gpu     : $gpu"
            echo "### started : $(date +%FT%T%z)"
            echo "### command : $cmd"
            echo "### commit  : $(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || cat "$REPO_ROOT/COMMIT" 2>/dev/null || echo unknown)"
            echo "###"
        } > "$log"

        start=$SECONDS
        CUDA_VISIBLE_DEVICES="$gpu" bash -c "$cmd" >> "$log" 2>&1 < /dev/null
        rc=$?
        dur=$((SECONDS - start))

        if (( rc == 0 )); then
            printf '%s\n' "$cmd" > "$STATE_DIR/$id.done"
            echo "[ok   ] $id  gpu=$gpu  ${dur}s"
        else
            echo "[FAIL ] $id  gpu=$gpu  rc=$rc  ${dur}s  ->  $log"
        fi
        echo "### finished: $(date +%FT%T%z)  rc=$rc  ${dur}s" >> "$log"

        printf '%s\n' "$slot" >&9   # hand the slot back
    } &

    CHILDREN+=($!)
    launched=$((launched+1))
    echo "[start] $id  gpu=$gpu  $cmd"
done < "$JOBS_FILE"

wait
echo
echo "[queue] finished. launched=$launched skipped=$skipped"
echo "[queue] failures: grep -L 'rc=0' $LOG_DIR/*.log"
