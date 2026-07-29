#!/usr/bin/env bash
# Re-runs only the seeds a previous run never recorded, with that run's exact
# settings, appending to its own JSONL so merge_episodes.py picks them up.
#
#   bash resume_missing.sh socialnav 20260727_170315 "28 29" "47 48 49"
#
# Two segfaults in run 2 took their chunks' remaining seeds with them, so the
# run finished with holes rather than a clean tail. Each gap gets its own
# process: a crash in one no longer costs the others.
set -uo pipefail

TASK="${1:?task}"
STAMP="${2:?stamp}"
shift 2

HERE="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval"
LOGS="$HERE/logs"
SERVER="${SERVER:-http://163.152.162.171:8011/predict}"
VIDEO="$LOGS/video_$STAMP"
RECORD_MODE="${RECORD_MODE:-policy}"

# Verbatim from logs/driver2.log's "tuning :" line for this stamp.
TUNING="${TUNING:---goal-mode waypoint --goal-lookahead 12 --goal-reach-threshold 1.0 --replan-period 4 --server-fps 25 --max-speed 4.0 --bootstrap-speed 1.2 --horizon 0 --stall-steps 600 --cc-limit 10 --cc-retries 1 --no-out-of-road-done --keep-degenerate}"

. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd "$HERE"

JSONL="$LOGS/${TASK}_${STAMP}.jsonl"
LOG="$LOGS/${TASK}_${STAMP}_resume.log"

{
    echo "=== resume $TASK ($STAMP) ==="
    echo "started : $(date -Is)"
    echo "server  : $SERVER"
    echo "tuning  : $TUNING"
    echo "gaps    : $*"
    echo
} | tee "$LOG"

for GAP in "$@"; do
    set -- $GAP
    START="$1"
    N="$#"
    echo "--- seeds $START..$(( START + N - 1 )) ($(date -Is)) ---" | tee -a "$LOG"

    stdbuf -oL -eL python -u eval_crowdwm.py \
        --task "$TASK" --server "$SERVER" \
        --start-seed "$START" --num-episodes "$N" \
        $TUNING \
        --timing --log-every 1 \
        --episodes-jsonl "$JSONL" \
        --record-dir "$VIDEO" --record-mode "$RECORD_MODE" \
        >> "$LOG" 2>&1

    RC=$?
    [ "$RC" -ne 0 ] && echo "!!! seeds $START.. exited with $RC" | tee -a "$LOG"
done

echo "finished: $(date -Is)" | tee -a "$LOG"
python dev/_missing_seeds.py 100 "$STAMP" | tee -a "$LOG"
