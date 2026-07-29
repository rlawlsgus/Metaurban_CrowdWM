#!/usr/bin/env bash
# Runs both MetaUrban benchmarks against the CrowdWM server, logging to disk.
#
#   wsl -d Ubuntu-22.04 -- bash .../run_benchmark.sh [server_url]
#
# Episodes run in chunks, one fresh process per chunk. MetaUrban's per-episode
# memory growth got a 100-episode process OOM-killed at episode 34, and a
# chunked run bounds that regardless of the underlying cause -- the extra cost
# is one ~45 s cold start per chunk. Every finished episode is appended to a
# JSONL immediately, so a kill loses at most the episode in flight.
#
# Writes into logs/:
#   <task>_<stamp>.log      full stdout+stderr, line-buffered for tail -f
#   <task>_<stamp>.jsonl    one record per episode (the source of truth)
#   <task>_<stamp>_cN.json  per-chunk summaries
#   <task>_<stamp>.png      first frame actually sent to the server
# plus <task>_latest.* symlinks.
set -uo pipefail

SERVER="${1:-http://163.152.162.171:8011/predict}"
EPISODES="${EPISODES:-100}"
CHUNK="${CHUNK:-20}"
# Harness settings chosen by sweep.py (see the README). Override per run, e.g.
#   TUNING="--goal-lookahead 3 --max-speed 4.0" bash run_benchmark.sh
TUNING="${TUNING:---goal-mode lookahead --goal-lookahead 5 --server-fps 25 --max-speed 2.5}"
KEEP_DEGENERATE="${KEEP_DEGENERATE:---keep-degenerate}"
HERE="$(cd "$(dirname "$0")" && pwd)"
LOGS="$HERE/logs"
mkdir -p "$LOGS"

. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd "$HERE"

STAMP="$(date +%Y%m%d_%H%M%S)"

for TASK in socialnav pointnav; do
    LOG="$LOGS/${TASK}_${STAMP}.log"
    JSONL="$LOGS/${TASK}_${STAMP}.jsonl"
    ln -sfn "${TASK}_${STAMP}.log"   "$LOGS/${TASK}_latest.log"
    ln -sfn "${TASK}_${STAMP}.jsonl" "$LOGS/${TASK}_latest.jsonl"

    {
        echo "=== CrowdWM on MetaUrban: $TASK ==="
        echo "started : $(date -Is)"
        echo "server  : $SERVER"
        echo "episodes: $EPISODES in chunks of $CHUNK"
        echo "tuning  : $TUNING $KEEP_DEGENERATE"
        echo
    } | tee "$LOG"

    START=0
    CHUNK_ID=0
    while [ "$START" -lt "$EPISODES" ]; do
        N=$(( EPISODES - START ))
        [ "$N" -gt "$CHUNK" ] && N="$CHUNK"
        CHUNK_ID=$(( CHUNK_ID + 1 ))

        echo "--- chunk $CHUNK_ID: seeds $START..$(( START + N - 1 )) ($(date -Is)) ---" | tee -a "$LOG"

        stdbuf -oL -eL python -u eval_crowdwm.py \
            --task "$TASK" \
            --server "$SERVER" \
            --start-seed "$START" \
            --num-episodes "$N" \
            $TUNING $KEEP_DEGENERATE \
            --timing \
            --log-every 1 \
            --episodes-jsonl "$JSONL" \
            --save-sample-image "$LOGS/${TASK}_${STAMP}.png" \
            --out "$LOGS/${TASK}_${STAMP}_c${CHUNK_ID}.json" \
            2>&1 | tee -a "$LOG"

        RC=${PIPESTATUS[0]}
        [ "$RC" -ne 0 ] && echo "!!! chunk $CHUNK_ID exited with $RC (continuing)" | tee -a "$LOG"

        START=$(( START + N ))
    done

    echo "finished: $(date -Is)" | tee -a "$LOG"
    echo | tee -a "$LOG"
    python merge_episodes.py "$JSONL" 2>&1 | tee -a "$LOG"
done

echo "=== all done ==="
python merge_episodes.py "$LOGS"/*_"$STAMP".jsonl
