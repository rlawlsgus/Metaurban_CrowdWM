#!/usr/bin/env bash
# Run 2 of the CrowdWM benchmark: headless, WORKERS processes over disjoint
# seed ranges, with an mp4 per episode so the runs can be watched afterwards.
#
# There is no GUI phase. WSLg does open the window -- Panda3D reports a live
# 1280x720 GraphicsWindow and msrdc picks up its title -- but the client comes
# up in "[WARN:COPY MODE]" and never paints anything you can click on. Frames
# recorded straight from the capture that goes to the server show the same
# thing and cost nothing extra, so that is what we do instead.
#
# Each worker holds ~8.7 GB of anonymous memory (MetaUrban leaks per episode
# and nothing is shared between processes), which is why the WSL cap had to go
# to 20 GB for two of them to fit.
#
#   bash run_benchmark2.sh [server_url]
#
# Writes into logs/:
#   <task>_<stamp>.jsonl        one record per episode -- the source of truth
#   <task>_<stamp>_w<N>.log     one per worker
#   <task>_<stamp>.png          first frame actually sent to the server
#   video_<stamp>/<task>_seed<NNNN>.mp4
set -uo pipefail

SERVER="${1:-http://163.152.162.171:8011/predict}"
EPISODES="${EPISODES:-100}"
WORKERS="${WORKERS:-2}"
CHUNK="${CHUNK:-10}"
TASKS="${TASKS:-socialnav pointnav}"
RECORD_MODE="${RECORD_MODE:-policy}"

# Settled by sweep_goal.py over seeds 1..8 (see the README):
#
#   old: rolling 5m       SR 0.286  RC 0.595  out_of_road 29%
#   waypoint 12m          SR 0.286  RC 0.767  out_of_road 29%
#   waypoint 12m replan4  SR 0.571  RC 0.857  out_of_road  0%   <- this
#
# --replan-period 4 is what moved the success rate; the goal schedule only
# moved route completion. The server answers with one of a handful of discrete
# anchor trajectories, so the plan cannot bend round a corner -- asking for a
# fresh one every 0.4 s instead of 0.8 s is what keeps the robot on a 5 m
# sidewalk. It does mean only the first half of each ~0.76 s plan is ever used.
TUNING="${TUNING:---goal-mode waypoint --goal-lookahead 12 --goal-reach-threshold 1.0 --replan-period 4 --server-fps 25 --max-speed 4.0 --bootstrap-speed 1.2 --horizon 0 --stall-steps 600 --cc-limit 10 --cc-retries 1 --no-out-of-road-done}"
KEEP_DEGENERATE="${KEEP_DEGENERATE:---keep-degenerate}"

HERE="$(cd "$(dirname "$0")" && pwd)"
LOGS="$HERE/logs"
mkdir -p "$LOGS"
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd "$HERE"
export DISPLAY="${DISPLAY:-:0}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
VIDEO="$LOGS/video_$STAMP"
mkdir -p "$VIDEO"
echo "=== run 2 ==="
echo "stamp   : $STAMP"
echo "server  : $SERVER"
echo "episodes: $EPISODES across $WORKERS headless workers"
echo "video   : $VIDEO (mode=$RECORD_MODE, one mp4 per episode)"
echo "tuning  : $TUNING $KEEP_DEGENERATE"
echo

# One process per chunk: MetaUrban's per-episode leak got a 100-episode process
# OOM-killed at episode 34, and chunking bounds it whatever the cause.
run_chunks() {   # task start count logfile extra_args...
    local task="$1" start="$2" count="$3" log="$4"; shift 4
    local jsonl="$LOGS/${task}_${STAMP}.jsonl"
    local done=0 n cid=0
    while [ "$done" -lt "$count" ]; do
        n=$(( count - done )); [ "$n" -gt "$CHUNK" ] && n="$CHUNK"
        cid=$(( cid + 1 ))
        echo "--- $(basename "$log") chunk $cid: seeds $(( start + done ))..$(( start + done + n - 1 )) ($(date +%H:%M:%S)) ---" >> "$log"
        stdbuf -oL -eL python -u eval_crowdwm.py \
            --task "$task" --server "$SERVER" \
            --start-seed "$(( start + done ))" --num-episodes "$n" \
            $TUNING $KEEP_DEGENERATE "$@" \
            --timing --log-every 1 \
            --episodes-jsonl "$jsonl" \
            --record-dir "$VIDEO" --record-mode "$RECORD_MODE" \
            --save-sample-image "$LOGS/${task}_${STAMP}.png" \
            >> "$log" 2>&1
        done=$(( done + n ))
    done
}

for TASK in $TASKS; do
    echo "########## $TASK ##########"
    # Contiguous per-worker seed ranges. Workers append to the same JSONL; each
    # record is a single flushed line, so they interleave without tearing.
    # START_SEED lets a follow-up run cover the other half of the seed range
    # (e.g. EPISODES=50 START_SEED=50) into its own stamp.
    PER=$(( (EPISODES + WORKERS - 1) / WORKERS ))
    PIDS=()
    for w in $(seq 0 $(( WORKERS - 1 ))); do
        WSTART=$(( ${START_SEED:-0} + w * PER ))
        WCOUNT=$(( EPISODES - w * PER )); [ "$WCOUNT" -gt "$PER" ] && WCOUNT="$PER"
        [ "$WCOUNT" -le 0 ] && continue
        WLOG="$LOGS/${TASK}_${STAMP}_w${w}.log"
        echo "  worker $w: seeds $WSTART..$(( WSTART + WCOUNT - 1 )) -> $(basename "$WLOG")"
        run_chunks "$TASK" "$WSTART" "$WCOUNT" "$WLOG" &
        PIDS+=($!)
    done
    for p in "${PIDS[@]}"; do wait "$p"; done

    echo "$TASK finished: $(date -Is)"
    python merge_episodes.py "$LOGS/${TASK}_${STAMP}.jsonl"
    echo
done

echo "=== all done ==="
python merge_episodes.py "$LOGS"/*_"$STAMP".jsonl
