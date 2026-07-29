#!/usr/bin/env bash
# Run the CrowdWM agent on the MetaUrban benchmark.
#
#   bash run.sh                      # both tasks, 100 episodes, human body
#   BODY=robot bash run.sh           # MetaUrban's stock delivery robot instead
#   TASKS=pointnav bash run.sh       # one task only
#   EPISODES=20 bash run.sh          # shorter run
#   SERVER_HOST=1.2.3.4 bash run.sh  # a different inference server
#
# Blocks until the inference server answers a real /predict, then hands off to
# run_benchmark2.sh, which does the actual work: two headless workers over
# disjoint seed ranges, one fresh process per 10 episodes (MetaUrban leaks
# enough per episode to get a long-lived process OOM-killed), one JSONL record
# appended per finished episode, one mp4 per episode.
#
# Watch it with   bash status.sh
# Score it with   bash merge.sh
set -uo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"

SERVER_HOST="${SERVER_HOST:-163.152.162.171}"
SERVER_PORT="${SERVER_PORT:-8011}"
WAIT_MIN="${WAIT_MIN:-240}"
BODY="${BODY:-human}"

# Settings chosen by measurement, not taste -- see README "Harness settings".
BASE="--goal-mode waypoint --goal-lookahead 12 --goal-reach-threshold 1.0 \
--replan-period 4 --server-fps 25 --max-speed 4.0 --bootstrap-speed 1.2 \
--horizon 0 --stall-steps 600 --cc-limit 10 --cc-retries 1 --no-out-of-road-done"

case "$BODY" in
    human)
        # 0.44 x 0.44 m footprint (radius ~0.22 m) x 1.7 m tall: a pedestrian,
        # which is what the policy was trained as. Collision shape only --
        # wheelbase, mass and engine force stay the robot's.
        BODY_ARGS="--ego-width 0.44 --ego-length 0.44 --ego-height 1.7" ;;
    robot)
        # MetaUrban's stock ego: a 1.0 x 1.5 x 0.9 m delivery robot. This is the
        # body every published baseline drove, so it is the comparable one.
        BODY_ARGS="" ;;
    *)
        echo "BODY must be 'human' or 'robot', got '$BODY'" >&2; exit 2 ;;
esac

export TUNING="$BASE $BODY_ARGS"
export TASKS="${TASKS:-socialnav pointnav}"
export EPISODES="${EPISODES:-100}"

bash _wait_server.sh "$SERVER_HOST" "$SERVER_PORT" "$WAIT_MIN" || {
    echo "server never came up -- not launching"
    exit 1
}

echo "=== body: $BODY ==="
exec bash run_benchmark2.sh "http://$SERVER_HOST:$SERVER_PORT/predict"
