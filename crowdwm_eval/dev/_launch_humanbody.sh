#!/usr/bin/env bash
# Run 3: identical to run 2 except the ego's collision box is a human footprint.
#
# Verified at the physics body, not just the flag (_ego_body_check.py):
#   stock robot  half-extents (0.500, 0.750, 0.450) -> 1.00 x 1.50 m
#   human body   half-extents (0.220, 0.220, 0.850) -> 0.44 x 0.44 m
# Wheelbase, tyres, mass and engine force are untouched, so driving behaviour is
# unchanged and the contact volume is the only variable that moved.
#
# Waits for the inference server first: it was down when this was written, and
# starting without it would burn a chunk coasting on stale plans.
HERE="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval"
SERVER_HOST="${SERVER_HOST:-163.152.162.171}"
SERVER_PORT="${SERVER_PORT:-8011}"
WAIT_MIN="${WAIT_MIN:-240}"

cd "$HERE"
mkdir -p logs

bash _wait_server.sh "$SERVER_HOST" "$SERVER_PORT" "$WAIT_MIN" || {
    echo "server never came up -- not launching"
    exit 1
}

# Run 2's tuning verbatim, plus the human body.
export TUNING="--goal-mode waypoint --goal-lookahead 12 --goal-reach-threshold 1.0 --replan-period 4 --server-fps 25 --max-speed 4.0 --bootstrap-speed 1.2 --horizon 0 --stall-steps 600 --cc-limit 10 --cc-retries 1 --no-out-of-road-done --ego-width 0.44 --ego-length 0.44 --ego-height 1.7"

echo "=== launching run 3 (human body) at $(date -Is) ==="
echo "tuning: $TUNING"
exec bash run_benchmark2.sh "http://$SERVER_HOST:$SERVER_PORT/predict"
