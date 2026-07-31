#!/usr/bin/env bash
# Replay seeds that scored contacts in the last run, with the crash auditor on.
# Prints, for every engine-flagged step, how far the nearest obstacle actually
# was -- the fact that settles whether the flags are physical or phantom.
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd "$(dirname "$0")/.."

J=/tmp/gate_smoke.jsonl
rm -f "$J"

TUNING="--goal-mode waypoint --goal-lookahead 12 --goal-reach-threshold 1.0 \
--replan-period 4 --server-fps 25 --max-speed 4.0 --bootstrap-speed 1.2 \
--stall-steps 600 --cc-limit 10 --cc-retries 1 --cc-checkpoint 1000 \
--horizon 1500 --ego-width 0.44 --ego-length 0.44 --ego-height 1.7 \
--keep-degenerate"

SERVER="${1:-http://163.152.162.171:8011/predict}"

# Seeds 33-34 and 4-6 carried most of the vehicle/object contacts in run 132714.
for RANGE in "33 2" "4 3"; do
    set -- $RANGE
    python -u eval_crowdwm.py \
        --task socialnav --server "$SERVER" \
        --start-seed "$1" --num-episodes "$2" $TUNING \
        --log-every 9 --episodes-jsonl "$J" 2>&1 | grep -e 'ended after'
done

echo
echo "=== per-episode audit ==="
python - "$J" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    print("seed %2d  cost_raw %2.0f (ev %s)  cost_gated %2.0f (ev %s)  gaps %s"
          % (r["seed"], r["cost"], r.get("contact_events"),
             r.get("cost_gated", -1), r.get("contact_events_gated"),
             r.get("flag_gaps")))
PY
echo
python merge_episodes.py "$J"
