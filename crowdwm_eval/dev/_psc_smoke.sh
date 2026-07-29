#!/usr/bin/env bash
# Three live episodes to confirm the new PSC / contact-event fields populate.
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd "$(dirname "$0")/.."

J=/tmp/psc_test.jsonl
rm -f "$J"

python -u eval_crowdwm.py \
    --task socialnav --server "${1:-http://163.152.162.171:8011/predict}" \
    --start-seed 1 --num-episodes 3 \
    --goal-mode waypoint --goal-lookahead 12 --goal-reach-threshold 1.0 \
    --replan-period 4 --server-fps 25 --max-speed 4.0 --bootstrap-speed 1.2 \
    --horizon 0 --stall-steps 600 --cc-limit 10 --cc-retries 1 \
    --no-out-of-road-done --ego-width 0.44 --ego-length 0.44 --ego-height 1.7 \
    --keep-degenerate --log-every 3 --episodes-jsonl "$J" 2>&1 \
    | grep -e 'ended after' -e 'episodes=' | tail -5

echo
echo "=== per-episode new fields ==="
python - "$J" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    print("seed %2d  steps %4d  cost %2.0f  events %2s  psc_steps %4s  "
          "viol(surface) %3s  viol(centre) %3s  min_dist %s m"
          % (r["seed"], r["steps"], r["cost"], r.get("contact_events"),
             r.get("psc_steps"), r.get("psc_violations_surface"),
             r.get("psc_violations_centre"), r.get("min_pedestrian_distance")))
PY

echo
echo "=== scored ==="
python merge_episodes.py "$J"
