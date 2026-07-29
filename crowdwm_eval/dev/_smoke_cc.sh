#!/usr/bin/env bash
# Exercise the CC-limit replay/exclude path with a threshold low enough to fire,
# so the mechanism is proven before a long run depends on it.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
J="/tmp/_cc_smoke.jsonl"
rm -f "$J"

python -u eval_crowdwm.py \
    --task socialnav --server "${1:-http://163.152.162.171:8011/predict}" \
    --start-seed 12 --num-episodes 2 \
    --goal-mode waypoint --goal-lookahead 12 --replan-period 4 \
    --server-fps 25 --max-speed 4.0 --horizon 0 --max-steps 700 \
    --stall-steps 300 --no-out-of-road-done \
    --cc-limit 2 --cc-retries 1 \
    --keep-degenerate --log-every 1 --episodes-jsonl "$J" 2>&1 \
    | grep -v -e pkg_resources -e "from pkg_resources" \
    | grep -e "seed=" -e "episodes=" -e "replaying" -e EXCLUDED -e excluded_jammed

echo
echo "=== jsonl records ==="
python - "$J" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    print("  seed=%-3d cost=%-6.0f attempts=%s jammed=%-5s excluded=%-5s reasons=%s"
          % (r["seed"], r["cost"], r.get("attempts"), r.get("jammed"),
             r.get("excluded"), ",".join(r["reasons"]) or "horizon"))
PY

echo
echo "=== merge (excluded rows must be dropped) ==="
python merge_episodes.py "$J"
