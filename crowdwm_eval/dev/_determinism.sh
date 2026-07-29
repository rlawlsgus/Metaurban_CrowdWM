#!/usr/bin/env bash
# Is replaying a seed a genuine re-roll, or a bit-identical repeat?
#
# The CC-limit rule replays a jammed episode before dropping it, on the theory
# that the jam might have been bad luck. That only holds if a second reset of
# the same seed produces a different rollout. Run the same seed twice with the
# limit disabled and compare.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
J="/tmp/_determinism.jsonl"
rm -f "$J"

# num-scenarios 1 makes seed = start_seed for every episode.
python -u eval_crowdwm.py \
    --task socialnav --server "${1:-http://163.152.162.171:8011/predict}" \
    --start-seed "${2:-12}" --num-scenarios 1 --num-episodes 2 \
    --goal-mode waypoint --goal-lookahead 12 --replan-period 4 \
    --server-fps 25 --max-speed 4.0 --horizon 0 --max-steps 500 \
    --stall-steps 300 --no-out-of-road-done --cc-limit 0 \
    --keep-degenerate --log-every 2 --episodes-jsonl "$J" >/dev/null 2>&1

python - "$J" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
if len(rows) < 2:
    print("  need 2 records, got %d" % len(rows)); raise SystemExit(1)
a, b = rows[0], rows[1]
keys = ["steps", "cost", "not_comply", "distance", "route_completion", "reasons"]
print("  %-18s %-18s %-18s %s" % ("field", "attempt 1", "attempt 2", ""))
same = True
for k in keys:
    va, vb = a[k], b[k]
    eq = va == vb
    same &= eq
    print("  %-18s %-18s %-18s %s" % (k, va, vb, "same" if eq else "DIFFERENT"))
print()
if same:
    print("  -> replays are bit-identical. The CC retry can never change the")
    print("     verdict, so the rule is in effect 'drop any episode over the")
    print("     limit'. Set --cc-retries 0 and save the wasted rollout.")
else:
    print("  -> replays differ, so the retry is a real second chance.")
PY
