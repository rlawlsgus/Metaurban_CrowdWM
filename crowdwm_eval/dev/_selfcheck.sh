#!/usr/bin/env bash
# Syntax + wiring check for the harness, before committing hours to a run.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
. "$HOME/miniconda3/etc/profile.d/conda.sh" >/dev/null 2>&1
conda activate metaurban >/dev/null 2>&1

echo "=== shell syntax ==="
for f in run_benchmark2.sh run_benchmark.sh _launch_v2.sh; do
    bash -n "$f" && echo "  OK   $f" || echo "  FAIL $f"
done

echo "=== python syntax ==="
for f in eval_crowdwm.py bridge.py merge_episodes.py wm_client.py sweep_goal.py; do
    python -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" \
        && echo "  OK   $f" || echo "  FAIL $f"
done

echo "=== new flags are wired ==="
python eval_crowdwm.py --help 2>/dev/null \
    | grep -oE -- "--(cc-limit|cc-retries|no-out-of-road-done|egl-device|goal-mode|stall-steps|episode-timeout)" \
    | sort -u | sed 's/^/  /'

echo "=== out-of-road switch actually reaches the env config ==="
python - <<'PY'
import sys
sys.argv = ["x", "--task", "socialnav", "--no-out-of-road-done"]
import eval_crowdwm as E
a = E.parse_args(sys.argv[1:])
c = E.build_config(a)
print("  with    --no-out-of-road-done: relax_out_of_road_done =", c["relax_out_of_road_done"])
b = E.parse_args(["--task", "socialnav"])
print("  without --no-out-of-road-done: relax_out_of_road_done =",
      E.build_config(b)["relax_out_of_road_done"])
print("  cc_limit=%s cc_retries=%s" % (a.cc_limit, a.cc_retries))
PY
exit 0
