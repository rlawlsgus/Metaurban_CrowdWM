#!/usr/bin/env bash
# Post-reorganisation check: layout, shell syntax, imports, offline tests.
cd "$(dirname "$0")/.."

echo "=== top level ==="
ls -1
echo
echo "=== shell syntax ==="
for f in run.sh status.sh merge.sh setup_wsl.sh setup_labserver.sh \
         resume_missing.sh run_benchmark2.sh _wait_server.sh; do
    if bash -n "$f" 2>/dev/null; then echo "  ok    $f"; else echo "  FAIL  $f"; fi
done
echo
echo "=== references into dev/ resolve ==="
for f in dev/_check_deps.sh dev/_missing_seeds.py; do
    [ -e "$f" ] && echo "  ok    $f" || echo "  MISSING $f"
done
echo
. "$HOME/miniconda3/etc/profile.d/conda.sh" >/dev/null 2>&1
conda activate metaurban >/dev/null 2>&1
echo "=== imports ==="
python -c "import eval_crowdwm, bridge, wm_client, merge_episodes; print('  ok    core modules')"
echo
echo "=== offline tests ==="
python smoke_test.py 2>&1 | tail -2 | sed 's/^/  /'
