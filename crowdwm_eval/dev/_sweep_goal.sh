#!/usr/bin/env bash
# Round-3 goal-schedule sweep, detached. Log: logs/sweep_goal.log
HERE="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval"
mkdir -p "$HERE/logs"
cd "$HERE"
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
SERVER="${1:-http://163.152.162.171:8011/predict}"
shift 2>/dev/null || true
nohup setsid stdbuf -oL -eL python -u sweep_goal.py --server "$SERVER" "$@" \
    >> "$HERE/logs/sweep_goal.log" 2>&1 < /dev/null &
sleep 3
echo "launched, pid $(pgrep -f sweep_goal.py | head -1)"
echo "tail -f $HERE/logs/sweep_goal.log"
