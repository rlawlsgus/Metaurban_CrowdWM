#!/usr/bin/env bash
# Kill the leftover processes of one run (by stamp) without touching the rest.
#   bash dev/_kill_old_run.sh 20260730_085754
STAMP="${1:?stamp}"

# Python workers carry the stamp in their --episodes-jsonl path.
pkill -f "$STAMP" 2>/dev/null

# Their run_benchmark2.sh parents do not, so match on start time instead:
# anything older than 30 minutes is the old driver (the new one just started).
for pid in $(ps -eo pid,etimes,args | awk '/run_benchmark2.sh/ && !/awk/ && $2 > 1800 {print $1}'); do
    echo "killing stale driver pid $pid"
    kill "$pid" 2>/dev/null
done
sleep 2
echo "=== remaining ==="
ps -eo pid,etime,args | grep -e eval_crowdwm -e run_benchmark2 | grep -v grep || echo "(none)"
