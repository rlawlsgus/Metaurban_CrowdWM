#!/usr/bin/env bash
# Stops every benchmark process: drivers first, then workers.
#
# Driver first matters: run_benchmark2.sh loops, so killing only the python
# worker makes the driver immediately spawn the next chunk -- which is exactly
# the zombie this script kept leaving behind while its `run_benchmark.sh`
# pattern silently failed to match `run_benchmark2.sh`.
pkill -f run_benchmark2.sh
pkill -f run_benchmark.sh
sleep 1
pkill -f eval_crowdwm.py
pkill -f sweep_goal.py
sleep 3
if ps -eo pid,args | grep -e eval_crowdwm -e run_benchmark | grep -qv grep; then
    echo "still alive:"
    ps -eo pid,args | grep -e eval_crowdwm -e run_benchmark | grep -v grep | cut -c1-100
else
    echo "(all stopped)"
fi
free -h | head -2
