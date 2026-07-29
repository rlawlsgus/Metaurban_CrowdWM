#!/usr/bin/env bash
# Stops any running benchmark process.
pkill -f run_benchmark.sh
pkill -f eval_crowdwm.py
sleep 3
if ps -eo pid,args | grep -e eval_crowdwm -e run_benchmark | grep -qv grep; then
    ps -eo pid,args | grep -e eval_crowdwm -e run_benchmark | grep -v grep
else
    echo "(all stopped)"
fi
free -h | head -2
