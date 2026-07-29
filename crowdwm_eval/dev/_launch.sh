#!/usr/bin/env bash
# Launches run_benchmark.sh detached, so it survives the shell that started it.
HERE="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval"
mkdir -p "$HERE/logs"
cd "$HERE"
nohup setsid bash run_benchmark.sh "${1:-http://163.152.162.171:8011/predict}" \
    > "$HERE/logs/driver.log" 2>&1 < /dev/null &
sleep 5
echo "launched pid $!"
ls -la "$HERE/logs"
