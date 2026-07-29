#!/usr/bin/env bash
# Launch run 2 detached. See run_benchmark2.sh for the settings and why.
HERE="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval"
mkdir -p "$HERE/logs"
cd "$HERE"
# A non-interactive `wsl -- bash script.sh` starts with DISPLAY unset and the
# phase-1 window would silently fail to open. WSLg always publishes :0.
export DISPLAY="${DISPLAY:-:0}"
nohup setsid bash run_benchmark2.sh "${1:-http://163.152.162.171:8011/predict}" \
    > "$HERE/logs/driver2.log" 2>&1 < /dev/null &
sleep 6
echo "launched (driver pid $(pgrep -f run_benchmark2.sh | head -1))"
echo
cat "$HERE/logs/driver2.log"
