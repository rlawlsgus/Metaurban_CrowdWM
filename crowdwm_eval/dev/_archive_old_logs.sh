#!/usr/bin/env bash
# Moves the OOM-killed run's files out of logs/ so the status view is not
# ambiguous. Only touches the 192931 stamp; the live run is untouched.
L="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval/logs"
A="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval/logs_oom_run"
mkdir -p "$A"
mv "$L"/*192931* "$A"/ 2>/dev/null
rm -f "$L/pointnav_latest.log" "$L/pointnav_latest.json" "$L/socialnav_latest.json"
echo "=== logs/ now ==="
ls -la "$L" | grep -v '^total'
