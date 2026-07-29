#!/usr/bin/env bash
# Termination-reason tally from the OOM-killed first run (34 socialnav episodes).
A="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval/logs_oom_run"
for f in "$A"/socialnav_*.log "$A"/pointnav_*.log; do
    [ -e "$f" ] || continue
    echo "=== $(basename "$f") ==="
    grep -o "ended after [0-9]* steps: [a-z_,]*" "$f" \
        | sed 's/ended after \([0-9]*\) steps: //' | sort | uniq -c | sort -rn
    echo "-- median steps --"
    grep -o "ended after [0-9]* steps" "$f" | grep -o "[0-9]*" | sort -n \
        | awk '{a[NR]=$1} END {print (NR? a[int(NR/2)+1] : "n/a"), "steps (n=" NR ")"}'
    echo
done
