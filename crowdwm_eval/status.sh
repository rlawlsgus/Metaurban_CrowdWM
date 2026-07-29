#!/usr/bin/env bash
# Status of the run that is happening right now -- nothing else.
#
# Earlier versions picked the newest log per task, which quietly mixed runs:
# with run 3 partway through socialnav, the pointnav block still showed run 2
# from two days earlier as though it were live. The stamp is now taken from the
# running process's own --episodes-jsonl path, so every line below belongs to
# one run. With nothing running it says so and names the last finished stamp
# rather than dressing it up as current.
#
# Logs live on a DrvFs mount where `stat` reports the symlink rather than its
# target, hence `stat -L` throughout.
LOGS="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval/logs"
HERE="$(cd "$(dirname "$0")" && pwd)"

procs() {
    ps -eo pid,etime,args | grep -e eval_crowdwm -e run_benchmark -e sweep_goal \
        | grep -v grep
}

# The stamp every running worker writes into, e.g. .../socialnav_20260729_153645.jsonl
STAMP="$(procs | grep -o '_[0-9]\{8\}_[0-9]\{6\}\.jsonl' \
    | head -1 | tr -d '_.jsonl' | sed 's/^\(........\)\(......\)$/\1_\2/')"

if [ -z "$STAMP" ]; then
    LAST="$(ls -1t "$LOGS"/*_[0-9]*.jsonl 2>/dev/null | head -1)"
    echo "=== nothing running ==="
    if [ -n "$LAST" ]; then
        S="$(basename "$LAST" | grep -o '[0-9]\{8\}_[0-9]\{6\}')"
        echo "  last run: $S  (finished $(stat -Lc %y "$LAST" | cut -d. -f1))"
        echo "  results : bash $HERE/merge.sh $LOGS/*_$S.jsonl"
    fi
    exit 0
fi

echo "=== run $STAMP ==="
DRIVER="$(grep -l "stamp   : $STAMP" "$LOGS"/*driver*.log 2>/dev/null | head -1)"
[ -n "$DRIVER" ] && grep -m1 '^tuning' "$DRIVER" | fold -s -w 100 | sed 's/^/  /'
echo

echo "=== workers ==="
procs | grep eval_crowdwm \
    | sed 's/--episodes-jsonl.*//; s/--goal-mode.*--keep-degenerate//; s/  */ /g' \
    | sed 's/^/  /'
echo

for T in socialnav pointnav; do
    J="$LOGS/${T}_${STAMP}.jsonl"
    if [ ! -e "$J" ]; then
        echo "=== $T : not started ==="
        echo
        continue
    fi
    N="$(wc -l < "$J")"
    echo "=== $T : $N episodes recorded ==="
    for W in "$LOGS/${T}_${STAMP}"_w*.log; do
        [ -e "$W" ] || continue
        printf '  %-28s %s episodes, last write %s\n' \
            "$(basename "$W")" \
            "$(grep -c 'ended after' "$W")" \
            "$(stat -Lc %y "$W" | cut -d. -f1)"
        grep -e 'ended after' "$W" | tail -2 | sed 's/^/      /'
    done
    echo
done

echo "=== metrics so far (run $STAMP only) ==="
. "$HOME/miniconda3/etc/profile.d/conda.sh" >/dev/null 2>&1
conda activate metaurban >/dev/null 2>&1
python "$HERE/merge_episodes.py" "$LOGS"/*_"$STAMP".jsonl 2>&1 | sed 's/^/  /'
exit 0
