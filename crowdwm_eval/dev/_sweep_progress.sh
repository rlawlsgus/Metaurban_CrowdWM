#!/usr/bin/env bash
echo "=== sweep episode files ==="
for f in /tmp/*.jsonl; do
    [ -e "$f" ] || continue
    echo "$f : $(wc -l < "$f") episodes"
    tail -1 "$f" | python3 -c "import sys,json; r=json.loads(sys.stdin.read()); print('   last: seed=%s steps=%s rc=%.2f %s' % (r['seed'], r['steps'], r['route_completion'], r['reasons']))" 2>/dev/null
done
echo
echo "=== running ==="
ps -eo etime,args | grep eval_crowdwm | grep -v grep | head -2
echo
echo "=== sweep log ==="
tail -8 /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval/logs/sweep.log
