#!/usr/bin/env bash
echo "=== memory ==="
free -h
echo
echo "=== current eval process ==="
ps -eo pid,etime,pmem,rss,args | grep eval_crowdwm | grep -v grep \
    | awk '{printf "pid=%s elapsed=%s mem=%s%% rss=%.1fGB\n", $1, $2, $3, $4/1048576}'
echo
echo "=== OOM kills (kernel log) ==="
dmesg 2>/dev/null | grep -i -e "out of memory" -e "killed process" | tail -10 \
    || echo "(dmesg not readable without root)"
echo
echo "=== WSL memory limit ==="
cat /proc/meminfo | head -3
