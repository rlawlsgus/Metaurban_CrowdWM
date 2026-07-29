#!/usr/bin/env bash
echo "=== all python / sweep processes ==="
ps -eo pid,ppid,etime,rss,args | grep -e sweep -e eval_crowdwm -e run_benchmark | grep -v grep
echo
echo "=== OOM kills ==="
dmesg 2>/dev/null | grep -i "killed process" | tail -5 || echo "(no dmesg)"
echo
echo "=== memory ==="
free -h | head -2
