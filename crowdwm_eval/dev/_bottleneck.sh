#!/usr/bin/env bash
# Where does the wall clock actually go? Run while a benchmark is in flight.
echo "=== GPU ==="
nvidia-smi --query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total \
    --format=csv 2>/dev/null || echo "  (nvidia-smi not available)"

echo
echo "=== GPU utilisation sampled over 10 s ==="
nvidia-smi --query-gpu=utilization.gpu,utilization.memory --format=csv,noheader -l 1 -c 10 \
    2>/dev/null | awk '{gsub(/[^0-9 ]/,""); g+=$1; m+=$2; n++} END {if(n) printf "  mean gpu=%.0f%%  mem-bw=%.0f%%  over %d samples\n", g/n, m/n, n}'

echo
echo "=== top processes ==="
ps -eo pid,pcpu,pmem,rss,etime,args --sort=-pcpu 2>/dev/null | head -5 | cut -c1-130

echo
echo "=== host ==="
echo "  cores: $(nproc)"
free -m | head -2 | sed 's/^/  /'

echo
echo "=== per-episode cost breakdown (latest timing lines) ==="
LOGS="$(cd "$(dirname "$0")" && pwd)/logs"
grep -h "timing:" "$LOGS"/sweep_goal_*.log "$LOGS"/socialnav_2*.log 2>/dev/null | tail -6 | sed 's/^/  /'
exit 0
