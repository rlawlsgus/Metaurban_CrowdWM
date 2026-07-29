#!/usr/bin/env bash
# Block until the inference server answers, then print a health probe.
#
#   bash _wait_server.sh [host] [port] [max_minutes]
#
# Exit 0 = server answered, 1 = gave up. Written as a file rather than passed to
# `wsl -- bash -c` inline: the redirections in the port check get mangled going
# through the Windows argument layer.
HOST="${1:-163.152.162.171}"
PORT="${2:-8011}"
MAX="${3:-120}"
HERE="$(cd "$(dirname "$0")" && pwd)"
IMG="$(ls -1t "$HERE"/logs/*.png 2>/dev/null | head -1)"

port_open() {
    timeout 3 bash -c "exec 3<>/dev/tcp/$HOST/$PORT" 2>/dev/null
}

echo "waiting for $HOST:$PORT (up to $MAX min), started $(date +%H:%M:%S)"
i=0
while [ "$i" -lt "$MAX" ]; do
    if port_open; then
        echo "=== PORT OPEN at $(date +%H:%M:%S) (after $i min) ==="
        # Open port is not the same as a working model, so actually predict.
        curl -s -o /tmp/_probe.json \
            -w "predict: HTTP %{http_code}  total=%{time_total}s\n" --max-time 20 \
            -X POST "http://$HOST:$PORT/predict" \
            -F "agent_idx=0" \
            -F "relative_goal_position=[0,10]" \
            -F "goal_position=[[0,10]]" \
            -F "remaining_time=[9.0]" \
            -F "current_velocity=[1,0]" \
            -F "previous_velocity=[1,0]" \
            -F "nearby_agents=[[0,0,0,0,0]]" \
            -F "nearby_dynamic_objects=[[0,0,0,0]]" \
            -F "group_rel_positions=[[]]" \
            -F "image_0=@$IMG" \
            -F "cur_img=@$IMG"
        head -c 300 /tmp/_probe.json
        echo
        exit 0
    fi
    i=$((i + 1))
    sleep 60
done
echo "=== still down after $MAX min ==="
exit 1
