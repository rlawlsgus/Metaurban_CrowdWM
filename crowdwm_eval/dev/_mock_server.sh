#!/usr/bin/env bash
# Starts CrowdWM's constant-velocity mock server so the full loop can be
# exercised without the real inference server. Port defaults to 8000.
PORT="${1:-8000}"
pkill -f "mock_server.py $PORT" >/dev/null 2>&1
sleep 1
nohup python3 /mnt/d/Users/iiixr/Documents/GitHub/CrowdWM/Eval/mock_server.py "$PORT" \
    > /tmp/mock_server_$PORT.log 2>&1 &
sleep 2
curl -s -o /dev/null -w "mock server on :$PORT -> http_code=%{http_code}\n" \
    -X POST "http://127.0.0.1:$PORT/predict"
