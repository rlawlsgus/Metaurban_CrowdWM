#!/usr/bin/env bash
# Print whatever the gate smoke has produced, then stop everything.
J=/tmp/gate_smoke.jsonl
if [ -s "$J" ]; then
    python3 - "$J" <<'PY'
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    print("seed %2d  steps %4d  cost_raw %2.0f (ev %s) | gated %s (ev %s) | gaps %s"
          % (r["seed"], r["steps"], r["cost"], r.get("contact_events"),
             r.get("cost_gated"), r.get("contact_events_gated"),
             r.get("flag_gaps")))
PY
else
    echo "(no completed episodes yet)"
fi
bash "$(dirname "$0")/_stop.sh"
