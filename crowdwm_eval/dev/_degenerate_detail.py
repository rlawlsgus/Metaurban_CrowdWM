"""What exactly are the degenerate routes, and what do they contribute?"""
import json
import sys
from collections import Counter

MIN_ROUTE_LEN = 2.0

for path in sys.argv[1:]:
    rows = []
    seen = {}
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["task"], r["seed"])
            if key in seen:
                rows[seen[key]] = r
            else:
                seen[key] = len(rows)
                rows.append(r)

    task = rows[0]["task"]
    deg = [r for r in rows if r["route_len"] < MIN_ROUTE_LEN]
    real = [r for r in rows if r["route_len"] >= MIN_ROUTE_LEN]
    print("=== %s (%d episodes recorded) ===" % (task, len(rows)))
    print("  degenerate (route < %.0f m): %d" % (MIN_ROUTE_LEN, len(deg)))
    print("    route lengths      : %s" % sorted(Counter(round(r["route_len"], 2)
                                                         for r in deg).items()))
    print("    steps taken        : %s" % sorted(Counter(r["steps"] for r in deg).items()))
    print("    all scored success : %s" % all(r["is_success"] for r in deg))
    print("    seeds              : %s" % sorted(r["seed"] for r in deg))
    print("  real routes: %d, successes %d (%.3f), median length %.1f m"
          % (len(real), sum(r["is_success"] for r in real),
             sum(r["is_success"] for r in real) / max(1, len(real)),
             sorted(r["route_len"] for r in real)[len(real) // 2]))
    print()
