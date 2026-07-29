"""Which seeds does a run still owe? Prints the gaps per task.

A chunk that segfaults takes its remaining seeds with it, so a run can finish
"successfully" with holes in the middle rather than a clean tail.
"""
import json
import os
import sys
from collections import defaultdict

LOGS = "/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval/logs"
EXPECTED = int(sys.argv[1]) if len(sys.argv) > 1 else 100
stamp = sys.argv[2] if len(sys.argv) > 2 else "20260727_170315"

for task in ("socialnav", "pointnav"):
    path = os.path.join(LOGS, "%s_%s.jsonl" % (task, stamp))
    if not os.path.exists(path):
        print("%-10s (no jsonl)" % task)
        continue
    seeds = defaultdict(int)
    with open(path) as fh:
        for line in fh:
            if line.strip():
                seeds[json.loads(line)["seed"]] += 1
    missing = [s for s in range(EXPECTED) if s not in seeds]
    dupes = {s: n for s, n in seeds.items() if n > 1}
    print("%-10s have=%d  missing=%d %s" % (task, len(seeds), len(missing), missing))
    if dupes:
        print("           replayed seeds (jam retries): %s" % sorted(dupes))
    if missing:
        runs, start = [], missing[0]
        for a, b in zip(missing, missing[1:] + [None]):
            if b != (a + 1 if a is not None else None):
                runs.append((start, a))
                start = b
        print("           contiguous gaps: %s"
              % ", ".join("%d..%d (%d)" % (a, b, b - a + 1) for a, b in runs))
