"""How much of CC comes from which kind of episode?

`stalled` episodes run for hundreds of steps without progressing, and cost
accrues per step of contact, so the worry is that they dominate the mean. This
groups the per-episode cost by termination reason and shows what CC would be
without each group.

    python dev/_cc_breakdown.py logs/socialnav_20260729_153645.jsonl
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from merge_episodes import load, outlier_reason  # noqa: E402


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


for path in sys.argv[1:]:
    rows = load([path])
    scored = [r for r in rows if outlier_reason(r) is None]
    if not scored:
        print("%s: nothing scored yet" % path)
        continue

    task = scored[0]["task"]
    print("=== %s: %d scored episodes (of %d recorded) ===" % (task, len(scored), len(rows)))

    groups = defaultdict(list)
    for r in scored:
        groups[",".join(r["reasons"]) or "stalled/other"].append(r)

    total_cost = sum(r["cost"] for r in scored)
    print("  CC (mean over scored) = %.2f   total cost = %.0f" % (mean([r["cost"] for r in scored]), total_cost))
    print()
    print("  %-34s %5s %9s %8s %8s %8s %9s"
          % ("termination", "n", "cost sum", "mean", "median", "max", "% of CC"))
    print("  " + "-" * 88)
    for key in sorted(groups, key=lambda k: -sum(r["cost"] for r in groups[k])):
        g = groups[key]
        costs = sorted(r["cost"] for r in g)
        s = sum(costs)
        print("  %-34s %5d %9.0f %8.2f %8.2f %8.0f %8.0f%%"
              % (key, len(g), s, mean(costs), costs[len(costs) // 2], costs[-1],
                 100.0 * s / total_cost if total_cost else 0))

    stalled = [r for r in scored if "stalled" in (r["reasons"] or ["stalled"]) or not r["reasons"]]
    rest = [r for r in scored if r not in stalled]
    print()
    print("  CC including everything      %.2f  (n=%d)" % (mean([r["cost"] for r in scored]), len(scored)))
    print("  CC excluding stalled         %.2f  (n=%d)" % (mean([r["cost"] for r in rest]), len(rest)))
    print()

    # Is the per-episode cost actually bounded by --cc-limit?
    over = [r for r in scored if r["cost"] > 10]
    print("  episodes with cost > 10 (the --cc-limit): %d" % len(over))
    if over:
        print("    %s" % sorted(round(r["cost"], 1) for r in over)[-8:])
    print("  longest stalled episode: %d steps, cost %.0f"
          % max(((r["steps"], r["cost"]) for r in stalled), default=(0, 0)))
    print()
