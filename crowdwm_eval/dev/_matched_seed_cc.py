"""Did CC really go up, or is the partial run just a different seed mix?

A mid-run average covers only the seeds finished so far. Comparing it against a
full 100-seed run compares different populations. This restricts both runs to
the seeds present in BOTH and compares episode by episode.

    python dev/_matched_seed_cc.py logs/pointnav_20260730_085754.jsonl \
                                   logs/pointnav_20260729_231113.jsonl
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from merge_episodes import load, outlier_reason  # noqa: E402


def by_seed(path):
    rows = {}
    for r in load([path]):
        if outlier_reason(r) is None:
            rows[r["seed"]] = r
    return rows


new = by_seed(sys.argv[1])
old = by_seed(sys.argv[2])
common = sorted(set(new) & set(old))
print("matched seeds: %d  (%s%s)" % (len(common), common[:20],
                                     "..." if len(common) > 20 else ""))
if not common:
    sys.exit(0)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


print()
print("  %-28s %10s %10s" % ("", "new(h1500)", "old(h=inf)"))
for label, key in (("CC (contact-steps)", "cost"),
                   ("CC (events)", "contact_events"),
                   ("steps", "steps"),
                   ("SR", "is_success")):
    print("  %-28s %10.2f %10.2f"
          % (label, mean([new[s].get(key) or 0 for s in common]),
             mean([old[s].get(key) or 0 for s in common])))

print()
print("  per-seed cost (new vs old):")
print("  seed  steps_n cost_n ev_n | steps_o cost_o ev_o | reasons_new")
for s in common:
    n, o = new[s], old[s]
    marker = "  <-- worse" if n["cost"] > o["cost"] else ""
    print("  %4d  %6d %6.0f %4s | %6d %6.0f %4s | %s%s"
          % (s, n["steps"], n["cost"], n.get("contact_events"),
             o["steps"], o["cost"], o.get("contact_events"),
             ",".join(n["reasons"]) or "?", marker))

print()
print("  contact types in the new run (matched seeds only):")
agg = {}
for s in common:
    for kind, cnt in (new[s].get("crash_steps") or {}).items():
        if cnt:
            agg[kind] = agg.get(kind, 0) + cnt
for kind, cnt in sorted(agg.items(), key=lambda kv: -kv[1]):
    print("    %-18s %d steps" % (kind, cnt))
