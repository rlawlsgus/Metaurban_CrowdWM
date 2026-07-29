"""Metrics on the scored set, with and without `stalled` episodes.

`stalled` is our own termination -- it exists only because --horizon 0 removed
MetaUrban's max_step, and something has to end an episode that stops making
progress. Dropping those episodes drops mostly failures, so the split is shown
side by side rather than as a single number.

    python dev/_stalled_split.py logs/socialnav_20260729_153645.jsonl
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from merge_episodes import load, metrics, outlier_reason  # noqa: E402


def show(label, m):
    if m is None:
        print("  %-30s (none)" % label)
        return
    print("  %-30s n=%3d  SR=%.3f  SPL=%.3f  SNS=%.3f  CC=%.2f  RC=%.3f"
          % (label, m["episodes"], m["SR"], m["SPL"], m["SNS"],
             m["CC"], m["RouteCompletion"]))


for path in sys.argv[1:]:
    rows = load([path])
    scored = [r for r in rows if outlier_reason(r) is None]
    if not scored:
        print("%s: nothing scored yet" % path)
        continue

    stalled = [r for r in scored if "stalled" in (r["reasons"] or ["stalled"])
               or not r["reasons"]]
    kept = [r for r in scored if r not in stalled]

    print("=== %s : %d scored (of %d recorded) ===" % (scored[0]["task"], len(scored), len(rows)))
    show("scored (all)", metrics(scored))
    show("scored, excl. stalled", metrics(kept))
    print()
    print("  stalled: %d of %d scored (%.0f%%), successes among them %d"
          % (len(stalled), len(scored), 100.0 * len(stalled) / len(scored),
             sum(r["is_success"] for r in stalled)))
    print()
