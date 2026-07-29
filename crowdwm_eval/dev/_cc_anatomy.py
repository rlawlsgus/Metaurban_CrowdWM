"""Why is Cumulative Cost high?

CC is an absolute count of contact-steps per episode, not a rate. Anything that
makes an episode longer or keeps it running through bad territory raises it
without the policy behaving any differently. This separates those effects:

  - how CC scales with episode length
  - CC per 1000 steps, which is what makes runs of different length comparable
  - how concentrated CC is (a few bad episodes vs a broad tax)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from merge_episodes import load, outlier_reason  # noqa: E402


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def show_fields(r):
    print("  record fields: %s" % ", ".join(sorted(k for k in r if not k.startswith("_"))))


for path in sys.argv[1:]:
    rows = [r for r in load([path]) if outlier_reason(r) is None]
    if not rows:
        continue
    task = rows[0]["task"]
    real = [r for r in rows if not r["degenerate"]]

    print("=== %s : %d scored, %d non-degenerate ===" % (task, len(rows), len(real)))
    show_fields(rows[0])
    print()

    costs = [r["cost"] for r in real]
    lens = [r["episode_length"] for r in real]
    print("  CC (mean over scored, incl. degenerate) = %.2f" % mean([r["cost"] for r in rows]))
    print("  CC over non-degenerate only             = %.2f" % mean(costs))
    print("  mean episode length                     = %.0f steps" % mean(lens))
    print("  CC per 1000 steps                       = %.2f"
          % (1000.0 * sum(costs) / sum(lens)))
    print()

    # Is cost a broad tax or a few disasters?
    ordered = sorted(costs, reverse=True)
    total = sum(ordered) or 1
    print("  zero-cost episodes            %d of %d (%.0f%%)"
          % (sum(1 for c in costs if c == 0), len(costs),
             100.0 * sum(1 for c in costs if c == 0) / len(costs)))
    print("  top 5 episodes hold           %.0f%% of all cost  (%s)"
          % (100.0 * sum(ordered[:5]) / total,
             ", ".join("%.0f" % c for c in ordered[:5])))
    print("  median / mean / max cost      %.0f / %.2f / %.0f"
          % (ordered[len(ordered) // 2], mean(costs), ordered[0]))
    print()

    # Cost against episode length, in quartiles of length.
    by_len = sorted(real, key=lambda r: r["episode_length"])
    q = max(1, len(by_len) // 4)
    print("  %-22s %6s %10s %12s" % ("episode length band", "n", "mean cost", "cost/1000st"))
    for i in range(0, len(by_len), q):
        band = by_len[i:i + q]
        if not band:
            continue
        bl = [r["episode_length"] for r in band]
        bc = [r["cost"] for r in band]
        print("  %5.0f - %5.0f steps      %6d %10.2f %12.2f"
              % (min(bl), max(bl), len(band), mean(bc),
                 1000.0 * sum(bc) / max(1, sum(bl))))
    print()
