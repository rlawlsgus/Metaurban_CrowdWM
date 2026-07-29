"""Why is SNS so high? Take the formula apart.

Our SNS mirrors RL/PointNav/eval_ppo.py:

    SNS = 1 - non_compliant_steps / episode_length

It is a *ratio over steps*, so it depends on the denominator as much as on the
behaviour. This prints both halves per episode group.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from merge_episodes import load, outlier_reason  # noqa: E402


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


for path in sys.argv[1:]:
    rows = [r for r in load([path]) if outlier_reason(r) is None]
    if not rows:
        continue
    real = [r for r in rows if not r["degenerate"]]

    lens = [r["episode_length"] for r in real]
    nc = [r["not_comply"] for r in real]
    sns = [1 - r["not_comply"] / max(1, r["episode_length"]) for r in real]

    print("=== %s : %d scored, non-degenerate ===" % (rows[0]["task"], len(real)))
    print("  episode length   mean %7.0f   median %6.0f   max %6.0f steps"
          % (mean(lens), sorted(lens)[len(lens) // 2], max(lens)))
    print("  non-compliant    mean %7.2f   median %6.0f   max %6.0f steps"
          % (mean(nc), sorted(nc)[len(nc) // 2], max(nc)))
    print("  -> SNS           mean %7.4f" % mean(sns))
    print()
    print("  what SNS would be at the same behaviour but a shorter episode:")
    for cap in (100, 250, 500, 1000):
        # Same non-compliant step count, denominator capped: an upper bound on
        # how much of the score is the long denominator rather than the policy.
        capped = [1 - r["not_comply"] / min(cap, max(1, r["episode_length"]))
                  for r in real]
        print("     denominator capped at %5d steps -> SNS %.4f" % (cap, mean(capped)))
    print()
