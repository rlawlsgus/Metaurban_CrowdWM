"""Pick harness settings on evidence instead of taste.

Runs the same seeds under several harness configurations and reports success
rate and route completion for each. Only *harness* knobs are swept -- how the
policy's output is timed, tracked and given a goal. The benchmark itself
(scene difficulty, densities, max_lateral_dist, termination rules, which seeds
count) is held fixed, because moving those would make the numbers
incomparable with the published baselines.

    python sweep.py --seeds 8 --server http://163.152.162.171:8011/predict
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

# Round 1 (8 seeds, horizon 600) settled the goal distance and the reply rate:
#   goal  5m          RC 0.263   0% out_of_road
#   goal 10m          RC 0.234  17%
#   goal 20m          RC 0.184  33%
#   goal final        RC 0.160  50%
#   goal  5m, 25fps   RC 0.573   0%      <- and 25 is AnchorClientWM's own default
#   goal  5m, no bootstrap  RC 0.256     (the goal fix subsumed most of it)
# Every config hit the step cap with SR 0: the agent is not leaving the route,
# it is running out of time. Round 2 therefore sweeps speed, at the full 1000
# step horizon the benchmark actually uses.
BASE = ["--server-fps", "25", "--goal-mode", "lookahead", "--horizon", "1000"]

CONFIGS = [
    ("goal 5m, spd 2.5", BASE + ["--goal-lookahead", "5", "--max-speed", "2.5"]),
    ("goal 5m, spd 4.0", BASE + ["--goal-lookahead", "5", "--max-speed", "4.0"]),
    ("goal 5m, spd 5.5", BASE + ["--goal-lookahead", "5", "--max-speed", "5.5"]),
    ("goal 3m, spd 4.0", BASE + ["--goal-lookahead", "3", "--max-speed", "4.0"]),
    ("goal 8m, spd 4.0", BASE + ["--goal-lookahead", "8", "--max-speed", "4.0"]),
]


def run(task, server, seeds, extra, jsonl):
    cmd = [sys.executable, "-u", os.path.join(HERE, "eval_crowdwm.py"),
           "--task", task, "--server", server,
           "--start-seed", "0", "--num-episodes", str(seeds),
           "--log-every", str(seeds),
           "--episodes-jsonl", jsonl] + extra
    subprocess.run(cmd, cwd=HERE, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=False)

    rows = []
    if os.path.exists(jsonl):
        with open(jsonl) as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    real = [r for r in rows if not r["degenerate"]]
    if not real:
        return None
    return {
        "n": len(real),
        "SR": sum(r["is_success"] for r in real) / len(real),
        "RC": sum(r["route_completion"] for r in real) / len(real),
        "steps": sum(r["steps"] for r in real) / len(real),
        "out_of_road": sum(1 for r in real if "out_of_road" in r["reasons"]) / len(real),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://163.152.162.171:8011/predict")
    p.add_argument("--task", default="socialnav")
    p.add_argument("--seeds", type=int, default=8)
    args = p.parse_args()

    print("sweeping %d seeds per config on %s\n" % (args.seeds, args.task))
    print("  %-24s %4s %7s %7s %7s %10s" % ("config", "n", "SR", "RC", "steps", "out_of_rd"))
    print("  " + "-" * 64)

    results = []
    for name, extra in CONFIGS:
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tf:
            jsonl = tf.name
        try:
            m = run(args.task, args.server, args.seeds, extra, jsonl)
        finally:
            os.unlink(jsonl)
        if m is None:
            print("  %-24s (no usable episodes)" % name)
            continue
        results.append((m["SR"], m["RC"], name, m))
        print("  %-24s %4d %7.3f %7.3f %7.0f %9.0f%%"
              % (name, m["n"], m["SR"], m["RC"], m["steps"], 100 * m["out_of_road"]))
        sys.stdout.flush()

    if results:
        results.sort(reverse=True)   # success rate first, route completion breaks ties
        print("\n  best: %s  (SR %.3f, RC %.3f)"
              % (results[0][2], results[0][0], results[0][1]))


if __name__ == "__main__":
    main()
