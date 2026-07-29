"""Round 3: pick the goal schedule now that we know what the server reads.

Probing the live server (scratchpad/probe*.py) showed its reply is a function of
the goal vector and the image only -- `current_velocity`, `previous_velocity`,
`remaining_time`, `nearby_agents` and `nearby_dynamic_objects` are parsed and
echoed back but do not move the output at all. It answers with one of ~100
discrete anchor trajectories, and which one it picks is driven mostly by the
goal's bearing and distance:

    |goal| >= 8 m  -> anchor 63, 2.31 m over 0.76 s  = 3.03 m/s
    |goal| 2..5 m  -> anchor 17, 2.08 m              = 2.74 m/s
    |goal| 1 m     -> anchor 72, 1.36 m              = 1.78 m/s

So the goal schedule is the whole ballgame, and short goals cost speed. This
sweeps it against the seeds that actually discriminated in the 45-episode run:
four the old settings solved, four it stalled or drove off the route on.

    python sweep_goal.py --server http://163.152.162.171:8011/predict
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

# Seeds 1..8 (seed 3 is degenerate and drops out). Under the old settings 1, 4
# and 7 succeeded, 6 and 9 burned the full 6000 steps, 5 and 8 left the route
# early -- so the set discriminates, and being contiguous it runs in one
# process per config instead of paying a 45 s cold start per episode.
START_SEED = 1
N_SEEDS = 8
SEEDS = list(range(START_SEED, START_SEED + N_SEEDS))

BASE = ["--server-fps", "25", "--horizon", "0", "--max-steps", "1500",
        "--stall-steps", "400", "--keep-degenerate"]

CONFIGS = [
    ("old: rolling 5m",      ["--goal-mode", "lookahead", "--goal-lookahead", "5",
                              "--max-speed", "4.0"]),
    ("waypoint 8m",          ["--goal-mode", "waypoint", "--goal-lookahead", "8",
                              "--max-speed", "4.0"]),
    ("waypoint 12m",         ["--goal-mode", "waypoint", "--goal-lookahead", "12",
                              "--max-speed", "4.0"]),
    ("waypoint 16m",         ["--goal-mode", "waypoint", "--goal-lookahead", "16",
                              "--max-speed", "4.0"]),
    ("waypoint 12m replan4", ["--goal-mode", "waypoint", "--goal-lookahead", "12",
                              "--max-speed", "4.0", "--replan-period", "4"]),
]


def run(task, server, extra, jsonl, log_path):
    # Keep the child's output. The first version of this sweep sent it to
    # /dev/null, and when a router blip wedged a run there was no record of
    # whether the server calls had been failing.
    with open(log_path, "w") as log:
        subprocess.run(
            [sys.executable, "-u", os.path.join(HERE, "eval_crowdwm.py"),
             "--task", task, "--server", server,
             "--start-seed", str(START_SEED), "--num-episodes", str(N_SEEDS),
             "--log-every", "1", "--episodes-jsonl", jsonl] + BASE + extra,
            cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=False)

    rows = []
    if os.path.exists(jsonl):
        with open(jsonl) as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
    real = [r for r in rows if not r["degenerate"]]
    if not real:
        return None
    n = len(real)
    return {
        "n": n,
        "SR": sum(r["is_success"] for r in real) / n,
        # the number the published baselines are quoted at
        "SR1000": sum(r["is_success"] and r["steps"] <= 1000 for r in real) / n,
        "RC": sum(r["route_completion"] for r in real) / n,
        "speed": sum(r["distance"] / (r["steps"] * 0.1) for r in real) / n,
        "steps": sum(r["steps"] for r in real) / n,
        "stall": sum(1 for r in real if "stalled" in r["reasons"]) / n,
        "out": sum(1 for r in real if "out_of_road" in r["reasons"]) / n,
        # Non-zero means some episodes ran on stale plans: the comparison is
        # not clean and the config should be re-measured.
        "fails": sum(r.get("server_failures", 0) for r in real),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://163.152.162.171:8011/predict")
    p.add_argument("--task", default="socialnav")
    p.add_argument("--only", nargs="*", default=None,
                   help="config names to run, for resuming a sweep that was "
                        "interrupted rather than repeating the clean ones")
    args = p.parse_args()

    configs = [c for c in CONFIGS if not args.only or c[0] in args.only]
    logdir = os.path.join(HERE, "logs")
    os.makedirs(logdir, exist_ok=True)

    print("goal-schedule sweep on %s, seeds %s\n" % (args.task, SEEDS))
    print("  %-24s %3s %7s %8s %7s %7s %7s %7s %7s %6s"
          % ("config", "n", "SR", "SR@1000", "RC", "m/s", "steps", "stall", "out", "fails"))
    print("  " + "-" * 91)

    results = []
    for name, extra in configs:
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tf:
            jsonl = tf.name
        slug = name.replace(" ", "_").replace(":", "")
        log_path = os.path.join(logdir, "sweep_goal_%s.log" % slug)
        try:
            m = run(args.task, args.server, extra, jsonl, log_path)
        finally:
            os.unlink(jsonl)
        if m is None:
            print("  %-24s (no usable episodes -- see %s)" % (name, os.path.basename(log_path)))
            continue
        if not m["fails"]:
            results.append((m["SR1000"], m["RC"], name))
        print("  %-24s %3d %7.3f %8.3f %7.3f %7.2f %7.0f %6.0f%% %6.0f%% %6d%s"
              % (name, m["n"], m["SR"], m["SR1000"], m["RC"], m["speed"],
                 m["steps"], 100 * m["stall"], 100 * m["out"], m["fails"],
                 "  <- DEGRADED, excluded" if m["fails"] else ""))
        sys.stdout.flush()

    if results:
        results.sort(reverse=True)
        print("\n  best: %s  (SR@1000 %.3f, RC %.3f)"
              % (results[0][2], results[0][0], results[0][1]))


if __name__ == "__main__":
    main()
