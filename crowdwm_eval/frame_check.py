"""Pick the MetaUrban <-> CrowdWM coordinate mapping empirically.

There are eight candidate planar mappings (swap-or-not x two sign flips). All
are self-consistent -- the state goes out in the mapping and the trajectory
comes back in the same one -- so a wrong choice does not error, it just makes
the policy walk the wrong way. Four of them are mirrored relative to the other
four, which is the failure that matters: it reverses which side the agent passes
people on.

The test: at several real states, ask the server for a plan under every mapping,
convert the reply back to world coordinates, and measure the angle between the
resulting displacement and the true world direction to the goal. A goal-seeking
policy should point roughly at the goal, so the mapping with the smallest mean
angular error is the right one. A mapping that is consistently ~180 or ~90
degrees off is telling you exactly how it is rotated.

    python frame_check.py --server http://163.152.162.171:8011/predict
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_crowdwm as E  # noqa: E402
from bridge import (Frame, PurePursuit, SceneReader, ThirdPersonCam,  # noqa: E402
                    WMPlanner, goal_position)
from wm_client import WMClient  # noqa: E402

CANDIDATES = [(m, fx, fz)
              for m in ("unity", "direct")
              for fx in (False, True)
              for fz in (False, True)]


def label(mode, fx, fz):
    return "%-6s flip_x=%d flip_z=%d" % (mode, fx, fz)


def angle_error(planner, agent, frame):
    """|angle| between the plan's net displacement and the direction to goal."""
    state = planner._state(agent)
    png = planner.camera.capture_png(agent)
    traj = planner.client.predict(png, state)[0]
    if not traj:
        return None
    dx, dy = frame.from_model(float(traj[-1][0]), float(traj[-1][1]))
    if math.hypot(dx, dy) < 1e-4:
        return None

    px, py = float(agent.position[0]), float(agent.position[1])
    gx, gy = goal_position(agent, planner.goal_mode, planner.goal_lookahead)
    err = math.atan2(dy, dx) - math.atan2(gy - py, gx - px)
    return abs((err + math.pi) % (2 * math.pi) - math.pi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://163.152.162.171:8011/predict")
    p.add_argument("--task", default="socialnav")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--stride", type=int, default=12, help="env steps between samples")
    args = p.parse_args()

    ns = E.parse_args(["--task", args.task, "--server", args.server])
    env = E.make_env(ns)
    try:
        env.reset(seed=args.seed)
        agent = env.agents["default_agent"]
        camera = ThirdPersonCam(env.engine, width=ns.image_width, height=ns.image_height)
        client = WMClient(args.server, timeout=ns.timeout)

        planners = {}
        for mode, fx, fz in CANDIDATES:
            fr = Frame(mode, flip_x=fx, flip_z=fz)
            planners[(mode, fx, fz)] = (fr, WMPlanner(
                client, camera, fr, SceneReader(env, fr), PurePursuit(),
                replan_period=10 ** 9,          # never auto-replan; we drive it
                goal_mode=ns.goal_mode, goal_lookahead=ns.goal_lookahead))

        for _, pl in planners.values():
            pl.reset(agent)

        errors = {k: [] for k in planners}
        drive = planners[("unity", False, False)][1]
        drive.replan_period = 8

        for s in range(args.samples):
            for key, (fr, pl) in planners.items():
                e = angle_error(pl, agent, fr)
                if e is not None:
                    errors[key].append(e)
            # advance the episode with the default mapping so the states differ
            for _ in range(args.stride):
                _, _, term, trunc, _ = env.step(drive.act(agent))
                if term or trunc:
                    break
            print("  sampled state %d/%d" % (s + 1, args.samples))

        print("\nmean |angle to goal| per mapping (lower is better):")
        rows = []
        for key, errs in errors.items():
            if errs:
                rows.append((sum(errs) / len(errs), key, len(errs)))
        rows.sort()
        for mean, key, n in rows:
            print("  %-28s %6.1f deg   (n=%d)%s"
                  % (label(*key), math.degrees(mean), n,
                     "   <- best" if (mean, key, n) == rows[0] else ""))
    finally:
        env.close()


if __name__ == "__main__":
    main()
