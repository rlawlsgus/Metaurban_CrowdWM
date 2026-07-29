"""Print the exact multipart payload the harness POSTs to /predict.

Intercepts requests.post, so what you see is what goes on the wire -- no
re-derivation, no drift from the real code path. Needs no server.

    python dump_payload.py [--task socialnav] [--seed 1] [--warmup 40] [--calls 2]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import requests  # noqa: E402

import eval_crowdwm as E  # noqa: E402
from bridge import Frame, PurePursuit, SceneReader, ThirdPersonCam, WMPlanner  # noqa: E402
from wm_client import WMClient  # noqa: E402

CAPTURED = []


class FakeResponse:
    """Constant-velocity reply, just enough to keep the planner running."""
    status_code = 200

    def raise_for_status(self):
        pass

    def json(self):
        return {"outputs": [[[0.048 * (i + 1), 0.0] for i in range(20)]],
                "latency_sec": 0.0}


def fake_post(url, data=None, files=None, timeout=None):
    CAPTURED.append({"url": url, "data": data, "files": files})
    return FakeResponse()


def describe(call, index):
    data = call["data"]
    print("=" * 72)
    print("POST %s   (call #%d)" % (call["url"], index))
    print("=" * 72)
    print("\n-- multipart text fields --")
    for key in ("agent_idx", "num_samples", "remaining_time",
                "relative_goal_position", "goal_position",
                "current_velocity", "previous_velocity",
                "group_rel_positions"):
        print("  %-24s %s" % (key, data[key]))

    for key, cols in (("nearby_agents", "dx, dz, dvx, dvz, same_group"),
                      ("nearby_dynamic_objects", "dx, dz, dvx, dvz")):
        rows = json.loads(data[key])
        print("\n  %s  (%d rows: %s)" % (key, len(rows), cols))
        for i, row in enumerate(rows):
            filled = any(abs(v) > 1e-9 for v in row)
            print("    [%d] %-46s %s" % (
                i, "[" + ", ".join("%7.3f" % v for v in row) + "]",
                "" if filled else "<- zero pad"))

    print("\n-- multipart file fields --")
    for name, (filename, blob, mime) in call["files"].items():
        print("  %-24s %s  %s  %d bytes" % (name, filename, mime, len(blob)))


def census(env, agent, scene):
    """What is actually in the scene, and does SceneReader classify it?

    All-zero neighbour rows are either "nobody is nearby" or "the classifier
    missed everyone" -- and those mean very different things for the benchmark.
    """
    import math
    from collections import Counter
    import bridge

    objs = env.engine.get_objects()
    kinds = Counter(type(o).__name__ for o in objs.values())
    print("scene objects (%d total), top classes:" % len(objs))
    for name, n in kinds.most_common(12):
        print("    %-34s %4d" % (name, n))

    ex, ey = float(agent.position[0]), float(agent.position[1])
    peds, vehs = scene._others(agent)
    print("\nSceneReader classified: %d pedestrian-like, %d vehicle-like"
          % (len(peds), len(vehs)))

    def nearest(group, label, radius):
        if not group:
            print("  %s: none classified" % label)
            return
        ds = sorted(math.hypot(float(o.position[0]) - ex, float(o.position[1]) - ey)
                    for o in group)
        within = sum(1 for d in ds if d <= radius)
        print("  %s: nearest %.1f m, %d within %.0f m radius, distances %s"
              % (label, ds[0], within, radius,
                 " ".join("%.1f" % d for d in ds[:8])))

    nearest(peds, "pedestrians", bridge.NEARBY_AGENT_RADIUS)
    nearest(vehs, "vehicles   ", bridge.NEARBY_DYNAMIC_RADIUS)
    print()


def neighbour_occupancy():
    """How often does the social channel carry anything at all?

    CrowdWM's 7 m / 15 m radii come from dense Unity crowd scenes. MetaUrban
    spreads ~20 pedestrians over a much larger map, so the rows can stay
    zero-padded for most of an episode -- which would starve exactly the part of
    the policy this benchmark is meant to exercise.
    """
    if not CAPTURED:
        return
    def occupied(call, key):
        return any(any(abs(v) > 1e-9 for v in row)
                   for row in json.loads(call["data"][key]))

    n = len(CAPTURED)
    a = sum(1 for c in CAPTURED if occupied(c, "nearby_agents"))
    d = sum(1 for c in CAPTURED if occupied(c, "nearby_dynamic_objects"))
    print("neighbour occupancy over %d calls:" % n)
    print("    nearby_agents non-empty          %3d/%d  (%.0f%%)" % (a, n, 100.0 * a / n))
    print("    nearby_dynamic_objects non-empty %3d/%d  (%.0f%%)" % (d, n, 100.0 * d / n))
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["pointnav", "socialnav"], default="socialnav")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--warmup", type=int, default=40,
                   help="steps to drive before dumping, so neighbours exist")
    p.add_argument("--calls", type=int, default=2)
    args = p.parse_args()

    ns = E.parse_args(["--task", args.task])
    env = E.make_env(ns)
    requests.post = fake_post
    try:
        env.reset(seed=args.seed)
        agent = env.agents["default_agent"]
        frame = Frame(mode=ns.frame)
        planner = WMPlanner(
            WMClient("http://dump/predict"),
            ThirdPersonCam(env.engine, width=ns.image_width, height=ns.image_height),
            frame, SceneReader(env, frame), PurePursuit(),
            env_dt=env.config["physics_world_step_size"] * env.config["decision_repeat"],
            replan_period=ns.replan_period,
            goal_lookahead=ns.goal_lookahead,
        )
        planner.reset(agent)
        for step in range(args.warmup):
            _, _, terminated, truncated, _ = env.step(planner.act(agent))
            if terminated or truncated:
                print("episode ended at step %d" % step)
                break

        print("\nego: pos=(%.2f, %.2f)  heading=%.3f rad  speed=%.2f m/s\n"
              % (agent.position[0], agent.position[1],
                 agent.heading_theta, agent.speed))
        census(env, agent, planner.scene)
        neighbour_occupancy()
        # Show the most recent calls -- the early ones are still at the spawn.
        base = max(0, len(CAPTURED) - args.calls)
        for i, call in enumerate(CAPTURED[base:]):
            describe(call, base + i + 1)
    finally:
        env.close()


if __name__ == "__main__":
    main()
