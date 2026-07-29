"""Is the policy steering badly, or is the harness failing to follow it?

SR near zero with almost every episode ending in `out_of_road` has three
possible causes, and they need different fixes:

  A. the server returns nonsense trajectories
  B. the trajectories are fine but point away from the route
  C. the trajectories are fine and the pure-pursuit controller fails to track
     them (wrong gains, wrong speed, saturated steering)

This traces one episode and prints, at every replan, what the plan asked for and
what the agent actually did, so the three are distinguishable at a glance.

    python trace_episode.py --seed 1 --server http://163.152.162.171:8011/predict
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


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://163.152.162.171:8011/predict")
    p.add_argument("--task", default="socialnav")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--goal-mode", default=None)
    p.add_argument("--max-speed", type=float, default=None)
    p.add_argument("--lookahead", type=float, default=None)
    p.add_argument("--goal-lookahead", type=float, default=None)
    p.add_argument("--bootstrap-speed", type=float, default=None)
    p.add_argument("--server-fps", type=float, default=None)
    args = p.parse_args()

    argv = ["--task", args.task, "--server", args.server]
    if args.goal_mode:
        argv += ["--goal-mode", args.goal_mode]
    if args.max_speed:
        argv += ["--max-speed", str(args.max_speed)]
    if args.lookahead:
        argv += ["--lookahead", str(args.lookahead)]
    if args.goal_lookahead:
        argv += ["--goal-lookahead", str(args.goal_lookahead)]
    if args.bootstrap_speed is not None:
        argv += ["--bootstrap-speed", str(args.bootstrap_speed)]
    if args.server_fps:
        argv += ["--server-fps", str(args.server_fps)]
    ns = E.parse_args(argv)

    env = E.make_env(ns)
    try:
        env.reset(seed=args.seed)
        agent = env.agents["default_agent"]
        frame = Frame(mode=ns.frame)
        planner = WMPlanner(
            WMClient(args.server, timeout=ns.timeout),
            ThirdPersonCam(env.engine, width=ns.image_width, height=ns.image_height),
            frame, SceneReader(env, frame),
            PurePursuit(lookahead=ns.lookahead, max_steer_rad=ns.max_steer_rad,
                        speed_kp=ns.speed_kp, max_speed=ns.max_speed),
            env_dt=env.config["physics_world_step_size"] * env.config["decision_repeat"],
            replan_period=ns.replan_period,
            goal_mode=ns.goal_mode, goal_lookahead=ns.goal_lookahead,
            server_fps=ns.server_fps, bootstrap_speed=ns.bootstrap_speed)
        planner.reset(agent)

        traj = agent.navigation.reference_trajectory
        print("route length %.1f m   max_lateral_dist %.1f m   goal_mode %s"
              % (traj.length, ns.max_lateral_dist, ns.goal_mode))
        print()
        print("  step | plan_len plan_spd | plan_bearing goal_bearing route_bearing "
              "| actual_move heading | lateral | steer thr")
        print("  " + "-" * 108)

        prev_calls = -1
        last_pos = (float(agent.position[0]), float(agent.position[1]))
        for step in range(args.steps):
            action = planner.act(agent)

            if planner.num_calls != prev_calls:
                prev_calls = planner.num_calls
                px, py = float(agent.position[0]), float(agent.position[1])
                heading = float(agent.heading_theta)

                if planner.path:
                    ex, ey = planner.path[-1]
                    plan_len = math.hypot(ex - px, ey - py)
                    plan_bearing = math.degrees(wrap(math.atan2(ey - py, ex - px) - heading))
                else:
                    plan_len, plan_bearing = 0.0, float("nan")

                gx, gy = goal_position(agent, planner.goal_mode, planner.goal_lookahead)
                goal_bearing = math.degrees(wrap(math.atan2(gy - py, gx - px) - heading))

                long_now, lat_now = traj.local_coordinates(agent.position)
                rx, ry = traj.position(min(traj.length, long_now + 5.0), 0.0)
                route_bearing = math.degrees(wrap(math.atan2(ry - py, rx - px) - heading))

                moved = math.hypot(px - last_pos[0], py - last_pos[1])
                last_pos = (px, py)

                print("  %5d | %7.2fm %7.2f | %+12.0f %+12.0f %+13.0f | %10.2fm %7.0f "
                      "| %7.2f | %+5.2f %+4.2f"
                      % (step, plan_len, planner.plan_speed,
                         plan_bearing, goal_bearing, route_bearing,
                         moved, math.degrees(heading),
                         lat_now, action[0], action[1]))

            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                reasons = [k for k in ("arrive_dest", "out_of_road", "crash_human",
                                       "crash_object", "crash_vehicle", "max_step")
                           if info.get(k)]
                print("\n  ended at step %d: %s  route_completion=%.2f"
                      % (step, ",".join(reasons) or "?", info.get("route_completion", 0)))
                break

        print("\nlegend: bearings are relative to the agent's heading, degrees.")
        print("  plan_bearing ~ goal_bearing  -> the policy is steering toward its goal")
        print("  goal_bearing far from route_bearing -> the goal is pulling it off-route")
        print("  lateral growing past max_lateral_dist -> that is the out_of_road failure")
    finally:
        env.close()


if __name__ == "__main__":
    main()
