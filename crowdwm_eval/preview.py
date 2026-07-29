"""Look at the benchmark environment without the CrowdWM server running.

Drives the ego agent along MetaUrban's own reference trajectory with the same
pure-pursuit controller the real harness uses, and dumps exactly the frames the
policy would be fed — the 256x128 third-person back view — plus an optional
wider "director" view for context.

    # dump the policy's view for one episode
    python preview.py --seed 0 --steps 300 --out-dir preview_out

    # same, but also pop up MetaUrban's own window (WSLg)
    python preview.py --use-render

    # sweep camera rigs to pick distance/height/pitch
    python preview.py --contact-sheet preview_out/rigs.png

Nothing here talks to the inference server, so it is the right thing to run
first: if these frames look wrong, the benchmark numbers would be meaningless.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import eval_crowdwm as E  # noqa: E402
from bridge import PurePursuit, ThirdPersonCam, goal_position  # noqa: E402


def reference_path(agent, ahead=12.0, step=1.0):
    """Waypoints along MetaUrban's own route — a stand-in for a WM plan."""
    traj = agent.navigation.reference_trajectory
    if traj is None:
        return []
    long_now, _ = traj.local_coordinates(agent.position)
    pts = []
    d = 0.0
    while d <= ahead:
        p = traj.position(min(traj.length, long_now + d), 0.0)
        pts.append((float(p[0]), float(p[1])))
        d += step
    return pts


def build_args(args):
    """Reuse eval_crowdwm's config plumbing, overridden with preview settings."""
    ns = E.parse_args([
        "--task", args.task,
        "--image-width", str(args.image_width),
        "--image-height", str(args.image_height),
        "--render-scale", str(args.render_scale),
        "--cam-distance", str(args.cam_distance),
        "--cam-height", str(args.cam_height),
        "--cam-pitch", str(args.cam_pitch),
    ] + (["--traffic-density", str(args.traffic_density)]
         if args.traffic_density is not None else []))
    ns.use_render = args.use_render
    ns.horizon = args.steps
    ns.start_seed = args.seed
    return ns


def make_cam(env, ns, width, height, distance, cam_height, pitch):
    return ThirdPersonCam(
        env.engine, width=width, height=height,
        distance=distance, height_offset=cam_height, pitch=pitch,
        render_scale=ns.render_scale,
    )


def run_episode(args):
    import cv2

    ns = build_args(args)
    env = E.make_env(ns)
    os.makedirs(args.out_dir, exist_ok=True)

    try:
        env.reset(seed=args.seed)
        agent = env.agents["default_agent"]
        cam = make_cam(env, ns, args.image_width, args.image_height,
                       args.cam_distance, args.cam_height, args.cam_pitch)
        wide = None
        if args.wide_view:
            wide = make_cam(env, ns, 640, 360, args.cam_distance * 1.6,
                            args.cam_height * 1.6, args.cam_pitch - 8)

        writer = None
        if args.video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(args.video, fourcc, 10.0,
                                     (args.image_width, args.image_height))

        controller = PurePursuit()
        saved = 0
        for step in range(args.steps):
            path = reference_path(agent)
            action = controller.act(agent, path, args.speed)

            if step % args.every == 0:
                bgr = cam.capture_bgr(agent)
                if bgr.shape[1] != args.image_width or bgr.shape[0] != args.image_height:
                    bgr = cv2.resize(bgr, (args.image_width, args.image_height),
                                     interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(args.out_dir, "agent_view_%04d.png" % step), bgr)
                if wide is not None:
                    cv2.imwrite(os.path.join(args.out_dir, "wide_%04d.png" % step),
                                wide.capture_bgr(agent))
                if writer is not None:
                    writer.write(bgr)
                saved += 1

            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                print("episode ended at step %d: success=%s route_completion=%.2f"
                      % (step, info.get("is_success"), info.get("route_completion", 0.0)))
                break

        if writer is not None:
            writer.release()
            print("wrote %s" % args.video)
        gx, gy = goal_position(agent)
        print("saved %d frames to %s" % (saved, args.out_dir))
        print("agent pos=(%.1f, %.1f) heading=%.2f rad  local goal=(%.1f, %.1f)"
              % (agent.position[0], agent.position[1], agent.heading_theta, gx, gy))
    finally:
        env.close()


def contact_sheet(args):
    """One frame per camera rig, tiled — for choosing distance/height/pitch."""
    import cv2

    rigs = [(d, h, p)
            for d in (4.0, 6.0, 8.0)
            for h, p in ((2.0, -8.0), (2.5, -12.0), (3.5, -18.0))]

    ns = build_args(args)
    env = E.make_env(ns)
    tiles = []
    try:
        env.reset(seed=args.seed)
        agent = env.agents["default_agent"]
        controller = PurePursuit()
        for _ in range(args.warmup):          # walk away from the spawn point
            env.step(controller.act(agent, reference_path(agent), args.speed))

        for d, h, p in rigs:
            cam = make_cam(env, ns, args.image_width, args.image_height, d, h, p)
            bgr = cam.capture_bgr(agent)
            if bgr.shape[1] != args.image_width or bgr.shape[0] != args.image_height:
                bgr = cv2.resize(bgr, (args.image_width, args.image_height),
                                 interpolation=cv2.INTER_AREA)
            label = "d=%.0f h=%.1f p=%.0f" % (d, h, p)
            bgr = bgr.copy()
            cv2.putText(bgr, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(bgr, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(bgr)
    finally:
        env.close()

    cols = 3
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.contact_sheet)), exist_ok=True)
    cv2.imwrite(args.contact_sheet, sheet)
    print("wrote %s (%dx%d, %d rigs)" % (args.contact_sheet, sheet.shape[1],
                                         sheet.shape[0], len(tiles)))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["pointnav", "socialnav"], default="socialnav")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--every", type=int, default=10, help="save every Nth step")
    p.add_argument("--speed", type=float, default=1.5, help="target speed (m/s)")
    p.add_argument("--traffic-density", type=float, default=None,
                   help="0 to run without cars (needed on the tiny asset set)")
    p.add_argument("--out-dir", default="preview_out")
    p.add_argument("--video", default=None, help="also write an mp4 here")
    p.add_argument("--wide-view", action="store_true",
                   help="also save a wider 640x360 view for context")
    p.add_argument("--contact-sheet", default=None,
                   help="instead of an episode, tile one frame per camera rig here")
    p.add_argument("--warmup", type=int, default=30,
                   help="contact sheet: steps to walk before capturing")

    p.add_argument("--image-width", type=int, default=256)
    p.add_argument("--image-height", type=int, default=128)
    p.add_argument("--render-scale", type=int, default=1)
    p.add_argument("--cam-distance", type=float, default=6.0)
    p.add_argument("--cam-height", type=float, default=2.5)
    p.add_argument("--cam-pitch", type=float, default=-12.0)
    p.add_argument("--use-render", action="store_true",
                   help="also pop up MetaUrban's own window (needs WSLg)")
    args = p.parse_args()

    # eval_crowdwm chdir'd to the metaurban repo root on import (see the note
    # there); keep the user's output paths pointing at where they ran us from.
    args.out_dir = E.resolve_out(args.out_dir)
    args.video = E.resolve_out(args.video)
    args.contact_sheet = E.resolve_out(args.contact_sheet)

    if args.contact_sheet:
        contact_sheet(args)
    else:
        run_episode(args)


if __name__ == "__main__":
    main()
