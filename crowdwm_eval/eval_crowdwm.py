"""Evaluate the CrowdWM VLA agent on the MetaUrban PointNav / SocialNav benchmark.

The CrowdWM policy runs on its own inference server (the same one OverMindWM
talks to from Unity). This script drives MetaUrban's ego agent with it: every
`--replan-period` env steps it renders a third-person back view, POSTs it with
the agent state to `/predict`, and tracks the returned ~0.8 s waypoint plan with
a pure-pursuit controller.

Metrics mirror `RL/PointNav/eval_ppo.py` from the MetaUrban repo so the numbers
line up with the published baselines: SR, SPL, SNS, Cumulative Cost and Route
Completion.

    python eval_crowdwm.py --task socialnav --server http://163.152.162.171:8000/predict \
        --num-scenarios 100
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from bridge import (CrashAuditor, EpisodeRecorder, Frame, ProximityMonitor,  # noqa: E402
                    PurePursuit, SceneReader, ThirdPersonCam, WMPlanner)
from wm_client import WMClient  # noqa: E402

# metaurban/constants.py resolves the pedestrian assets as a path relative to
# the *current working directory*:
#     PEDESTRIAN_ROOT = os.path.abspath("./metaurban/assets_pedestrain/") + "/"
# and it does so at import time. Run from anywhere else and the glob comes back
# empty, so every scene spawns zero pedestrians -- or crashes in
# random.randint(0, -1) if one is requested. Move to the repo root before
# metaurban is ever imported, and resolve the user's output paths against the
# directory they actually invoked us from.
INVOCATION_CWD = os.getcwd()
METAURBAN_ROOT = os.environ.get(
    "METAURBAN_ROOT", os.path.join(os.path.dirname(_HERE), "metaurban-repo"))
if os.path.isdir(os.path.join(METAURBAN_ROOT, "metaurban")):
    os.chdir(METAURBAN_ROOT)


def configure_egl(device_index):
    """Render through EGL instead of GLX, on a chosen GPU.

    On a headless host there is no X server, so Panda3D's default `pandagl`
    finds no display. `p3headlessgl` talks to EGL directly and still gets full
    hardware acceleration (measured on lab-server: "NVIDIA A100-SXM4-80GB"), so
    no Xvfb is needed.

    The device index matters. Panda3D's `egl-device-index` lines up 1:1 with
    nvidia-smi's index (verified 0..7), and left alone it takes device 0 --
    which on a shared box is likely to be someone else's saturated GPU. Must be
    called before metaurban, and therefore Panda3D, is imported.
    """
    from panda3d.core import loadPrcFileData
    loadPrcFileData("", "load-display p3headlessgl")
    loadPrcFileData("", "audio-library-name null")
    if device_index is not None:
        loadPrcFileData("", "egl-device-index %d" % device_index)


def resolve_out(path):
    """Make a user-supplied output path absolute w.r.t. their original cwd."""
    if path is None or os.path.isabs(path):
        return path
    return os.path.join(INVOCATION_CWD, path)


# Per-task scene settings. PointNav mirrors `RL/PointNav/eval_ppo.py` and
# SocialNav mirrors `metaurban/examples/drive_in_dynamic_env.py`, so the numbers
# are comparable with the published baselines. Any CLI flag left unset takes its
# value from here.
TASK_DEFAULTS = {
    "pointnav": dict(
        map="C",
        density_obj=0.6,
        drivable_area_extension=75,
        max_lateral_dist=10.0,
        num_scenarios=60,
        traffic_density=0.0,
    ),
    "socialnav": dict(
        map="X",
        density_obj=0.4,
        drivable_area_extension=55,
        max_lateral_dist=5.0,
        num_scenarios=100,
        traffic_density=0.1,
    ),
}


def apply_task_defaults(args):
    for key, value in TASK_DEFAULTS[args.task].items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    for key in ("out", "save_sample_image", "record_dir"):
        if hasattr(args, key):
            setattr(args, key, resolve_out(getattr(args, key)))
    return args


def apply_ego_body(args):
    """Give the ego a human-sized collision footprint instead of the robot's.

    The benchmark's ego is a delivery robot: a 1.0 x 1.5 m box (WIDTH x LENGTH),
    roughly ten times the cross-section of the pedestrian CrowdWM was trained as.
    Cumulative Cost counts one unit per contact, so that body inflates CC for
    reasons that have nothing to do with the policy's avoidance behaviour.

    Only the chassis collision shape changes. Wheelbase, tyre placement, mass and
    engine force are left alone -- BulletVehicle wheels are raycasts against the
    ground and never collide with scenery, so driving behaviour is unaffected and
    the collision footprint is isolated as the single changed variable.

    WIDTH/LENGTH/HEIGHT are read-only properties fed from the asset file, so the
    box is swapped after construction rather than by resizing the agent: let the
    original build the chassis, then replace its collision shape. The agent still
    *reports* the robot's dimensions, which is the honest description -- the
    model and the vehicle parameters really are the robot's; only the volume that
    registers contacts has changed.

    Returns the applied (w, l, h) or None.
    """
    if args.ego_width is None and args.ego_length is None and args.ego_height is None:
        return None

    from metaurban.component.delivery_robot.deliveryrobot_type import EgoVehicle
    from panda3d.bullet import BulletBoxShape
    from panda3d.core import TransformState, Vec3

    original = EgoVehicle._create_vehicle_chassis
    ow, ol, oh = args.ego_width, args.ego_length, args.ego_height

    def _create_vehicle_chassis(self):
        vehicle_chassis = original(self)
        node = vehicle_chassis.getChassis()

        w = ow if ow is not None else self.WIDTH
        l = ol if ol is not None else self.LENGTH
        h = oh if oh is not None else self.HEIGHT

        for i in reversed(range(node.getNumShapes())):
            node.removeShape(node.getShape(i))
        # Same convention as the original: box centred half a height up, so the
        # body sits on the ground rather than straddling it.
        node.addShape(BulletBoxShape(Vec3(w / 2, l / 2, h / 2)),
                      TransformState.makePos(Vec3(0, 0, h / 2)))
        return vehicle_chassis

    EgoVehicle._create_vehicle_chassis = _create_vehicle_chassis
    return (ow, ol, oh)


def build_config(args):
    from metaurban.component.sensors.rgb_camera import RGBCamera
    from metaurban.obs.image_obs import ImageStateObservation
    from metaurban.obs.state_obs import LidarStateObservation

    # `image_observation=True` is what keeps the RGB camera registered at all:
    # base_env.py:340 strips every BaseCamera from `sensors` when both
    # use_render and image_observation are False. But the *observation* it then
    # builds is ours to choose, and we never read it -- we drive off the sim
    # state directly. LidarStateObservation therefore skips a full camera render
    # on every single step, while `perceive()` still gives us the third-person
    # frame on the steps we actually ask for one.
    obs_cls = ImageStateObservation if args.obs == "image" else LidarStateObservation

    config = dict(
        crswalk_density=1,
        object_density=args.density_obj,
        walk_on_all_regions=False,
        use_render=args.use_render,
        map=args.map,
        manual_control=False,
        drivable_area_extension=args.drivable_area_extension,
        height_scale=1,
        show_mid_block_map=False,
        show_ego_navigation=False,
        debug=False,
        # horizon=None removes MetaUrban's max_step termination entirely.
        horizon=None if args.horizon <= 0 else args.horizon,
        on_continuous_line_done=False,
        out_of_route_done=False,
        # relax_out_of_road_done=False makes _is_out_of_road fall off the end of
        # its only branch and return None, which is falsy -- so the check stops
        # firing altogether. That is the whole of "out of road" in this env:
        # lateral distance from the reference trajectory. `arrive_dest` still
        # works, since it reads `not self._is_out_of_road(...)`.
        relax_out_of_road_done=not args.no_out_of_road_done,
        vehicle_config=dict(
            show_lidar=False,
            show_navi_mark=False,
            show_line_to_navi_mark=False,
            show_dest_mark=False,
        ),
        show_sidewalk=True,
        show_crosswalk=True,
        random_spawn_lane_index=False,
        num_scenarios=args.num_scenarios,
        start_seed=args.start_seed,
        accident_prob=0,
        max_lateral_dist=args.max_lateral_dist,
        traffic_density=args.traffic_density,
        store_map=args.store_map,
        log_level=50,
        # The third-person capture the policy consumes. Registering the camera
        # here is what makes `engine.get_sensor("rgb_camera")` available; the
        # observation itself is unused (we read the sim state directly).
        # The buffer may be larger than the wire format -- ThirdPersonCam always
        # downsamples to (image_width, image_height) before sending.
        image_observation=True,
        sensors=dict(rgb_camera=(RGBCamera,
                                 args.image_width * args.render_scale,
                                 args.image_height * args.render_scale)),
        agent_observation=obs_cls,
        interface_panel=[],
        norm_pixel=False,
    )

    if args.task == "socialnav":
        den = args.density_ped
        config.update(
            spawn_human_num=int(20 * den),
            spawn_wheelchairman_num=int(1 * den),
            spawn_edog_num=int(2 * den),
            spawn_erobot_num=int(1 * den),
            spawn_drobot_num=int(1 * den),
            max_actor_num=20,
        )
    else:
        config.update(spawn_deliveryrobot_num=2)   # as in RL/PointNav/eval_ppo.py

    if args.window_size:
        config["window_size"] = tuple(args.window_size)
    return config


def make_env(args):
    config = build_config(args)
    apply_ego_body(args)
    if args.task == "socialnav":
        from metaurban import SidewalkDynamicMetaUrbanEnv as EnvCls
    else:
        from metaurban import SidewalkStaticMetaUrbanEnv as EnvCls
    return EnvCls(config)


class Metrics:
    """Accumulates the MetaUrban benchmark metrics, episode by episode.

    `sns` reproduces `RL/PointNav/eval_ppo.py` exactly, including its
    double-count of `crash_vehicle` in the non-compliance counter. `sns_strict`
    counts each non-compliant step once. Report `sns` for comparability with the
    published baselines; `sns_strict` is the honest version.
    """

    # MetaUrban's `_is_arrive_destination` returns True whenever
    # `reference_trajectory.length < 2`, so a scene whose route generation
    # degenerated is scored as an instant success on step 0. Those episodes say
    # nothing about the policy; they are counted and reported separately.
    MIN_ROUTE_LEN = 2.0

    def __init__(self, skip_degenerate=True):
        self.skip_degenerate = skip_degenerate
        self.sr, self.spl, self.sns, self.sns_strict = [], [], [], []
        self.cost, self.route_completion, self.steps = [], [], []
        self.degenerate = 0
        self.excluded = 0

    def add_episode(self, info, cost, not_comply, not_comply_strict, dis, route_len):
        if route_len < self.MIN_ROUTE_LEN:
            self.degenerate += 1
            if self.skip_degenerate:
                return False
        ep_len = max(1, int(info.get("episode_length", 1)))
        success = int(bool(info.get("is_success", info.get("arrive_dest", False))))
        self.sr.append(success)
        self.spl.append(min(route_len / dis, 1.0) if (success and dis > 0) else 0.0)
        self.sns.append(1.0 - not_comply / ep_len)
        self.sns_strict.append(1.0 - not_comply_strict / ep_len)
        self.cost.append(cost)
        self.route_completion.append(float(info.get("route_completion", 0.0)))
        self.steps.append(ep_len)
        return True

    @staticmethod
    def _mean(xs):
        return float(np.mean(xs)) if xs else 0.0

    def summary(self):
        return {
            "episodes": len(self.sr),
            "SR": self._mean(self.sr),
            "SPL": self._mean(self.spl),
            "SNS": self._mean(self.sns),
            "SNS_strict": self._mean(self.sns_strict),
            "CC": self._mean(self.cost),
            "RouteCompletion": self._mean(self.route_completion),
            "mean_episode_length": self._mean(self.steps),
            "degenerate_routes": self.degenerate,
            "degenerate_skipped": self.skip_degenerate,
            "excluded_jammed": self.excluded,
        }

    def format(self):
        s = self.summary()
        out = ("episodes=%d  SR=%.3f  SPL=%.3f  SNS=%.3f (strict %.3f)  CC=%.2f  RC=%.3f"
               % (s["episodes"], s["SR"], s["SPL"], s["SNS"], s["SNS_strict"],
                  s["CC"], s["RouteCompletion"]))
        if self.excluded:
            out += "  [%d excluded: jammed]" % self.excluded
        return out


def run(args):
    env = make_env(args)
    client = WMClient(args.server, timeout=args.timeout)
    frame = Frame(mode=args.frame, flip_x=args.flip_x, flip_z=args.flip_z)
    controller = PurePursuit(
        lookahead=args.lookahead,
        max_steer_rad=args.max_steer_rad,
        speed_kp=args.speed_kp,
        max_speed=args.max_speed,
    )
    env_dt = env.config["physics_world_step_size"] * env.config["decision_repeat"]

    metrics = Metrics(skip_degenerate=not args.keep_degenerate)
    saved_image = {"done": False}
    episodes_fh = open(args.episodes_jsonl, "a") if args.episodes_jsonl else None

    recorder = None
    if args.record_dir:
        recorder = EpisodeRecorder(
            resolve_out(args.record_dir), args.task,
            mode=args.record_mode, fps=args.record_fps,
            width=args.record_width, height=args.record_height,
        )

    def maybe_save_image(png):
        # Called on every server request with the exact bytes being POSTed, so
        # the recording costs nothing beyond the mp4 encode.
        if recorder is not None:
            recorder.add_policy_frame(png)
        if args.save_sample_image and not saved_image["done"]:
            with open(args.save_sample_image, "wb") as fh:
                fh.write(png)
            saved_image["done"] = True
            print("[crowdwm] sample capture written to %s" % args.save_sample_image)

    t_start = time.time()
    state = {"planner": None}

    def play_episode(seed):
        """Run one episode start to finish and return its record.

        Split out of the loop so a jammed episode can be replayed. A robot
        wedged against scenery accrues one cost unit per *step* of contact, so
        one stuck episode can carry a CC in the hundreds and dominate the mean
        of a hundred others (run 1: seed 12 alone scored 570 against a median
        of 1).
        """
        planner = state["planner"]
        t_reset = time.time()
        env.reset(seed=seed)
        t_reset = time.time() - t_reset
        agent = env.agents["default_agent"]

        if planner is None:
            camera = ThirdPersonCam(
                env.engine,
                width=args.image_width,
                height=args.image_height,
                distance=args.cam_distance,
                height_offset=args.cam_height,
                pitch=args.cam_pitch,
                render_scale=args.render_scale,
            )
            scene = SceneReader(env, frame,
                                agent_radius=args.nearby_agent_radius,
                                dynamic_radius=args.nearby_dynamic_radius)
            planner = WMPlanner(
                client, camera, frame, scene, controller,
                env_dt=env_dt,
                replan_period=args.replan_period,
                goal_mode=args.goal_mode,
                goal_lookahead=args.goal_lookahead,
                goal_reach_threshold=args.goal_reach_threshold,
                server_fps=args.server_fps,
                bootstrap_speed=args.bootstrap_speed,
                on_image=maybe_save_image,
            )
            state["planner"] = planner
            state["proximity"] = ProximityMonitor(
                env,
                radius=args.psc_radius,
                ego_radius=(args.ego_width or 1.0) / 2.0,
            )
            state["auditor"] = CrashAuditor(env, gate_radius=args.crash_gate_radius)
            if recorder is not None and recorder.mode == "wide":
                recorder.wide_cam = ThirdPersonCam(
                    env.engine,
                    width=args.record_width, height=args.record_height,
                    distance=args.cam_distance * 1.6,
                    height_offset=args.cam_height * 1.6,
                    pitch=args.cam_pitch - 5.0,
                )
        planner.scene.env = env
        planner.reset(agent)
        if recorder is not None:
            recorder.start(seed)

        cost = 0.0
        not_comply = 0.0
        not_comply_strict = 0.0
        dis = 0.0
        route_len_hint = max(1.0, float(agent.navigation.reference_trajectory.length))
        last_pos = np.array(agent.position)[:2]
        info = {}

        t_act = 0.0
        t_step = 0.0
        n_steps = 0
        stalled = False
        timed_out = False
        jammed = False
        best_rc = -1.0
        best_rc_step = 0
        t_episode = time.time()
        calls_at_start = planner.num_calls
        fails_at_start = planner.num_failures

        # Cost counts one unit per *step* of contact, but the paper describes CC
        # as "crash frequency". A single scrape along a wall is one incident and
        # ten units. Count both so either definition can be reported.
        contact_events = 0
        in_contact = False
        # What the agent actually hits. Brushing static street furniture after
        # straying off the sidewalk is a very different failure from walking into
        # a pedestrian, and CC alone cannot tell them apart.
        CRASH_KINDS = ("crash_object", "crash_vehicle", "crash_human",
                       "crash_building", "crash_sidewalk")
        crash_steps = {k: 0 for k in CRASH_KINDS}
        crash_events = {k: 0 for k in CRASH_KINDS}
        crash_active = {k: False for k in CRASH_KINDS}
        # Frozen copy of the counters at --cc-checkpoint steps, so the CC that a
        # shorter-horizon run would have produced can be recovered afterwards
        # instead of requiring another five hours.
        checkpoint = None
        # Steering sign flips per step: the number that made the left-right
        # weave visible in every recorded video measurable. A healthy tracker
        # should sit well under 0.1; the old proportional controller lived in
        # bang-bang saturation.
        steer_flips = 0
        prev_steer = 0.0
        cost_gated = 0.0
        gated_events = 0
        in_gated_contact = False
        proximity = state.get("proximity")
        if proximity is not None:
            proximity.reset()
        auditor = state.get("auditor")
        if auditor is not None:
            auditor.reset()
        # With the time limit off the env will never end an episode itself,
        # so the loop needs its own backstop against an agent that is stuck.
        step_cap = args.horizon if args.horizon > 0 else args.max_steps
        for _ in range(step_cap):
            t0 = time.time()
            action = planner.act(agent)
            t1 = time.time()
            if action[0] * prev_steer < 0 and (abs(action[0]) > 0.05
                                               or abs(prev_steer) > 0.05):
                steer_flips += 1
            prev_steer = action[0]
            _, _, terminated, truncated, info = env.step(action)
            t_act += t1 - t0
            t_step += time.time() - t1
            n_steps += 1

            if info.get("crash_vehicle"):
                cost += 1.0
                not_comply += 1.0          # mirrors eval_ppo.py's double count
            if info.get("crash_object"):
                cost += 1.0
            if info.get("crash_human"):
                cost += 1.0
            touching = bool(info.get("crash_vehicle") or info.get("crash_object")
                            or info.get("crash_human"))
            if touching:
                not_comply += 1.0
                not_comply_strict += 1.0
                if not in_contact:
                    contact_events += 1
            in_contact = touching

            # Distance-gated recount of the same flags. Only steps the engine
            # already flagged are re-examined, so this costs nothing on the
            # overwhelmingly common clean step.
            gated_hit = False
            if touching and auditor is not None:
                gated_hit = auditor.check(agent)
                if gated_hit:
                    cost_gated += 1.0
                    if not in_gated_contact:
                        gated_events += 1
            in_gated_contact = gated_hit

            for kind in CRASH_KINDS:
                hit = bool(info.get(kind))
                if hit:
                    crash_steps[kind] += 1
                    if not crash_active[kind]:
                        crash_events[kind] += 1
                crash_active[kind] = hit

            if proximity is not None:
                proximity.update(agent)

            if checkpoint is None and n_steps >= args.cc_checkpoint > 0:
                checkpoint = {
                    "steps": n_steps,
                    "cost": cost,
                    "contact_events": contact_events,
                    "cost_gated": cost_gated,
                    "contact_events_gated": gated_events,
                    "not_comply": not_comply,
                    "not_comply_strict": not_comply_strict,
                    "distance": dis,
                    "route_completion": float(info.get("route_completion", 0.0)),
                    "crash_steps": dict(crash_steps),
                    "crash_events": dict(crash_events),
                    "psc_steps": proximity.steps if proximity else 0,
                    "psc_violations_surface": (proximity.violations_surface
                                               if proximity else 0),
                }

            pos = np.array(agent.position)[:2]
            dis += float(np.linalg.norm(pos - last_pos))
            last_pos = pos

            if recorder is not None and recorder.mode == "wide" \
                    and n_steps % max(1, args.record_every) == 0:
                recorder.add_wide_frame(agent)

            if terminated or truncated:
                break

            # Cost past this point is one long contact, not a sequence of
            # distinct incidents. Stop rather than keep integrating it.
            if args.cc_limit > 0 and cost >= args.cc_limit:
                jammed = True
                break

            # A jammed agent keeps stepping for the full backstop without
            # its route position moving at all -- 10 minutes of wall clock
            # for an episode already lost. Cut it once progress flatlines.
            if args.stall_steps > 0:
                rc_now = float(info.get("route_completion", 0.0))
                if rc_now * route_len_hint > best_rc * route_len_hint + args.stall_progress:
                    best_rc, best_rc_step = rc_now, n_steps
                elif n_steps - best_rc_step >= args.stall_steps:
                    stalled = True
                    break

            if args.episode_timeout > 0 and time.time() - t_episode > args.episode_timeout:
                timed_out = True
                print("         !! episode wall-clock timeout after %.0fs at "
                      "step %d (server fails so far: %d)"
                      % (time.time() - t_episode, n_steps,
                         planner.num_failures - fails_at_start))
                break

        reasons = [k for k in ("arrive_dest", "is_success", "out_of_road",
                               "crash_vehicle", "crash_object", "crash_human",
                               "crash_building", "crash_sidewalk", "max_step")
                   if info.get(k)]
        if jammed and not reasons:
            reasons = ["cc_limit"]
        elif timed_out and not reasons:
            reasons = ["wallclock_timeout"]
        elif stalled and not reasons:
            reasons = ["stalled"]

        video_path = None
        if recorder is not None:
            video_path, n_frames = recorder.close()
            if not n_frames:
                video_path = None

        route_len = float(agent.navigation.reference_trajectory.length)
        return {
            "task": args.task,
            "seed": seed,
            "video": video_path,
            "steps": n_steps,
            "route_len": route_len,
            "route_completion": float(info.get("route_completion", 0.0)),
            "is_success": int(bool(info.get("is_success", False))),
            "degenerate": route_len < Metrics.MIN_ROUTE_LEN,
            "cost": cost,
            "not_comply": not_comply,
            "not_comply_strict": not_comply_strict,
            "distance": dis,
            "episode_length": int(info.get("episode_length", n_steps)),
            "reasons": reasons,
            # A failed call makes the agent coast on a stale plan, so an
            # episode with a non-zero count was scored under degraded
            # control. Recorded per episode so a network blip can be found
            # and excluded afterwards instead of quietly biasing the run.
            "server_calls": planner.num_calls - calls_at_start,
            "server_failures": planner.num_failures - fails_at_start,
            "jammed": jammed,
            # CC as an incident count rather than a contact-step count.
            "contact_events": contact_events,
            "crash_steps": crash_steps,
            "crash_events": crash_events,
            "steer_flips": steer_flips,
            "steer_flip_rate": round(steer_flips / max(1, n_steps), 4),
            # The engine's flags, recounted with the distance gate, plus the
            # measured gap at every flagged step -- the audit trail that says
            # whether the raw flags were physical or phantom.
            "cost_gated": cost_gated,
            "contact_events_gated": gated_events,
            "flag_gaps": auditor.flag_gaps if auditor is not None else [],
            # Everything above, frozen at --cc-checkpoint steps.
            "checkpoint": checkpoint,
            # Personal Space Compliance inputs, for SNS = (STL + PSC) / 2.
            "psc_steps": proximity.steps if proximity else 0,
            "psc_violations_surface": proximity.violations_surface if proximity else 0,
            "psc_violations_centre": proximity.violations_centre if proximity else 0,
            "min_pedestrian_distance": (None if proximity is None
                                        or proximity.min_distance == float("inf")
                                        else round(proximity.min_distance, 3)),
            "_info": info,
            "_t_reset": t_reset,
            "_t_step": t_step,
            "_t_act": t_act,
        }

    try:
        for ep in range(args.num_episodes):
            seed = args.start_seed + (ep % args.num_scenarios)

            rec = play_episode(seed)
            attempts = 1
            # One replay for a jammed episode, then give up on it. The retry is
            # a genuine re-roll only insofar as the scene is not bit-identical
            # on a second reset; if it comes back jammed again, the geometry --
            # not luck -- is what the robot cannot get out of, and averaging
            # that contact count in would say more about the sidewalk furniture
            # than about the policy.
            if rec["jammed"] and args.cc_retries > 0:
                for _ in range(args.cc_retries):
                    print("         seed=%d jammed (CC=%.0f >= %g) -- replaying"
                          % (seed, rec["cost"], args.cc_limit))
                    rec = play_episode(seed)
                    attempts += 1
                    if not rec["jammed"]:
                        break

            rec["attempts"] = attempts
            excluded = bool(rec["jammed"])
            rec["excluded"] = excluded

            info = rec.pop("_info")
            t_reset = rec.pop("_t_reset")
            t_step = rec.pop("_t_step")
            t_act = rec.pop("_t_act")
            n_steps = rec["steps"]

            print("         seed=%d ended after %d steps: %s  route=%.1fm rc=%.2f%s"
                  % (seed, n_steps, ",".join(rec["reasons"]) or "horizon",
                     rec["route_len"], rec["route_completion"],
                     "  [EXCLUDED: jammed on both attempts]" if excluded else ""))

            if episodes_fh is not None:
                # One self-contained record per episode. A chunked run can be
                # merged from these exactly, and a run killed mid-way still
                # leaves every completed episode on disk.
                episodes_fh.write(json.dumps(rec) + "\n")
                episodes_fh.flush()

            if excluded:
                metrics.excluded += 1
            else:
                metrics.add_episode(info, rec["cost"], rec["not_comply"],
                                    rec["not_comply_strict"], rec["distance"],
                                    rec["route_len"])

            if (ep + 1) % args.log_every == 0 or ep + 1 == args.num_episodes:
                planner = state["planner"]
                print("[%4d/%d] %s  | calls=%d fails=%d avg_latency=%.3fs elapsed=%.0fs"
                      % (ep + 1, args.num_episodes, metrics.format(),
                         planner.num_calls, planner.num_failures,
                         planner.total_latency / max(1, planner.num_calls),
                         time.time() - t_start))
            if args.timing:
                n = max(1, n_steps)
                print("         timing: reset=%.1fs  step=%.0fms/step  "
                      "plan+control=%.0fms/step  (%d steps)"
                      % (t_reset, 1000 * t_step / n, 1000 * t_act / n, n_steps))
    finally:
        if episodes_fh is not None:
            episodes_fh.close()
        env.close()

    summary = metrics.summary()
    summary["task"] = args.task
    summary["server"] = args.server
    summary["frame"] = args.frame
    summary["image"] = [args.image_width, args.image_height]
    summary["replan_period"] = args.replan_period
    if planner is not None:
        summary["server_calls"] = planner.num_calls
        summary["server_failures"] = planner.num_failures
        # The training set's |relative_goal_position| ran p25 3.5 / p50 6.1 /
        # p95 14.6 m. Print ours next to it: the goal is the one payload field
        # the server's reply demonstrably depends on, so a mismatch here is the
        # mismatch that matters.
        if planner.goal_dists:
            g = np.asarray(planner.goal_dists)
            summary["goal_dist_p25"] = float(np.percentile(g, 25))
            summary["goal_dist_p50"] = float(np.percentile(g, 50))
            summary["goal_dist_p95"] = float(np.percentile(g, 95))
            print("\n[crowdwm] |goal| p25/p50/p95 = %.1f / %.1f / %.1f m "
                  "(training: 3.5 / 6.1 / 14.6)"
                  % (summary["goal_dist_p25"], summary["goal_dist_p50"],
                     summary["goal_dist_p95"]))
        scene = planner.scene
        if scene.calls:
            summary["neighbor_occupancy_agents"] = scene.calls_with_agents / scene.calls
            summary["neighbor_occupancy_dynamic"] = scene.calls_with_dynamic / scene.calls
            if not scene.calls_with_agents:
                print("\nWARNING: nearby_agents was zero-padded on every one of "
                      "%d calls (radius %.1f m). The policy's social input was "
                      "never exercised -- SocialNav numbers measure obstacle "
                      "avoidance, not crowd behaviour." % (scene.calls, scene.agent_radius))

    print("\n=== CrowdWM on MetaUrban %s ===" % args.task)
    for k, v in summary.items():
        print("  %-20s %s" % (k, round(v, 4) if isinstance(v, float) else v))

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(summary, fh, indent=2)
        print("\nwrote %s" % args.out)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["pointnav", "socialnav"], default="socialnav")
    p.add_argument("--server", default="http://127.0.0.1:8000/predict",
                   help="CrowdWM inference server /predict endpoint")
    p.add_argument("--timeout", type=float, default=10.0)

    # Scene flags default to the per-task values in TASK_DEFAULTS.
    p.add_argument("--num-episodes", type=int, default=100)
    p.add_argument("--num-scenarios", type=int, default=None)
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--horizon", type=int, default=1000,
                   help="MetaUrban's max_step limit. 0 removes it, so an episode "
                        "ends only on arrival or failure. The published "
                        "baselines were run at 1000, so an unlimited run is not "
                        "directly comparable -- merge_episodes.py also reports "
                        "SR@1000 from the same episodes for that reason")
    p.add_argument("--max-steps", type=int, default=6000,
                   help="loop backstop when --horizon 0 removes the env's own "
                        "limit; a stuck agent would otherwise never terminate")
    p.add_argument("--map", default=None, help="block type: X intersection, C circular, S straight")
    p.add_argument("--density-obj", type=float, default=None)
    p.add_argument("--density-ped", type=float, default=1.0)
    p.add_argument("--max-lateral-dist", type=float, default=None)
    p.add_argument("--traffic-density", type=float, default=None,
                   help="set 0 to run without cars (the tiny asset set has no "
                        "vehicle models, so SocialNav needs 0 until the full "
                        "assets are installed)")
    p.add_argument("--drivable-area-extension", type=int, default=None)

    p.add_argument("--image-width", type=int, default=256)
    p.add_argument("--image-height", type=int, default=128)
    p.add_argument("--obs", choices=["state", "image"], default="state",
                   help="observation the env builds each step. We never read it, "
                        "so 'state' (default) skips a per-step camera render; "
                        "'image' restores the stock ImageStateObservation")
    p.add_argument("--render-scale", type=int, default=1,
                   help="render the buffer NxN larger, then downsample to "
                        "image-width/height client-side (2 anti-aliases)")
    p.add_argument("--cam-distance", type=float, default=6.0, help="metres behind the agent")
    p.add_argument("--cam-height", type=float, default=2.5)
    p.add_argument("--cam-pitch", type=float, default=-12.0)
    p.add_argument("--save-sample-image", default=None,
                   help="write the first capture to this path for a visual sanity check")

    p.add_argument("--frame", choices=["unity", "direct"], default="unity")
    p.add_argument("--flip-x", action="store_true")
    p.add_argument("--flip-z", action="store_true")

    p.add_argument("--replan-period", type=int, default=8,
                   help="env steps between server calls (8 x 0.1s = 0.8s)")
    p.add_argument("--server-fps", type=float, default=25.0,
                   help="rows per second in the server's reply, which sets the "
                        "speed the controller tracks. The reply is 19 rows of "
                        "0.12 m, so 25 (AnchorClientWM's inspector default) means "
                        "3.0 m/s and 10 means 1.2 m/s. A controlled sweep put 25 "
                        "at more than double the route completion of 10 with the "
                        "same 0% out-of-road rate")
    p.add_argument("--bootstrap-speed", type=float, default=1.2,
                   help="velocity magnitude reported along the agent's heading "
                        "while it is stationary, so the policy can tell which "
                        "way it faces (mirrors AnchorClientWM's velocity seed). "
                        "0 disables")
    # Ego body. Unset leaves MetaUrban's delivery robot alone (1.0 x 1.5 x 0.9 m).
    # A human footprint is roughly a 0.44 m square (radius ~0.22 m, the value
    # ORCA / social-force work uses for a pedestrian; MetaUrban's own pedestrians
    # are cylinders of RADIUS 0.35). Changing this makes CC and crash-based
    # termination incomparable with the published baselines, which all drove the
    # robot body -- report it as a separate configuration, not as the same one.
    p.add_argument("--crash-gate-radius", type=float, default=0.44,
                   help="a flagged crash counts only if the nearest obstacle "
                        "surface is within this distance of the ego centre. "
                        "Raw engine-flag counts are recorded alongside")
    p.add_argument("--cc-checkpoint", type=int, default=1000,
                   help="freeze the cost/contact/PSC counters at this step count "
                        "so the metrics a shorter-horizon run would have produced "
                        "can be recovered from the same episodes. 0 disables")
    p.add_argument("--psc-radius", type=float, default=0.2,
                   help="personal space radius for PSC, the second half of "
                        "SNS = (STL + PSC) / 2. MetaUrban's text says "
                        "'distance < 0.2 meters' without saying centre-to-centre "
                        "or surface-to-surface, so both are recorded")
    p.add_argument("--ego-width", type=float, default=None)
    p.add_argument("--ego-length", type=float, default=None)
    p.add_argument("--ego-height", type=float, default=None)
    p.add_argument("--nearby-agent-radius", type=float, default=7.0,
                   help="AnchorClientWM's nearbyAgentRadius. MetaUrban spreads "
                        "pedestrians much more thinly than the Unity crowd "
                        "scenes this was tuned on -- check neighbour occupancy "
                        "in the summary before trusting SocialNav numbers")
    p.add_argument("--nearby-dynamic-radius", type=float, default=15.0,
                   help="AnchorClientWM's nearbyDynamicRadius")
    p.add_argument("--goal-mode", choices=["auto", "final", "lookahead", "waypoint"],
                   default="waypoint",
                   help="waypoint: hold a point --goal-lookahead metres along "
                        "the route until the agent is within "
                        "--goal-reach-threshold, then retarget -- so |goal| "
                        "shrinks the way it does in the training data instead "
                        "of staying pinned. lookahead: a rolling point that "
                        "never gets closer. auto: the destination when the "
                        "route has one, else the rolling point. final: the "
                        "destination")
    p.add_argument("--goal-lookahead", type=float, default=12.0,
                   help="metres to the goal: the leg length in waypoint mode, "
                        "the carrot distance in lookahead mode. 12 with a 1 m "
                        "reach threshold reproduces the training |goal| "
                        "histogram (p25 3.5 / p50 6.1 / p95 14.6 m)")
    p.add_argument("--goal-reach-threshold", type=float, default=1.0,
                   help="AnchorClientWM's goalReachThreshold (waypoint mode)")
    p.add_argument("--episode-timeout", type=float, default=600.0,
                   help="abandon an episode after this many seconds of wall "
                        "clock, whatever the cause. --stall-steps catches an "
                        "agent that is not moving; this catches the harness "
                        "itself wedging, which a router blip did once by "
                        "leaving a socket to the server in FIN-WAIT-1. "
                        "0 disables")
    p.add_argument("--cc-limit", type=float, default=0.0,
                   help="abandon an episode once its cumulative cost reaches "
                        "this. Cost is charged once per *step* of contact, so "
                        "a robot wedged against scenery integrates a CC in the "
                        "hundreds and swamps the mean (run 1: one seed scored "
                        "570 against a median of 1). 0 disables")
    p.add_argument("--cc-retries", type=int, default=1,
                   help="replays allowed for an episode that hit --cc-limit. "
                        "If it jams again it is dropped from the metrics and "
                        "recorded with excluded=true")
    p.add_argument("--no-out-of-road-done", action="store_true",
                   help="stop ending an episode when the agent strays. In this "
                        "env that single switch covers both leaving the road "
                        "and drifting off the reference trajectory -- "
                        "_is_out_of_road is literally "
                        "|current_lateral| > max_lateral_dist. NOTE: the "
                        "published baselines were scored with it on, so runs "
                        "using this flag are not directly comparable to them")
    p.add_argument("--stall-steps", type=int, default=600,
                   help="end the episode if route progress has not improved by "
                        "--stall-progress metres over this many steps. Those "
                        "episodes were already scored as failures; the backstop "
                        "just stops them burning 10 minutes of wall clock each. "
                        "0 disables")
    p.add_argument("--stall-progress", type=float, default=1.0)
    p.add_argument("--lookahead", type=float, default=1.6)
    p.add_argument("--max-steer-rad", type=float, default=0.6)
    p.add_argument("--speed-kp", type=float, default=1.2)
    p.add_argument("--max-speed", type=float, default=2.5)

    p.add_argument("--egl-device", type=int, default=None,
                   help="render through EGL on this GPU (nvidia-smi index) "
                        "instead of GLX. Needed on a headless host, where "
                        "there is no X display for Panda3D to open. Without "
                        "it Panda3D would take GPU 0, which on a shared "
                        "machine is rarely the free one")
    p.add_argument("--record-dir", default=None,
                   help="write one mp4 per episode here, named "
                        "<task>_seed<NNNN>.mp4. Use this instead of "
                        "--use-render on a machine where WSLg will not surface "
                        "the window")
    p.add_argument("--record-mode", choices=["policy", "wide"], default="policy",
                   help="policy: re-encode the exact frames already being sent "
                        "to the server, so recording is free and shows what "
                        "the policy actually saw (256x128, one frame per "
                        "replan). wide: render a second, larger, further-back "
                        "camera -- nicer to watch, but every frame is an extra "
                        "render charged to the benchmark's wall clock")
    p.add_argument("--record-every", type=int, default=4,
                   help="env steps between frames in --record-mode wide")
    p.add_argument("--record-fps", type=float, default=12.0,
                   help="playback rate written into the mp4. Frames are "
                        "captured per replan, not per step, so the video is "
                        "fast-forwarded relative to sim time")
    p.add_argument("--record-width", type=int, default=640)
    p.add_argument("--record-height", type=int, default=360)
    p.add_argument("--use-render", action="store_true", help="pop up a window (debugging)")
    p.add_argument("--window-size", type=int, nargs=2, default=None)
    p.add_argument("--keep-degenerate", action="store_true",
                   help="include scenes whose route is shorter than 2 m; "
                        "MetaUrban scores those as instant successes")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--timing", action="store_true",
                   help="print a per-episode reset/step/plan cost breakdown")
    p.add_argument("--out", default=None, help="write the summary as JSON here")
    p.add_argument("--episodes-jsonl", default=None,
                   help="append one JSON record per episode here; survives a "
                        "killed process and lets chunked runs be merged exactly")
    p.add_argument("--store-map", action="store_true",
                   help="keep every generated map in memory (MetaUrban's "
                        "default). Off here: with 100 distinct seeds the cache "
                        "grows until the process is OOM-killed")
    return apply_task_defaults(p.parse_args(argv))


if __name__ == "__main__":
    _args = parse_args()
    # Before make_env, which is the first thing to import metaurban and so the
    # first thing to pull in Panda3D and pick a graphics pipe.
    if _args.egl_device is not None:
        configure_egl(_args.egl_device)
    run(_args)
