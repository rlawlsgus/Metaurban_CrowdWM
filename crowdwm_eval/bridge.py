"""Bridge between MetaUrban's ego agent and the CrowdWM VLA policy.

Three pieces:

`Frame`          MetaUrban planar world <-> CrowdWM model planar frame.
`ThirdPersonCam` back-view RGB capture at the resolution the policy expects.
`WMPlanner`      request a ~0.8 s waypoint plan, then track it with pure pursuit.

Coordinate frames
-----------------
MetaUrban (MetaDrive/Panda3D) is right-handed with z up: +x is the agent's
forward at zero heading, +y is its left, `heading_theta` grows counter-clockwise.
CrowdWM was trained in Unity, which is left-handed: +z forward, +x right.

The policy consumes *world-frame* planar quantities (velocities, relative goal,
neighbour offsets) and emits world-frame offsets, so a global rotation is
harmless as long as it is applied consistently to inputs and outputs. Mirroring
is not harmless: it would mirror learned left/right social behaviour (which side
you pass someone on).

The default `unity` mapping lines the two frames up axis for axis:

    model_x = -world_y      (Unity right   <- MetaUrban right)
    model_z =  world_x      (Unity forward <- MetaUrban forward)

`direct` is the naive (x, y) -> (x, z) mapping used by the ETH/UCY harness in
`CrowdWM/Eval`. Contrary to what you might expect it does *not* mirror the
scene -- it is the same handedness rotated 90 degrees (see `smoke_test.py`), so
it is only worth trying if the policy turns out to have memorised a canonical
scene orientation rather than being rotation-equivariant. What actually mirrors
the world is `--flip-x` / `--flip-z` (same semantics as AnchorClientWM's
`flipX` / `flipZ` inspector fields); flipping both is a 180 degree rotation.
"""

import math

import numpy as np

# AnchorClientWM defaults, mirrored here so both deployments agree.
SERVER_FPS = 25.0                 # trajectory rows per second
MAX_NEARBY_AGENTS = 5             # maxNearbyAgents
MAX_NEARBY_DYNAMIC = 3            # maxNearbyDynamicObjects
NEARBY_AGENT_RADIUS = 7.0         # nearbyAgentRadius (m)
NEARBY_DYNAMIC_RADIUS = 15.0      # nearbyDynamicRadius (m)
REMAINING_TIME_FACTOR = 0.9       # InitializeRemainingTime()


class Frame:
    """MetaUrban planar world <-> CrowdWM model planar frame."""

    def __init__(self, mode="unity", flip_x=False, flip_z=False):
        if mode not in ("unity", "direct"):
            raise ValueError("frame mode must be 'unity' or 'direct'")
        self.mode = mode
        self.sx = -1.0 if flip_x else 1.0
        self.sz = -1.0 if flip_z else 1.0

    def to_model(self, wx, wy):
        """World (x, y) vector -> model [x, z]."""
        if self.mode == "unity":
            mx, mz = -wy, wx
        else:
            mx, mz = wx, wy
        return [self.sx * mx, self.sz * mz]

    def from_model(self, mx, mz):
        """Model (x, z) vector -> world (x, y)."""
        mx, mz = self.sx * mx, self.sz * mz
        if self.mode == "unity":
            return mz, -mx
        return mx, mz


class ThirdPersonCam:
    """Third-person back view of the ego agent, encoded as PNG bytes.

    `position` is relative to the agent origin in MetaUrban's sensor convention
    (see `metaurban.constants.DEFAULT_SENSOR_OFFSET` = (0, 0.8, 1.5)): +y is
    forward, +z is up. A negative y therefore places the camera behind the
    agent, looking over its shoulder.

    `render_scale` renders into a buffer that many times larger and downsamples
    to (width, height) with INTER_AREA before sending. Resizing here rather than
    on the server keeps the wire format pinned at exactly what the policy
    expects; a scale above 1 also anti-aliases, which a 256x128 buffer rendered
    directly cannot do.
    """

    def __init__(self, engine, width=256, height=128, distance=6.0, height_offset=2.5,
                 pitch=-12.0, sensor_name="rgb_camera", render_scale=1):
        self.engine = engine
        self.width = width
        self.height = height
        self.render_scale = max(1, int(render_scale))
        self.position = (0.0, -abs(distance), height_offset)
        self.hpr = (0.0, pitch, 0.0)
        self.sensor_name = sensor_name
        self._cam = None

    @property
    def cam(self):
        if self._cam is None:
            self._cam = self.engine.get_sensor(self.sensor_name)
        return self._cam

    def capture_bgr(self, agent):
        """uint8 HxWx3 array in OpenCV BGR order."""
        img = self.cam.perceive(
            to_float=False,
            new_parent_node=agent.origin,
            position=self.position,
            hpr=self.hpr,
        )
        return np.ascontiguousarray(img[..., :3])

    def capture_png(self, agent):
        """PNG bytes, always exactly (width, height) — resized client-side."""
        import cv2
        bgr = self.capture_bgr(agent)
        if bgr.shape[1] != self.width or bgr.shape[0] != self.height:
            interp = cv2.INTER_AREA if bgr.shape[1] > self.width else cv2.INTER_LINEAR
            bgr = cv2.resize(bgr, (self.width, self.height), interpolation=interp)
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("PNG encoding failed")
        return buf.tobytes()


class EpisodeRecorder:
    """Write one mp4 per episode.

    Two sources, and the distinction matters:

    `policy` frames are the exact PNGs already being POSTed to the server, so
    recording them is free and shows precisely what the policy saw -- 256x128,
    one frame per replan. That is the honest view for debugging behaviour.

    `wide` renders a second, larger, further-back camera. It is much easier to
    watch, but every frame is an extra render, so it is charged against the
    same wall clock the benchmark is spending.

    Playback is fixed at `fps` regardless of the capture interval, so a run
    recorded once per replan plays back fast-forwarded rather than in real
    time -- which is usually what you want for a 10-minute episode.
    """

    def __init__(self, out_dir, task, mode="policy", fps=12.0,
                 width=640, height=360, engine=None, cam_kwargs=None):
        self.out_dir = out_dir
        self.task = task
        self.mode = mode
        self.fps = fps
        self.size = (width, height)
        self.writer = None
        self.path = None
        self.frames = 0
        self.wide_cam = None
        if mode == "wide":
            kw = dict(cam_kwargs or {})
            kw.update(width=width, height=height)
            self.wide_cam = ThirdPersonCam(engine, **kw)

    def start(self, seed):
        import os
        self.close()
        os.makedirs(self.out_dir, exist_ok=True)
        self.path = os.path.join(self.out_dir, "%s_seed%04d.mp4" % (self.task, seed))
        self.frames = 0

    def _ensure(self, shape):
        import cv2
        if self.writer is None:
            h, w = shape[:2]
            self.writer = cv2.VideoWriter(
                self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))

    def add_policy_frame(self, png_bytes):
        """Reuse the frame that is already going to the server -- no extra render."""
        if self.mode != "policy" or self.path is None:
            return
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        self._ensure(img.shape)
        self.writer.write(img)
        self.frames += 1

    def add_wide_frame(self, agent):
        if self.mode != "wide" or self.path is None or self.wide_cam is None:
            return
        img = self.wide_cam.capture_bgr(agent)
        self._ensure(img.shape)
        self.writer.write(img)
        self.frames += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        return self.path, self.frames


def _planar(vec):
    return float(vec[0]), float(vec[1])


def _is_pedestrian(obj):
    for cls in type(obj).__mro__:
        if cls.__name__ in ("BasePedestrian", "BaseTrafficParticipant", "Pedestrian", "Cyclist"):
            return True
    return False


def _is_vehicle(obj):
    for cls in type(obj).__mro__:
        if cls.__name__ in ("BaseVehicle", "BaseDeliveryRobot", "BaseRobotDog"):
            return True
    return False


class SceneReader:
    """Pulls the neighbour rows AnchorClientWM builds from Unity tags.

    MetaUrban has no tag system, so pedestrians map to `nearby_agents` (the
    `Agent` tag) and vehicles/robots map to `nearby_dynamic_objects` (the
    `Vehicle` tag), matching how CrowdWM was trained.
    """

    def __init__(self, env, frame, agent_radius=NEARBY_AGENT_RADIUS,
                 dynamic_radius=NEARBY_DYNAMIC_RADIUS):
        self.env = env
        self.frame = frame
        self.agent_radius = agent_radius
        self.dynamic_radius = dynamic_radius
        self.calls = 0
        self.calls_with_agents = 0
        self.calls_with_dynamic = 0

    def _others(self, ego):
        objects = self.env.engine.get_objects()
        peds, vehs = [], []
        for obj in objects.values():
            if obj is ego or getattr(obj, "id", None) == getattr(ego, "id", object()):
                continue
            pos = getattr(obj, "position", None)
            if pos is None or len(pos) < 2:
                continue
            if _is_pedestrian(obj):
                peds.append(obj)
            elif _is_vehicle(obj):
                vehs.append(obj)
        return peds, vehs

    @staticmethod
    def _velocity(obj):
        vel = getattr(obj, "velocity", None)
        if vel is None or len(vel) < 2:
            return 0.0, 0.0
        return float(vel[0]), float(vel[1])

    def _rows(self, ego, others, radius, limit, width):
        ex, ey = _planar(ego.position)
        evx, evy = _planar(ego.velocity)
        scored = []
        for obj in others:
            ox, oy = _planar(obj.position)
            dx, dy = ox - ex, oy - ey
            d2 = dx * dx + dy * dy
            if d2 > radius * radius:
                continue
            scored.append((d2, dx, dy, obj))
        scored.sort(key=lambda t: t[0])

        rows = []
        for _, dx, dy, obj in scored[:limit]:
            ovx, ovy = self._velocity(obj)
            row = self.frame.to_model(dx, dy) + self.frame.to_model(ovx - evx, ovy - evy)
            if width == 5:
                row = row + [0.0]     # is_same_group: no groups in MetaUrban
            rows.append(row)
        while len(rows) < limit:
            rows.append([0.0] * width)   # zeroPadWMInputs
        return rows

    @staticmethod
    def _any_filled(rows):
        return any(any(abs(v) > 1e-9 for v in row) for row in rows)

    def nearby(self, ego):
        peds, vehs = self._others(ego)
        agent_rows = self._rows(ego, peds, self.agent_radius, MAX_NEARBY_AGENTS, 5)
        dynamic_rows = self._rows(ego, vehs, self.dynamic_radius, MAX_NEARBY_DYNAMIC, 4)

        # Track how often the social channel carries anything. All-zero rows are
        # a legitimate state, but if they are the *only* state the benchmark is
        # not testing the crowd model at all -- see the README.
        self.calls += 1
        self.calls_with_agents += int(self._any_filled(agent_rows))
        self.calls_with_dynamic += int(self._any_filled(dynamic_rows))
        return agent_rows, dynamic_rows


MIN_USABLE_ROUTE = 2.0    # below this MetaUrban calls the episode an instant success

# AnchorClientWM's `goalReachThreshold`: how close counts as having reached the
# goal, at which point Unity retargets and re-initialises the remaining time.
GOAL_REACH_THRESHOLD = 1.0


class ProximityMonitor:
    """Per-step distance to the nearest pedestrian, for Personal Space Compliance.

    MetaUrban's SNS is `(STL + PSC) / 2` (Deitke et al. 2022), and PSC is the
    fraction of steps the agent is *not* inside anyone's personal space. The
    paper gives the threshold as "distance < 0.2 meters" but not whether that is
    measured centre to centre or surface to surface, so both are counted here
    and the choice is left to the report.

    The object scan is the expensive part, so the pedestrian list is cached and
    refreshed every `refresh` steps -- they are spawned at reset and only
    occasionally respawn, while their positions are read fresh every step.
    """

    def __init__(self, env, radius=0.2, refresh=25, ego_radius=0.22,
                 pedestrian_radius=0.35):
        self.env = env
        self.radius = radius
        self.refresh = max(1, refresh)
        self.surface_pad = ego_radius + pedestrian_radius
        self._peds = []
        self._age = 10 ** 9
        self.reset()

    def reset(self):
        self._peds = []
        self._age = 10 ** 9
        self.steps = 0
        self.violations_centre = 0
        self.violations_surface = 0
        self.min_distance = float("inf")

    def _refresh_if_stale(self):
        if self._age < self.refresh:
            self._age += 1
            return
        self._age = 0
        peds = []
        try:
            objects = self.env.engine.get_objects()
        except Exception:
            objects = {}
        for obj in objects.values():
            if _is_pedestrian(obj) and getattr(obj, "position", None) is not None:
                peds.append(obj)
        self._peds = peds

    def update(self, agent):
        """Call once per env step, after stepping."""
        self._refresh_if_stale()
        self.steps += 1
        if not self._peds:
            return

        ex, ey = _planar(agent.position)
        best = float("inf")
        for obj in self._peds:
            try:
                ox, oy = _planar(obj.position)
            except Exception:
                continue
            d = math.hypot(ox - ex, oy - ey)
            if d < best:
                best = d
        if best == float("inf"):
            return

        self.min_distance = min(self.min_distance, best)
        if best < self.radius:
            self.violations_centre += 1
        if best - self.surface_pad < self.radius:
            self.violations_surface += 1

    def psc(self, surface=True):
        """Personal Space Compliance: share of steps outside personal space."""
        if not self.steps:
            return 1.0
        bad = self.violations_surface if surface else self.violations_centre
        return 1.0 - bad / self.steps


class CrashAuditor:
    """Ground-truth distance check behind the engine's crash flags.

    The flags come from a Bullet `contactTest` against the ego's (swapped,
    human-sized) chassis box -- but the *other* party's collision shape is
    whatever the asset ships with, and nothing guarantees it matches the visual
    mesh. The recorded videos show almost no visible touching at CC ~1.3-2.0,
    which is exactly what oversized obstacle shapes would produce.

    So, on every step a crash flag fires, measure the planar distance from the
    ego centre to the nearest obstacle *surface* (centre distance minus half the
    obstacle's reported footprint). A flag only counts as a gated crash if that
    surface comes within `gate_radius` of the ego centre. Every flagged step's
    distance is also recorded, so "the flags fire at 1.5 m" is an observable
    fact rather than a suspicion.

    Distances are approximate -- footprints are boxes reduced to a radius -- but
    the question they answer is binary at very different scales: a real contact
    with our 0.22 m body sits near zero, a phantom from an inflated shape sits
    at half a metre or more.
    """

    def __init__(self, env, gate_radius=0.44, refresh=25):
        self.env = env
        self.gate_radius = gate_radius
        self.refresh = max(1, refresh)
        self._cache = []
        self._age = 10 ** 9
        self.reset()

    def reset(self):
        self._cache = []
        self._age = 10 ** 9
        self.flag_gaps = []          # nearest surface gap at each flagged step

    def _obstacles(self, ego):
        if self._age < self.refresh:
            self._age += 1
            return self._cache
        self._age = 0
        out = []
        try:
            objects = self.env.engine.get_objects()
        except Exception:
            objects = {}
        ego_id = getattr(ego, "id", None)
        for obj in objects.values():
            if obj is ego or getattr(obj, "id", None) == ego_id:
                continue
            pos = getattr(obj, "position", None)
            if pos is None or len(pos) < 2:
                continue
            w = float(getattr(obj, "WIDTH", 0.0) or 0.0)
            l = float(getattr(obj, "LENGTH", 0.0) or 0.0)
            radius = max(0.15, 0.5 * max(w, l))
            out.append((obj, radius))
        self._cache = out
        return out

    def gap(self, ego):
        """Planar distance from ego centre to the nearest obstacle surface."""
        ex, ey = _planar(ego.position)
        best = float("inf")
        for obj, radius in self._obstacles(ego):
            try:
                ox, oy = _planar(obj.position)
            except Exception:
                continue
            d = math.hypot(ox - ex, oy - ey) - radius
            if d < best:
                best = d
        return best

    def check(self, ego):
        """Call on a flagged step. Returns True if the crash passes the gate."""
        g = self.gap(ego)
        self.flag_gaps.append(round(g, 3))
        return g <= self.gate_radius


def goal_position(agent, mode="auto", lookahead=20.0):
    """World (x, y) of the navigation goal.

    `final`     the end of the route — the task's actual destination.
    `lookahead` a rolling point `lookahead` metres further along the reference
                trajectory.
    `auto`      the destination when the route is a real one, falling back to
                the lookahead point when it is missing or degenerate.

    `waypoint` is handled by `WaypointGoal` rather than here, because it needs
    state that persists between calls.

    Note that `final` can hand the policy a goal vector ~120 m long pointing
    through buildings, whereas CrowdWM's `relative_goal_position` in Unity was a
    nearby waypoint. That is a deliberate choice here, not an oversight.
    """
    traj = agent.navigation.reference_trajectory
    if traj is None:
        return _planar(agent.position)

    if mode in ("final", "auto") and float(traj.length) >= MIN_USABLE_ROUTE:
        pos = traj.position(traj.length, 0.0)
        return float(pos[0]), float(pos[1])

    long_now, _ = traj.local_coordinates(agent.position)
    pos = traj.position(min(traj.length, long_now + lookahead), 0.0)
    return float(pos[0]), float(pos[1])


class WaypointGoal:
    """A goal that behaves the way the training scenes' goal behaved.

    The `lookahead` mode hands the policy a carrot pinned at a constant distance
    that slides forward as fast as the agent walks. Nothing in the training data
    looks like that: there the goal was a fixed point the agent walked *into*,
    so `|relative_goal_position|` shrank monotonically -- median 8.5 m at the
    start of a clip down to 1.1 m at the end. The distribution over all 41k
    training records is p25 3.5 m / p50 6.1 m / p95 14.6 m.

    So we chop the 119 m benchmark route into training-sized legs: hold a
    waypoint `spacing` metres along the reference trajectory, let the goal
    vector shrink as the agent approaches, and retarget once it is within
    `threshold` (AnchorClientWM's `goalReachThreshold`). With spacing 12 and
    threshold 1 the resulting `|goal|` sawtooth lands on top of the training
    histogram, and `remaining_time` is re-initialised per leg the same way
    `InitializeRemainingTime()` does -- 0.9 x the distance to the goal -- which
    keeps it in the same 1..17 band the training scenes produced instead of the
    105 a whole-route estimate gives.
    """

    def __init__(self, spacing=12.0, threshold=GOAL_REACH_THRESHOLD):
        self.spacing = spacing
        self.threshold = threshold
        self.s_target = 0.0
        self.retargets = 0

    def reset(self, agent):
        traj = agent.navigation.reference_trajectory
        if traj is None:
            self.s_target = 0.0
            return
        s_now, _ = traj.local_coordinates(agent.position)
        self.s_target = min(float(traj.length), float(s_now) + self.spacing)
        self.retargets = 0

    def position(self, agent):
        traj = agent.navigation.reference_trajectory
        if traj is None:
            return _planar(agent.position)
        pos = traj.position(self.s_target, 0.0)
        return float(pos[0]), float(pos[1])

    def update(self, agent):
        """Advance to the next leg if this one is reached. True if it retargeted."""
        traj = agent.navigation.reference_trajectory
        if traj is None:
            return False
        gx, gy = self.position(agent)
        ax, ay = _planar(agent.position)
        if math.hypot(gx - ax, gy - ay) > self.threshold:
            return False
        if self.s_target >= float(traj.length) - 1e-6:
            return False        # last leg: let the goal keep shrinking to zero
        self.s_target = min(float(traj.length), self.s_target + self.spacing)
        self.retargets += 1
        return True


def remaining_route_length(agent):
    nav = agent.navigation
    traj = nav.reference_trajectory
    if traj is None:
        return 0.0
    long_now, _ = traj.local_coordinates(agent.position)
    return max(0.0, float(traj.length) - float(long_now))


class PurePursuit:
    """Track a world-frame waypoint polyline with [steering, throttle].

    MetaUrban's action space is normalised: steering in [-1, 1] maps to the
    agent's steering range, throttle in [-1, 1] to brake/accelerate.

    The steering law is the actual pure-pursuit geometry -- wheel angle
    `atan(2 L sin(alpha) / Ld)` for wheelbase L and lookahead distance Ld --
    normalised by the vehicle's own maximum wheel angle, then rate-limited.
    The first version of this controller was a proportional map
    `alpha / 0.6 rad` with no smoothing: gain high enough to saturate at a 34
    degree error, which at a 10 Hz control period turned every straight into a
    bang-bang weave (every recorded episode oscillated left-right, brushing
    street furniture on both sides). The rate limit is what kills the limit
    cycle; the deadband stops chatter around zero.
    """

    def __init__(self, lookahead=1.6, min_lookahead=0.8, lookahead_gain=0.4,
                 max_steer_rad=0.6, speed_kp=1.2, max_speed=2.5, min_speed=0.2,
                 steer_rate=0.25, deadband_rad=0.02):
        self.lookahead = lookahead
        self.min_lookahead = min_lookahead
        self.lookahead_gain = lookahead_gain
        # Fallback wheel-angle range; replaced by the agent's own max_steering
        # the first time act() sees the agent.
        self.max_steer_rad = max_steer_rad
        self.speed_kp = speed_kp
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.steer_rate = steer_rate        # max change in normalised steering per step
        self.deadband_rad = deadband_rad
        self._last_steer = 0.0
        self._geom = None

    def reset(self):
        self._last_steer = 0.0

    def _geometry(self, agent):
        """(wheelbase, max wheel angle in rad), read once from the agent."""
        if self._geom is None:
            front = float(getattr(agent, "FRONT_WHEELBASE", 0.0) or 0.0)
            rear = float(getattr(agent, "REAR_WHEELBASE", 0.0) or 0.0)
            wheelbase = front + rear
            if wheelbase <= 0:
                wheelbase = float(getattr(agent, "LENGTH", 1.5))
            max_steer = self.max_steer_rad
            try:
                deg = agent.config.get("max_steering")
                if deg:
                    max_steer = math.radians(float(deg))
            except Exception:
                pass
            self._geom = (wheelbase, max_steer)
        return self._geom

    @staticmethod
    def _wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _lookahead_point(self, path, pos, dist):
        """Walk the polyline forward from the closest point by `dist` metres."""
        px, py = pos
        best_i, best_d2 = 0, float("inf")
        for i, (wx, wy) in enumerate(path):
            d2 = (wx - px) ** 2 + (wy - py) ** 2
            if d2 < best_d2:
                best_i, best_d2 = i, d2
        travelled = 0.0
        prev = path[best_i]
        for i in range(best_i + 1, len(path)):
            seg = math.hypot(path[i][0] - prev[0], path[i][1] - prev[1])
            travelled += seg
            prev = path[i]
            if travelled >= dist:
                return path[i], best_i
        return path[-1], best_i

    def act(self, agent, path, target_speed):
        """Return [steering, throttle] for the current pose."""
        if not path:
            return [0.0, 0.0]
        pos = _planar(agent.position)
        speed = float(agent.speed)
        dist = max(self.min_lookahead, self.lookahead + self.lookahead_gain * speed)
        (tx, ty), _ = self._lookahead_point(path, pos, dist)

        alpha = self._wrap(math.atan2(ty - pos[1], tx - pos[0]) - float(agent.heading_theta))
        if abs(alpha) < self.deadband_rad:
            alpha = 0.0

        wheelbase, max_steer = self._geometry(agent)
        ld = max(0.5, math.hypot(tx - pos[0], ty - pos[1]))
        wheel_angle = math.atan2(2.0 * wheelbase * math.sin(alpha), ld)
        raw = float(np.clip(wheel_angle / max_steer, -1.0, 1.0))
        steering = float(np.clip(raw, self._last_steer - self.steer_rate,
                                 self._last_steer + self.steer_rate))
        self._last_steer = steering

        # Slow down for sharp turns so the robot can actually make the corner.
        turn_scale = max(0.25, 1.0 - abs(alpha) / math.pi)
        v_target = float(np.clip(target_speed * turn_scale, 0.0, self.max_speed))
        throttle = float(np.clip(self.speed_kp * (v_target - speed), -1.0, 1.0))
        return [steering, throttle]


class WMPlanner:
    """Ask CrowdWM for a plan every `replan_period` env steps, track it in between."""

    def __init__(self, client, camera, frame, scene, controller,
                 env_dt=0.1, replan_period=8, goal_mode="auto", goal_lookahead=20.0,
                 agent_idx=0, on_image=None, server_fps=SERVER_FPS,
                 bootstrap_speed=1.2, goal_reach_threshold=GOAL_REACH_THRESHOLD):
        self.client = client
        self.camera = camera
        self.frame = frame
        self.scene = scene
        self.controller = controller
        self.env_dt = env_dt
        self.replan_period = max(1, replan_period)
        self.goal_mode = goal_mode
        self.goal_lookahead = goal_lookahead
        self.agent_idx = agent_idx
        self.on_image = on_image
        self.server_fps = server_fps
        self.bootstrap_speed = bootstrap_speed
        self.waypoint = (WaypointGoal(goal_lookahead, goal_reach_threshold)
                         if goal_mode == "waypoint" else None)
        self.goal_dists = []

        self.path = []
        self.plan_speed = 0.0
        self.prev_velocity = (0.0, 0.0)
        self.remaining_time = 0.0
        self.steps_since_plan = 10 ** 9
        self.num_calls = 0
        self.num_failures = 0
        self.total_latency = 0.0

    def velocity(self, agent):
        """Planar velocity, with AnchorClientWM's bootstrap for a standing start.

        The policy is given no explicit heading -- it infers which way the agent
        faces from its velocity. At spawn the agent is stationary, so a literal
        [0, 0] tells it nothing and the first plan comes back pointing in an
        arbitrary world direction (measured: 64 degrees off the agent's actual
        heading, which the tracker then dutifully steers into, straight off the
        route). AnchorClientWM had the same hole and filled it with
        `seedSelfVelocityFromRigidbody` / `PrimeSelfMotionState`; this is the
        same idea, using the heading the agent is already facing.
        """
        vx, vy = _planar(agent.velocity)
        if vx * vx + vy * vy > 1e-6 or self.bootstrap_speed <= 0:
            return vx, vy
        theta = float(agent.heading_theta)
        return (self.bootstrap_speed * math.cos(theta),
                self.bootstrap_speed * math.sin(theta))

    def _init_remaining_time(self, agent):
        """`InitializeRemainingTime()`: 0.9 x the distance to the goal.

        Unity measured that to the goal it was actually steering at, which in
        the training scenes was never more than 19 m away. Measuring it against
        the whole 119 m benchmark route instead puts `remaining_time` at ~105,
        six times anything the policy saw in training.
        """
        if self.waypoint is not None:
            gx, gy = self.waypoint.position(agent)
            ax, ay = _planar(agent.position)
            dist = math.hypot(gx - ax, gy - ay)
        else:
            dist = remaining_route_length(agent)
        self.remaining_time = REMAINING_TIME_FACTOR * max(1.0, dist)

    def reset(self, agent):
        self.path = []
        self.plan_speed = 0.0
        self.prev_velocity = self.velocity(agent)
        self.goal_dists = []
        if hasattr(self.controller, "reset"):
            self.controller.reset()
        if self.waypoint is not None:
            self.waypoint.reset(agent)
        self._init_remaining_time(agent)
        self.steps_since_plan = 10 ** 9

    def _state(self, agent):
        pos = _planar(agent.position)
        vel = self.velocity(agent)
        if self.waypoint is not None:
            if self.waypoint.update(agent):
                self._init_remaining_time(agent)   # new leg, new time budget
            gx, gy = self.waypoint.position(agent)
        else:
            gx, gy = goal_position(agent, self.goal_mode, self.goal_lookahead)
        self.goal_dists.append(math.hypot(gx - pos[0], gy - pos[1]))
        near_agents, near_dynamic = self.scene.nearby(agent)
        return {
            "agent_idx": self.agent_idx,
            "current_velocity": self.frame.to_model(*vel),
            "previous_velocity": self.frame.to_model(*self.prev_velocity),
            "relative_goal_position": self.frame.to_model(gx - pos[0], gy - pos[1]),
            "remaining_time": max(1.0, self.remaining_time),
            "nearby_agents": near_agents,
            "nearby_dynamic_objects": near_dynamic,
            "group_rel_positions": [],
        }

    def _replan(self, agent):
        png = self.camera.capture_png(agent)
        if self.on_image is not None:
            self.on_image(png)
        state = self._state(agent)
        trajs = self.client.predict(png, state)
        traj = trajs[0]

        base = _planar(agent.position)
        path = []
        for row in traj:
            if row is None or len(row) < 2:
                continue
            dx, dy = self.frame.from_model(float(row[0]), float(row[1]))
            path.append((base[0] + dx, base[1] + dy))   # offsetsAreCumulative = true

        self.path = path
        self.prev_velocity = self.velocity(agent)
        self.steps_since_plan = 0
        self.num_calls += 1
        self.total_latency += self.client.last_latency_sec

        # The plan spans len(traj)/25 s; its average speed is the tracking target.
        if len(path) >= 2:
            length = sum(
                math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
                for i in range(1, len(path))
            )
            length += math.hypot(path[0][0] - base[0], path[0][1] - base[1])
            self.plan_speed = length / max(1e-3, len(traj) / self.server_fps)
        else:
            self.plan_speed = 0.0

    def act(self, agent):
        """One control step: replan if due, then track the current plan."""
        if self.steps_since_plan >= self.replan_period:
            try:
                self._replan(agent)
            except Exception as exc:              # server hiccup: coast on the old plan
                self.num_failures += 1
                self.steps_since_plan = 0
                if self.num_failures <= 3:
                    print("[crowdwm] predict failed (%s): %s" % (type(exc).__name__, exc))

        self.steps_since_plan += 1
        self.remaining_time = max(0.0, self.remaining_time - self.env_dt)
        return self.controller.act(agent, self.path, self.plan_speed)
