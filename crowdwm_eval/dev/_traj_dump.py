"""What exactly does the server return, and can the robot physically do it?

Two harness assumptions have never been checked against the real server:
  - the reply is 20 rows of cumulative offsets at 25 fps (so 0.8 s of motion)
  - the resulting speed is something the MetaUrban delivery robot can reach
If either is wrong, every plan is mis-timed and the controller chases a target
it can never hit.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import eval_crowdwm as E  # noqa: E402
from bridge import Frame, PurePursuit, SceneReader, ThirdPersonCam, WMPlanner, SERVER_FPS  # noqa: E402
from wm_client import WMClient  # noqa: E402

SERVER = sys.argv[1] if len(sys.argv) > 1 else "http://163.152.162.171:8011/predict"

ns = E.parse_args(["--task", "socialnav", "--server", SERVER])
env = E.make_env(ns)
try:
    env.reset(seed=1)
    agent = env.agents["default_agent"]

    print("=== agent limits ===")
    for attr in ("max_speed_m_s", "max_speed_km_h", "MASS", "LENGTH", "WIDTH", "HEIGHT"):
        print("  %-16s %s" % (attr, getattr(agent, attr, "n/a")))
    print("  config max_speed_km_h %s" % agent.config.get("max_speed_km_h"))
    print("  env dt           %.3f s" % (env.config["physics_world_step_size"]
                                         * env.config["decision_repeat"]))

    frame = Frame(mode=ns.frame)
    client = WMClient(SERVER, timeout=ns.timeout)
    planner = WMPlanner(client,
                        ThirdPersonCam(env.engine, width=ns.image_width,
                                       height=ns.image_height),
                        frame, SceneReader(env, frame), PurePursuit(),
                        replan_period=10 ** 9,
                        goal_mode=ns.goal_mode, goal_lookahead=ns.goal_lookahead)
    planner.reset(agent)

    png = planner.camera.capture_png(agent)
    state = planner._state(agent)
    traj = client.predict(png, state)[0]

    print("\n=== raw trajectory ===")
    print("  rows: %d   (harness assumes %g fps -> %.2f s of motion)"
          % (len(traj), SERVER_FPS, len(traj) / SERVER_FPS))
    prev = (0.0, 0.0)
    for i, row in enumerate(traj):
        x, z = float(row[0]), float(row[1])
        step = math.hypot(x - prev[0], z - prev[1])
        prev = (x, z)
        print("   [%2d] cum=(%+7.3f, %+7.3f)  |cum|=%6.3f m  step=%6.4f m" % (i, x, z, math.hypot(x, z), step))

    total = math.hypot(float(traj[-1][0]), float(traj[-1][1]))
    print("\n  net displacement %.3f m" % total)
    for fps in (25.0, 12.5, 10.0, 5.0):
        print("    if %5.1f fps -> %5.2f s span -> %5.2f m/s implied speed"
              % (fps, len(traj) / fps, total / (len(traj) / fps)))
finally:
    env.close()
