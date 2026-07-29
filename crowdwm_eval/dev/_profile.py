"""Where does the wall clock go? Times env.step alone vs. a capture."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval_crowdwm as E
from bridge import ThirdPersonCam

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
ns = E.parse_args(["--task", "socialnav", "--obs", sys.argv[2] if len(sys.argv) > 2 else "state"])
env = E.make_env(ns)
try:
    t = time.time(); env.reset(seed=1); print("reset            %6.2f s" % (time.time() - t))
    agent = env.agents["default_agent"]
    cam = ThirdPersonCam(env.engine, width=ns.image_width, height=ns.image_height)

    env.step([0.0, 0.0])                      # warm up
    t = time.time()
    for _ in range(N):
        env.step([0.0, 0.2])
    step_s = (time.time() - t) / N
    print("env.step         %6.1f ms  (%d steps)" % (step_s * 1000, N))

    cam.capture_png(agent)                    # warm up
    t = time.time()
    for _ in range(20):
        cam.capture_png(agent)
    cap_s = (time.time() - t) / 20
    print("capture_png      %6.1f ms" % (cap_s * 1000))

    per_step = step_s + cap_s / 8.0           # default replan_period=8
    print("\nprojected: %.0f ms/step -> %.0f s per 1000-step episode"
          % (per_step * 1000, per_step * 1000))
finally:
    env.close()
