"""Open the on-screen window and screenshot what is actually in it.

The user sees only the FPS counter and the watermark, so the 2D overlay draws
but the 3D scene does not. `env.capture()` grabs the real window contents via
`engine.win.getScreenshot`, which tells us whether the window is genuinely empty
or just showing something unexpected -- and prints the window/display-region
geometry, the usual suspect when a compositor hands back a size the app did not
ask for.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval_crowdwm as E  # noqa: E402  (chdirs to the repo root)

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/window_probe.png"

# Reuse the harness's own config so this reproduces exactly what we run,
# only with the on-screen window turned on.
ns = E.parse_args(["--task", "socialnav", "--use-render",
                   "--window-size", "1200", "900"])
env = E.make_env(ns)
try:
    env.reset(seed=1)
    for _ in range(20):
        env.step([0.0, 0.3])

    win = env.engine.win
    print("window props   :", win.getProperties())
    print("window size    : %d x %d" % (win.getXSize(), win.getYSize()))
    print("display regions: %d" % win.getNumDisplayRegions())
    for i in range(win.getNumDisplayRegions()):
        dr = win.getDisplayRegion(i)
        print("  dr[%d] dims=(%.3f, %.3f, %.3f, %.3f) active=%s camera=%s"
              % (i, dr.getLeft(), dr.getRight(), dr.getBottom(), dr.getTop(),
                 dr.isActive(), dr.getCamera()))

    mc = getattr(env.engine, "main_camera", None)
    print("main_camera    :", mc)
    if mc is not None and getattr(mc, "camera", None) is not None:
        print("  camera pos   :", mc.camera.getPos())
        print("  camera hpr   :", mc.camera.getHpr())
    print("agent pos      :", env.agents["default_agent"].position)

    env.capture(OUT)
    print("screenshot     :", OUT)
finally:
    env.close()
