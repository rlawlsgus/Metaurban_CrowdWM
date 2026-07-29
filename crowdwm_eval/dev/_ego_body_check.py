"""Did the human footprint actually reach the physics body?

Reads the ego's dimensions and its Bullet chassis shape's half-extents straight
out of the running sim, with and without the override, so the change is
confirmed at the collision shape rather than assumed from the flag.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval_crowdwm as E  # noqa: E402


def dims(argv, label):
    ns = E.parse_args(argv)
    env = E.make_env(ns)
    try:
        env.reset(seed=1)
        a = env.agents["default_agent"]
        print("%-18s WIDTH=%.3f  LENGTH=%.3f  HEIGHT=%.3f  MASS=%s"
              % (label, a.WIDTH, a.LENGTH, a.HEIGHT, getattr(a, "MASS", "?")))

        node = a.chassis.node() if hasattr(a, "chassis") else None
        if node is not None and node.getNumShapes():
            shape = node.getShape(0)
            half = getattr(shape, "getHalfExtentsWithMargin", None)
            if half is not None:
                h = half()
                print("%-18s bullet half-extents = (%.3f, %.3f, %.3f) -> "
                      "footprint %.2f x %.2f m"
                      % ("", h[0], h[1], h[2], 2 * h[0], 2 * h[1]))
        print("%-18s wheelbase F/R = %s / %s, lateral tyre = %s"
              % ("", getattr(a, "FRONT_WHEELBASE", "?"),
                 getattr(a, "REAR_WHEELBASE", "?"),
                 getattr(a, "LATERAL_TIRE_TO_CENTER", "?")))
    finally:
        env.close()


BASE = ["--task", "socialnav", "--server", "http://unused/predict"]

dims(BASE, "stock robot")
print()
dims(BASE + ["--ego-width", "0.44", "--ego-length", "0.44", "--ego-height", "1.7"],
     "human body")
