"""Offline checks that need no MetaUrban assets and no inference server.

    python smoke_test.py

Covers the two things most likely to be silently wrong: the coordinate mapping
and the response parser.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bridge import Frame  # noqa: E402
from wm_client import WMClient  # noqa: E402


def check(name, cond):
    print("%-46s %s" % (name, "ok" if cond else "FAIL"))
    if not cond:
        raise AssertionError(name)


def test_frame_roundtrip():
    for mode in ("unity", "direct"):
        for fx in (False, True):
            for fz in (False, True):
                f = Frame(mode, flip_x=fx, flip_z=fz)
                for wx, wy in [(1.0, 0.0), (0.0, 1.0), (-2.5, 3.25), (0.0, 0.0)]:
                    mx, mz = f.to_model(wx, wy)
                    bx, by = f.from_model(mx, mz)
                    check("roundtrip %s fx=%d fz=%d (%.2f,%.2f)" % (mode, fx, fz, wx, wy),
                          abs(bx - wx) < 1e-9 and abs(by - wy) < 1e-9)


def _chirality(frame):
    """+1 if the mapping preserves turn direction, -1 if it mirrors it.

    A Unity yaw is atan2(x, z) and grows clockwise; a MetaUrban heading grows
    counter-clockwise. So a chirality-preserving map has d(model yaw) =
    -d(world heading), i.e. a world CCW turn stays a CCW turn.
    """
    import math
    thetas = []
    for psi in (0.0, 0.4):
        mx, mz = frame.to_model(math.cos(psi), math.sin(psi))
        thetas.append(math.atan2(mx, mz))
    d_theta = (thetas[1] - thetas[0] + math.pi) % (2 * math.pi) - math.pi
    return 1 if d_theta < 0 else -1


def test_frame_handedness():
    """`unity` and `direct` differ by a rotation; only the flips mirror."""
    u, d = Frame("unity"), Frame("direct")

    # `unity` puts MetaUrban forward on Unity's forward axis (+z) and
    # MetaUrban left on Unity's left (-x) -- no rotation offset.
    mfx, mfz = u.to_model(1.0, 0.0)
    mlx, mlz = u.to_model(0.0, 1.0)
    check("unity: forward -> +z", abs(mfx) < 1e-9 and mfz > 0)
    check("unity: left -> -x", mlx < 0 and abs(mlz) < 1e-9)

    # `direct` maps forward onto +x instead: a 90 deg rotation of the same
    # handedness, NOT a mirror.
    check("unity preserves turn direction", _chirality(u) == 1)
    check("direct preserves turn direction too", _chirality(d) == 1)
    check("direct is unity rotated, not mirrored", _chirality(u) == _chirality(d))

    # The flip flags are what actually mirror the world.
    check("flip_x mirrors", _chirality(Frame("unity", flip_x=True)) == -1)
    check("flip_z mirrors", _chirality(Frame("unity", flip_z=True)) == -1)
    check("flip_x + flip_z is a 180 deg rotation",
          _chirality(Frame("unity", flip_x=True, flip_z=True)) == 1)


def test_client_parse():
    c = WMClient("http://unused")
    traj = [[0.0, 0.0], [0.1, 0.2], [0.2, 0.4]]

    out = c._parse({"output": traj}, 1)
    check("parse 2-D output, leading zero stripped", out == [[[0.1, 0.2], [0.2, 0.4]]])

    out = c._parse({"outputs": [traj, traj], "latency_sec": 0.03}, 2)
    check("parse K-sample outputs", len(out) == 2)
    check("parse records latency", abs(c.last_latency_sec - 0.03) < 1e-9)

    out = c._parse({"output": [traj, traj]}, 1)
    check("parse 3-D output, truncated to K", len(out) == 1)

    out = c._parse([{"agent_idx": 0, "output": traj, "latency_sec": 0.05}], 1)
    check("parse OverMind batch reply", out[0] == [[0.1, 0.2], [0.2, 0.4]])

    try:
        c._parse({"latency_sec": 0.0}, 1)
        check("missing output raises", False)
    except ValueError:
        check("missing output raises", True)


if __name__ == "__main__":
    test_frame_roundtrip()
    test_frame_handedness()
    test_client_parse()
    print("\nall offline checks passed")
