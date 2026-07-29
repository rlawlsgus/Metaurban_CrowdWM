"""HTTP client for the CrowdWM inference server (OverMindWM `/predict`).

The request format mirrors `AnchorClientWM.cs` (single-agent, non-OverMind path)
and `CrowdWM/Eval/wm_agent/client.py`, so the same server binary serves both the
Unity deployment and this MetaUrban benchmark harness.

Response shapes accepted (in priority order):
    {"outputs": [[[dx,dz],...], ...K], "anchor_indices": [...], "latency_sec": f}
    {"output":  [[[dx,dz],...], ...K]}     # 3-D: list of trajectories
    {"output":  [[dx,dz],...]}             # 2-D: single trajectory
    [{"agent_idx": i, "output": ...}, ...] # OverMind batch reply, single element

Trajectory rows are *cumulative* planar offsets in the model frame, measured
from the agent position at request time, one row per 0.04 s (25 fps), ~0.8 s
total. A leading all-zero row is stripped (same as AnchorClientWM's
`startIndexHint`).
"""

import json

import requests

PRED_EPS = 1e-6


CONNECT_TIMEOUT = 3.05    # just over a multiple of the 3 s TCP retransmit window


class WMClient:
    """One `/predict` call per plan.

    Every request opens its own connection (`Connection: close`). A pooled
    session is faster, but a router blip left this harness with half a dozen
    sockets to the server stuck in FIN-WAIT-1 with unacked data and the run
    wedged on one of them for a quarter of an hour -- a pool hands those corpses
    straight back out. At one call per 0.8 s the handshake is not worth
    defending.
    """

    def __init__(self, server_url, timeout=10.0, num_samples=1):
        self.server_url = server_url
        # (connect, read): a dead peer must fail fast, but a busy GPU is allowed
        # to take its time answering.
        self.timeout = (CONNECT_TIMEOUT, timeout)
        self.num_samples = num_samples
        self.last_latency_sec = 0.0
        self.last_anchor_idx = None

    def predict(self, image_png, state, num_samples=None):
        """Return a list of trajectories, each a list of [dx, dz] cumulative offsets.

        `state` keys mirror the Unity payload:
            agent_idx, current_velocity[2], previous_velocity[2],
            relative_goal_position[2], remaining_time (float),
            nearby_agents (5x5), nearby_dynamic_objects (3x4),
            group_rel_positions (list of [dx, dz])
        """
        k = self.num_samples if num_samples is None else num_samples
        data = {
            "agent_idx": str(state.get("agent_idx", 0)),
            "goal_position": json.dumps([state["relative_goal_position"]]),
            "relative_goal_position": json.dumps(state["relative_goal_position"]),
            "remaining_time": "[%.2f]" % state["remaining_time"],
            "group_rel_positions": json.dumps([state.get("group_rel_positions", [])]),
            "current_velocity": json.dumps(state["current_velocity"]),
            "previous_velocity": json.dumps(state["previous_velocity"]),
            "nearby_agents": json.dumps(state["nearby_agents"]),
            "nearby_dynamic_objects": json.dumps(state["nearby_dynamic_objects"]),
            "num_samples": str(k),
        }
        files = {
            "image_0": ("capture.png", image_png, "image/png"),
            "cur_img": ("cur_img.png", image_png, "image/png"),
        }
        r = requests.post(self.server_url, data=data, files=files,
                          timeout=self.timeout, headers={"Connection": "close"})
        try:
            r.raise_for_status()
            return self._parse(r.json(), k)
        finally:
            r.close()

    @staticmethod
    def _strip_leading_zero(traj):
        if traj and len(traj[0]) >= 2 and abs(traj[0][0]) < PRED_EPS and abs(traj[0][1]) < PRED_EPS:
            return traj[1:]
        return traj

    def _parse(self, data, num_samples):
        # OverMind batch reply: a list of per-agent dicts.
        if isinstance(data, list):
            if not data:
                raise ValueError("server returned an empty list")
            data = data[0]
        if isinstance(data, dict) and "results" in data:
            results = data["results"]
            data = results[0] if isinstance(results, list) and results else results

        self.last_latency_sec = float(data.get("latency_sec", data.get("latency", 0.0)) or 0.0)
        self.last_anchor_idx = data.get("anchor_idx")

        if data.get("outputs"):
            trajs = data["outputs"]
        else:
            out = data.get("output") or data.get("traj") or data.get("prediction")
            if not out:
                raise ValueError("server response has no output: %s" % str(data)[:200])
            # 3-D (list of trajectories) vs 2-D (single trajectory)
            trajs = out if isinstance(out[0][0], (list, tuple)) else [out]

        trajs = [self._strip_leading_zero(t) for t in trajs]
        trajs = [t for t in trajs if t]
        if not trajs:
            raise ValueError("server returned only empty trajectories")
        return trajs[:num_samples] if num_samples else trajs
