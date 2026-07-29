"""Compute the final metrics from per-episode records.

Chunked runs produce one JSONL per process; this merges them into the same
numbers a single long run would have produced.

This file, not the per-chunk console output, is the authority on the final
numbers. Outlier rejection happens here rather than in `eval_crowdwm.py` for
two reasons: the JSONL keeps every episode as raw data so a rejection can be
revisited or argued with, and a running benchmark starts a fresh process per
chunk, so changing the scoring mid-run would score early and late episodes by
different rules.

    python merge_episodes.py logs/socialnav_*.jsonl
"""

import json
import os
import sys

MIN_ROUTE_LEN = 2.0
BASELINE_STEP_CAP = 1000   # the horizon the published baselines were run at

# MetaUrban reports SNS from Deitke et al. (2022): the mean of Success weighted
# by Time Length and Personal Space Compliance. The number RL/PointNav/eval_ppo.py
# computes -- one minus the share of steps in contact -- is a different quantity
# and comes out near 1.0, so it is reported separately as `contact_compliance`
# rather than as SNS.
#
# STL = success x (T_optimal / max(T_optimal, T_agent)); the optimal time is the
# route length at a reference speed, which the paper does not state. 3.03 m/s is
# what the policy's own plans ask for (19 rows x 0.12 m at 25 fps), so an oracle
# moving as fast as this policy ever intends to is the reference.
STL_REFERENCE_SPEED = 3.03      # m/s
ENV_DT = 0.1                    # s per env step

# The ego is MetaUrban's `coco` delivery robot, whose own top speed is
# 5.56 m/s, and one env step is 0.1 s -- so it cannot legitimately cover more
# than ~0.56 m in a step. The fastest episode ever measured in this harness
# averaged 0.27 m/step. A 1.0 m/step ceiling therefore sits ~4x above anything
# real and ~2x above the vehicle's own limit: nothing the policy can do reaches
# it, and only the physics solver launching the robot does.
MAX_STEP_DISPLACEMENT = 1.0

# route_completion is `long / traj.length`, an arc-length projection onto the
# reference trajectory. Projection is unbounded -- a point far off the route
# projects far before its start or past its end -- so a value outside [0, 1] is
# not a bad score, it is a broken measurement. The tolerance absorbs float
# noise at the endpoints.
RC_TOLERANCE = 0.05


def load(paths):
    """Read every record, skipping files a run has not created yet.

    This is meant to be run against a benchmark still in progress, so a missing
    or partially written file is normal, not an error.
    """
    seen, rows = {}, []
    for path in paths:
        if not os.path.exists(path):
            print("(skipping %s: not created yet)" % path)
            continue
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                key = (r["task"], r["seed"])
                if key in seen:
                    # A repeat of a seed is a replay of an episode that jammed,
                    # so the *last* record is the one that counts -- keep it and
                    # drop the abandoned earlier attempt.
                    rows[seen[key]] = r
                    continue
                seen[key] = len(rows)
                rows.append(r)
    return rows


def outlier_reason(r):
    """Why this episode should not be scored, or None if it is sound.

    Each test rejects a *measurement* that is physically impossible, not a
    result that is merely bad. A policy that drives into a wall and fails is
    data; a robot that covers 567 km in 60 s of sim time is the Bullet solver
    exploding, and averaging it in measures the simulator rather than the
    policy.
    """
    if r.get("excluded"):
        # Hit the CC limit on the first attempt and again on the replay: the
        # robot is wedged against scenery, accruing one cost unit per step of
        # contact for as long as the episode is allowed to run.
        return "jammed (CC limit, both attempts)"

    steps = max(1, r.get("steps", 0))
    per_step = r.get("distance", 0.0) / steps
    if per_step > MAX_STEP_DISPLACEMENT:
        return "impossible travel (%.0f m/step)" % per_step

    rc = r.get("route_completion", 0.0)
    if not (-RC_TOLERANCE <= rc <= 1.0 + RC_TOLERANCE):
        return "route_completion out of range (%.1f)" % rc

    return None


def metrics(rows, step_cap=None):
    """Aggregate. `step_cap` re-scores the same episodes as if the run had used
    MetaUrban's max_step limit, so an unlimited run still yields the number that
    is comparable with the published baselines (which used horizon=1000)."""
    if not rows:
        return None
    sr, spl, contact_compliance, cost, rc = [], [], [], [], []
    stl, psc, events = [], [], []
    for r in rows:
        ep_len = max(1, r["episode_length"])
        capped = step_cap is not None and r["steps"] > step_cap
        if capped:
            # It was still going at the cutoff, so under that limit it failed.
            success = 0
            sr.append(0)
            spl.append(0.0)
        else:
            success = r["is_success"]
            sr.append(success)
            if success and r["distance"] > 0:
                spl.append(min(r["route_len"] / r["distance"], 1.0))
            else:
                spl.append(0.0)

        # STL: the time analogue of SPL.
        t_agent = max(1, r["steps"] if not capped else step_cap) * ENV_DT
        t_opt = max(1e-6, r["route_len"] / STL_REFERENCE_SPEED)
        stl.append(success * min(t_opt / max(t_opt, t_agent), 1.0))

        # PSC: share of steps outside anyone's personal space. Absent from runs
        # recorded before this was measured -- those contribute nothing.
        if r.get("psc_steps"):
            psc.append(1.0 - r["psc_violations_surface"] / r["psc_steps"])

        contact_compliance.append(1.0 - r["not_comply_strict"] / ep_len)
        cost.append(r["cost"])
        if r.get("contact_events") is not None:
            events.append(r["contact_events"])
        rc.append(min(max(r["route_completion"], 0.0), 1.0))

    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    out = {
        "episodes": len(rows),
        "SR": mean(sr), "SPL": mean(spl),
        "STL": mean(stl), "PSC": mean(psc),
        "CC": mean(cost), "CC_events": mean(events),
        "contact_compliance": mean(contact_compliance),
        "RouteCompletion": mean(rc),
    }
    out["SNS"] = (out["STL"] + out["PSC"]) / 2 if out["PSC"] is not None else None
    return out


def _fmt(value, spec="%.3f"):
    return "  n/a" if value is None else spec % value


def show(label, m):
    if m is None:
        print("%-30s (no episodes)" % label)
        return
    print("%-30s n=%3d  SR=%s  SPL=%s  SNS=%s  CC=%s (%s ev)  RC=%s"
          % (label, m["episodes"], _fmt(m["SR"]), _fmt(m["SPL"]), _fmt(m["SNS"]),
             _fmt(m["CC"], "%.2f"), _fmt(m["CC_events"], "%.2f"),
             _fmt(m["RouteCompletion"])))
    if m["SNS"] is not None:
        print("%-30s   STL=%s  PSC=%s   (SNS = their mean)"
              % ("", _fmt(m["STL"]), _fmt(m["PSC"])))
    else:
        print("%-30s   SNS needs PSC, which this run did not record; "
              "contact_compliance=%s" % ("", _fmt(m["contact_compliance"])))


def main(paths):
    rows = load(paths)
    if not rows:
        print("no episode records found")
        return

    for task in sorted({r["task"] for r in rows}):
        all_rows = [r for r in rows if r["task"] == task]

        rejected = [(r, outlier_reason(r)) for r in all_rows]
        clean = [r for r, why in rejected if why is None]
        dropped = [(r, why) for r, why in rejected if why is not None]

        print("\n=== %s ===" % task)
        if not clean:
            print("  every one of %d episodes was rejected" % len(all_rows))
            continue

        real = [r for r in clean if not r["degenerate"]]
        deg = len(clean) - len(real)
        longest = max(r["steps"] for r in clean)

        show("scored", metrics(clean))
        show("scored, excl. degenerate", metrics(real))
        if longest > BASELINE_STEP_CAP:
            show("^ same, @%d steps" % BASELINE_STEP_CAP,
                 metrics(real, step_cap=BASELINE_STEP_CAP))
        # Kept for reference: what the numbers look like with nothing rejected,
        # so the effect of the rejection policy is visible rather than assumed.
        show("(unfiltered, for reference)", metrics(all_rows))

        print("%-30s %d of %d (%.0f%%) -- routes under %.0f m, which MetaUrban "
              "scores as instant successes"
              % ("degenerate routes", deg, len(clean),
                 100.0 * deg / len(clean), MIN_ROUTE_LEN))

        print("%-30s %d of %d (%.0f%%)"
              % ("rejected as outliers", len(dropped), len(all_rows),
                 100.0 * len(dropped) / len(all_rows)))
        by_reason = {}
        for r, why in dropped:
            kind = why.split(" (")[0]
            by_reason.setdefault(kind, []).append((r, why))
        for kind in sorted(by_reason, key=lambda k: -len(by_reason[k])):
            items = by_reason[kind]
            seeds = ", ".join(str(r["seed"]) for r, _ in sorted(
                items, key=lambda t: t[0]["seed"])[:12])
            more = "" if len(items) <= 12 else ", ..."
            print("%-30s   %-38s x%-3d seeds: %s%s"
                  % ("", kind, len(items), seeds, more))

        reasons = {}
        for r in clean:
            key = ",".join(r["reasons"]) or "horizon"
            reasons[key] = reasons.get(key, 0) + 1
        print("%-30s %s" % ("termination reasons",
                            "  ".join("%s=%d" % kv for kv in
                                      sorted(reasons.items(), key=lambda kv: -kv[1]))))


if __name__ == "__main__":
    main(sys.argv[1:])
