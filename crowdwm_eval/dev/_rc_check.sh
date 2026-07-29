#!/usr/bin/env bash
# route_completion is long/traj.length where `long` is the agent's arc-length
# projection onto the reference trajectory. With out_of_road termination
# disabled the agent can wander arbitrarily far off route, and the projection
# of a far-away point is not bounded -- so RC can run hugely negative. Check
# how widespread that is before trusting any RC number from this run.
LOGS="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval/logs"
J="$(ls -1t "$LOGS"/socialnav_2*.jsonl 2>/dev/null | head -1)"
. "$HOME/miniconda3/etc/profile.d/conda.sh" >/dev/null 2>&1
conda activate metaurban >/dev/null 2>&1
python - "$J" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
kept = [r for r in rows if not r.get("excluded")]
rc = sorted(r["route_completion"] for r in kept)
neg = [r for r in kept if r["route_completion"] < 0]
print("file: %s" % sys.argv[1].split("/")[-1])
print("episodes kept=%d excluded=%d" % (len(kept), len(rows) - len(kept)))
print()
print("route_completion:")
print("  min=%.2f  max=%.2f" % (rc[0], rc[-1]))
print("  negative: %d of %d (%.0f%%)" % (len(neg), len(kept), 100.0*len(neg)/max(1,len(kept))))
print("  sorted low 5 :", [round(v, 2) for v in rc[:5]])
print("  sorted high 5:", [round(v, 2) for v in rc[-5:]])
clipped = [min(max(v, 0.0), 1.0) for v in rc]
print("  mean as-is        = %.3f" % (sum(rc)/len(rc)))
print("  mean clipped[0,1] = %.3f   <- the meaningful one" % (sum(clipped)/len(clipped)))
print()
print("the negative ones:")
for r in sorted(neg, key=lambda r: r["route_completion"])[:6]:
    print("  seed=%-3d rc=%-10.1f steps=%-5d dist=%-7.1f %s"
          % (r["seed"], r["route_completion"], r["steps"], r["distance"],
             ",".join(r["reasons"]) or "horizon"))
print()
print("termination mix:")
mix = {}
for r in kept:
    k = ",".join(r["reasons"]) or "horizon"
    mix[k] = mix.get(k, 0) + 1
for k, v in sorted(mix.items(), key=lambda kv: -kv[1]):
    print("  %-40s %d" % (k, v))
print()
print("steps: mean=%.0f max=%d" % (sum(r["steps"] for r in kept)/len(kept),
                                   max(r["steps"] for r in kept)))
PY
