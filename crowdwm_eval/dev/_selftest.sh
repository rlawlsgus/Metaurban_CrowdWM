#!/usr/bin/env bash
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval
python - <<'PY'
import eval_crowdwm as E
import merge_episodes
a = E.parse_args(["--task", "socialnav"])
print("imports ok")
print("store_map          :", a.store_map)
print("goal_mode/lookahead:", a.goal_mode, a.goal_lookahead)
print("radii              :", a.nearby_agent_radius, a.nearby_dynamic_radius)
print("obs                :", a.obs)
PY
python smoke_test.py | tail -3
