#!/usr/bin/env bash
# Post-install verification: offline checks + import smoke test.
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval

echo "=== offline checks (frame + response parser) ==="
python smoke_test.py || exit 1

echo
echo "=== imports ==="
python - <<'PY'
import metaurban
from metaurban import SidewalkStaticMetaUrbanEnv, SidewalkDynamicMetaUrbanEnv
from metaurban.component.sensors.rgb_camera import RGBCamera
from metaurban.obs.image_obs import ImageStateObservation
print("metaurban", metaurban.constants.__name__, "ok")
import cv2, requests, numpy
print("cv2", cv2.__version__, "| numpy", numpy.__version__, "| requests", requests.__version__)
PY

echo
echo "=== eval_crowdwm.py argument wiring ==="
python - <<'PY'
import eval_crowdwm as e
for task in ("pointnav", "socialnav"):
    a = e.parse_args(["--task", task])
    print(task, "map=%s obj=%.1f lat=%.1f ext=%d scen=%d img=%dx%d" % (
        a.map, a.density_obj, a.max_lateral_dist, a.drivable_area_extension,
        a.num_scenarios, a.image_width, a.image_height))
PY
