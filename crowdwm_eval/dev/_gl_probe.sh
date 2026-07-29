#!/usr/bin/env bash
# What GL does WSLg actually give us on-screen, and does the window path error?
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/metaurban-repo

echo "=== DISPLAY / WSLg ==="
echo "DISPLAY=${DISPLAY:-unset}  WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-unset}"
ls /mnt/wslg 2>/dev/null | head -5

echo
echo "=== GL strings via panda3d (onscreen window) ==="
DISPLAY="${DISPLAY:-:0}" python - <<'PY' 2>&1 | tail -40
from panda3d.core import loadPrcFileData, GraphicsPipeSelection
loadPrcFileData("", "window-type offscreen")
loadPrcFileData("", "notify-level-glgsg debug")
from direct.showbase.ShowBase import ShowBase
try:
    base = ShowBase()
    gsg = base.win.getGsg()
    print("VENDOR   :", gsg.getDriverVendor())
    print("RENDERER :", gsg.getDriverRenderer())
    print("VERSION  :", gsg.getDriverVersion())
    print("GLSL     :", gsg.getDriverShaderVersionMajor(), gsg.getDriverShaderVersionMinor())
except Exception as e:
    print("failed:", type(e).__name__, e)
PY
