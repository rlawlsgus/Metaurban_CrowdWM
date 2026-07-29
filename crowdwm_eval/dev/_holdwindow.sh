#!/usr/bin/env bash
# Hold a plain Panda3D window open for N seconds so WSLg has something to show.
# If no window appears on the Windows side while this runs, the problem is
# WSLg, not MetaUrban.
SECS="${1:-90}"
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
export DISPLAY=:0
python - "$SECS" <<'PY'
import sys, time
from panda3d.core import loadPrcFileData
loadPrcFileData("", "window-title METAURBAN WSLG PROBE")
loadPrcFileData("", "win-size 800 600")
from direct.showbase.ShowBase import ShowBase
b = ShowBase()
p = b.win.getProperties()
print("window open=%s size=%sx%s title=%r" % (p.getOpen(), p.getXSize(), p.getYSize(), p.getTitle()))
sys.stdout.flush()
end = time.time() + float(sys.argv[1])
while time.time() < end:
    b.taskMgr.step()
PY
