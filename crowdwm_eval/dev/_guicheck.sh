#!/usr/bin/env bash
# Why is there no window? Check the three things that can silently swallow it:
# the flag never reaching the process, DISPLAY unset inside it, or WSLg being
# down after a `wsl --shutdown`.
LOGS="/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval/logs"
P="$(pgrep -f 'eval_crowdwm.py --task' | head -1)"

echo "=== does the running process actually have --use-render? ==="
if [ -n "$P" ]; then
    tr '\0' ' ' < /proc/"$P"/cmdline | tr ' ' '\n' \
        | grep -e use-render -e window-size -A1 | sed 's/^/  /' \
        || echo "  NOT PRESENT -- the flag never reached the process"
else
    echo "  no eval process running"
fi

echo
echo "=== DISPLAY inside that process ==="
if [ -n "$P" ]; then
    tr '\0' '\n' < /proc/"$P"/environ | grep -e ^DISPLAY -e ^WAYLAND -e ^XDG_RUNTIME \
        | sed 's/^/  /' || echo "  DISPLAY is UNSET in the process environment"
fi

echo
echo "=== WSLg alive? ==="
ls -d /mnt/wslg 2>/dev/null && echo "  /mnt/wslg present" || echo "  /mnt/wslg MISSING"
ls -l /tmp/.X11-unix/ 2>/dev/null | sed 's/^/  /' || echo "  no X11 socket dir"
pgrep -a -f "weston|Xwayland" | cut -c1-70 | sed 's/^/  /' || echo "  no weston/Xwayland process"

echo
echo "=== can a window open right now? ==="
DISPLAY=:0 timeout 25 python - <<'PY' 2>&1 | tail -4 | sed 's/^/  /'
from panda3d.core import loadPrcFileData
loadPrcFileData("", "window-title wslg probe")
loadPrcFileData("", "win-size 320 200")
try:
    from direct.showbase.ShowBase import ShowBase
    b = ShowBase()
    print("WINDOW OK:", b.win, b.win.getGsg().getDriverRenderer())
except Exception as e:
    print("WINDOW FAILED %s: %s" % (type(e).__name__, e))
PY

echo
echo "=== X / display errors in the gui log ==="
G="$(ls -1t "$LOGS"/socialnav_*_gui.log 2>/dev/null | head -1)"
if [ -n "$G" ]; then
    grep -i -e "x11" -e "display" -e "could not open" -e "glx" -e "egl" -e "window" "$G" \
        | tail -8 | sed 's/^/  /' || echo "  (none)"
    echo "  --- progress ---"
    grep -e "seed=" "$G" | tail -3 | sed 's/^/  /'
fi
exit 0
