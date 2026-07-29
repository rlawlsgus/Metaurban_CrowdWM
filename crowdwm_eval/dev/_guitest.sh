#!/usr/bin/env bash
# Build the env exactly as eval_crowdwm does with --use-render and report what
# MetaUrban actually did with the window, rather than inferring it from source.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
export DISPLAY="${DISPLAY:-:0}"
cd "$HERE/../metaurban-repo" || exit 1

python - <<'PY' 2>&1 | grep -v -e pkg_resources -e "from pkg_resources" | tail -25
import sys, time
sys.path.insert(0, "/mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval")
import eval_crowdwm as E

args = E.parse_args(["--task", "socialnav", "--use-render",
                     "--window-size", "1280", "720"])
cfg = E.build_config(args)
print("config window_size :", cfg.get("window_size"))
print("config use_render  :", cfg.get("use_render"))
print("config sensors     :", list(cfg["sensors"].keys()))

env = E.make_env(args)
print("post-init sensors  :", list(env.config["sensors"].keys()))
print("post-init win_size :", env.config["window_size"])
env.reset(seed=1)
eng = env.engine
print("main_window_disabled:", getattr(eng, "main_window_disabled", "?"))
print("render mode        :", eng.mode)
print("win                :", eng.win)
print("win size           : %dx%d" % (eng.win.getXSize(), eng.win.getYSize()))
print("win active         :", eng.win.isActive())
print("win is GraphicsWindow:", hasattr(eng.win, "getProperties"))
try:
    p = eng.win.getProperties()
    print("win props open=%s minimized=%s size=%s" % (p.getOpen(), p.getMinimized(), (p.getXSize(), p.getYSize())))
except Exception as e:
    print("no window properties:", e)
print("holding 15 s -- look for a window now")
for _ in range(150):
    env.step([0.0, 0.3])
    time.sleep(0.1)
env.close()
PY
