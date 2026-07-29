#!/usr/bin/env bash
# MetaUrban benchmark setup on lab-server (headless, multi-GPU).
#
#   scp -r metaurban-repo crowdwm_eval lab-server:~/metaurban_bench/
#   ssh lab-server bash ~/metaurban_bench/crowdwm_eval/setup_labserver.sh
#
# Differs from setup_wsl.sh in three ways:
#   * conda lives at ~/anaconda3 here, not ~/miniconda3
#   * there is no X server, so rendering goes through EGL (`p3headlessgl`).
#     Measured working: eglGraphicsPipe -> "NVIDIA A100-SXM4-80GB", real GPU
#     acceleration, no Xvfb needed.
#   * the GPU has to be chosen explicitly. Panda3D's `egl-device-index` maps
#     1:1 onto the nvidia-smi index (verified for 0..7). Left alone it grabs
#     device 0, which on this box is somebody else's job at 100% and 75/80 GB.
#
# Assets are copied in rather than pulled: pull_asset.py prompts for a
# registration password, and we already have version 0.0.1 locally.
#
# Idempotent: re-running skips what is already in place.
set -euo pipefail

BENCH="${BENCH:-$HOME/metaurban_bench}"
REPO="$BENCH/metaurban-repo"
ENV_DIR="${ENV_DIR:-$BENCH/env}"
CONDA="${CONDA:-$HOME/anaconda3}"

echo "=== [1/5] preconditions ==="
[ -d "$REPO/metaurban" ] || { echo "no repo at $REPO -- scp it first" >&2; exit 1; }
for d in assets assets_pedestrain; do
    n=$(find "$REPO/metaurban/$d" -type f 2>/dev/null | wc -l)
    echo "  $d: $n files$([ "$n" -lt 50 ] && echo '   <-- LOOKS INCOMPLETE')"
done
echo "  conda: $("$CONDA/bin/conda" --version)"
echo "  gpus : $(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')"

echo "=== [2/5] conda env (python 3.9) ==="
if [ ! -x "$ENV_DIR/bin/pip" ]; then
    "$CONDA/bin/conda" create -y -p "$ENV_DIR" python=3.9 pip
fi
PY="$ENV_DIR/bin/python"
PIP="$ENV_DIR/bin/pip"
$PY --version

echo "=== [3/5] metaurban + deps ==="
cd "$REPO"
$PIP install -q -e .
"$CONDA/bin/conda" install -y -p "$ENV_DIR" pybind11 cmake -c conda-forge 2>&1 | tail -2
$PIP install -q stable_baselines3 imitation tensorboard wandb scikit-image pyyaml gdown
$PIP install -q requests opencv-python pillow

echo "=== [4/5] ORCA extension ==="
if ls "$REPO"/metaurban/orca_algo/build/bind*.so >/dev/null 2>&1; then
    echo "  already built: $(ls "$REPO"/metaurban/orca_algo/build/bind*.so)"
else
    cd "$REPO/metaurban/orca_algo"
    rm -rf build && mkdir -p build && cd build
    PATH="$ENV_DIR/bin:$PATH" cmake -DCMAKE_BUILD_TYPE=Release \
        -DFULL_OUTPUT_FLAG=OFF -DFULL_LOG_FLAG=OFF -DMAPF_LOG_FLAG=OFF .. >/dev/null
    make -j16 2>&1 | tail -3
fi

echo "=== [5/5] headless render check on GPU ${EGL_DEVICE:-6} ==="
cd "$REPO"
EGL_DEVICE="${EGL_DEVICE:-6}" $PY - <<'PY'
import os
from panda3d.core import loadPrcFileData
loadPrcFileData("", "load-display p3headlessgl")
loadPrcFileData("", "audio-library-name null")
loadPrcFileData("", "window-type offscreen")
loadPrcFileData("", "egl-device-index %s" % os.environ.get("EGL_DEVICE", "6"))
from direct.showbase.ShowBase import ShowBase
base = ShowBase(windowType="offscreen")
gsg = base.win.getGsg()
print("  renderer:", gsg.getDriverRenderer())
for _ in range(5):
    base.taskMgr.step()
print("  rendered OK")
PY

echo
echo "Setup done. Import check:"
echo "  cd $REPO && $PY -c 'import metaurban; print(metaurban.__file__)'"
echo
echo "The harness still needs a tunnel to the inference server, which this host"
echo "cannot reach directly. From the Windows box that can reach both:"
echo "  ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \\"
echo "      -R 18011:163.152.162.171:8011 lab-server"
echo "then run with --server http://127.0.0.1:18011/predict"
