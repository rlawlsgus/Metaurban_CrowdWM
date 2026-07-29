#!/usr/bin/env bash
# MetaUrban benchmark setup for WSL Ubuntu-22.04.
#
#   bash crowdwm_eval/setup_wsl.sh
#
# Idempotent: re-running skips what is already in place.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${ROOT:-$(dirname "$HERE")}"
REPO="$ROOT/metaurban-repo"
ENV_NAME="${ENV_NAME:-metaurban}"
METAURBAN_GIT="${METAURBAN_GIT:-https://github.com/metadriverse/metaurban.git}"

echo "=== [0/6] metaurban checkout ==="
# Upstream is a separate clone with its own .git, deliberately not vendored
# here -- see the root .gitignore.
if [ -d "$REPO/metaurban" ]; then
    echo "already present: $REPO"
else
    git clone -b main --depth 1 "$METAURBAN_GIT" "$REPO"
fi

echo "=== [1/6] system packages ==="
# Ubuntu-22.04 already ships build-essential and the GL/X libs metaurban needs.
# cmake comes from conda below, so this script needs no sudo at all. Run
# dev/_check_deps.sh if you want the current state.
bash "$(dirname "$0")/dev/_check_deps.sh" || true

echo "=== [2/6] conda env '$ENV_NAME' (python 3.9) ==="
# A non-interactive shell does not read .bashrc, so conda's init block never
# runs; source it directly before giving up.
if ! command -v conda >/dev/null 2>&1; then
    for hook in "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh"; do
        [ -f "$hook" ] && . "$hook" && break
    done
fi
if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found in WSL. Install Miniconda first:" >&2
    echo "  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh" >&2
    echo "  bash Miniconda3-latest-Linux-x86_64.sh -b -p \$HOME/miniconda3" >&2
    echo "  \$HOME/miniconda3/bin/conda init bash && exec bash" >&2
    exit 1
fi
eval "$(conda shell.bash hook)"
conda env list | grep -qE "^${ENV_NAME}\s" || conda create -y -n "$ENV_NAME" python=3.9
conda activate "$ENV_NAME"

echo "=== [3/6] metaurban + deps ==="
cd "$REPO"
pip install -e .
conda install -y pybind11 cmake -c conda-forge
pip install stable_baselines3 imitation tensorboard wandb scikit-image pyyaml gdown
pip install requests opencv-python pillow

echo "=== [4/6] ORCA algorithm ==="
# Same flags as metaurban/orca_algo/compile.sh, but driven from here so a stale
# build/ directory can't leave cmake pointed at the wrong source dir.
cd "$REPO/metaurban/orca_algo"
rm -rf build
mkdir -p build
cd build
cmake -DCMAKE_BUILD_TYPE=Release -DFULL_OUTPUT_FLAG=OFF -DFULL_LOG_FLAG=OFF -DMAPF_LOG_FLAG=OFF ..
make -j"$(nproc)"
cd "$REPO"

echo "=== [5/6] assets ==="
# Assets need a one-time registration (https://forms.office.com/r/tFBRFk7u4E);
# the form returns the password pull_asset.py prompts for, so this step is
# interactive. SKIP_ASSETS=1 defers it.
if [ "${SKIP_ASSETS:-0}" = "1" ]; then
    echo "skipped (SKIP_ASSETS=1) -- run 'python metaurban/pull_asset.py --update' yourself"
else
    python metaurban/pull_asset.py --update
fi

echo
echo "Setup done. Smoke test:"
echo "  conda activate $ENV_NAME"
echo "  cd $REPO && python metaurban/examples/tiny_example.py"
echo
echo "Then run the CrowdWM benchmark:"
echo "  cd $ROOT/crowdwm_eval"
echo "  python eval_crowdwm.py --task socialnav --server http://<wm-server>/predict"
