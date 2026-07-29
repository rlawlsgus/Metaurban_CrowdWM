#!/usr/bin/env bash
# Pulls the ~500MB tiny asset set. No registration code needed -- that archive
# is not password protected. Enough to render scenes and validate the pipeline;
# the full set is still what the benchmark numbers should be measured on.
set -euo pipefail
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/metaurban-repo
python metaurban/pull_asset.py --update --tiny
echo "asset version: $(cat metaurban/assets/version.txt 2>/dev/null || echo MISSING)"
