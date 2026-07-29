#!/usr/bin/env bash
# Renders the policy's third-person view. Args are passed through to preview.py.
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval
exec python preview.py "$@"
