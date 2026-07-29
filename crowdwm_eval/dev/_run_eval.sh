#!/usr/bin/env bash
# Runs eval_crowdwm.py in the WSL `metaurban` conda env. Args pass through.
#
# From Windows PowerShell:
#   wsl -d Ubuntu-22.04 -- bash /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval/_run_eval.sh --task socialnav ...
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval
exec python eval_crowdwm.py "$@"
