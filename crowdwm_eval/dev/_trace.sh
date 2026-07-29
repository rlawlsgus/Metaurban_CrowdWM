#!/usr/bin/env bash
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
cd /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/crowdwm_eval
exec python trace_episode.py "$@"
