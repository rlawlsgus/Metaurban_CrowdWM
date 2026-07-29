#!/usr/bin/env bash
# Downloads and extracts the MetaUrban assets.
#
#   ASSET_CODE=<code from the registration form> bash _pull_assets.sh
#
# pull_asset.py reads the code from stdin and shells out to `unzip -P`, so both
# the code and an unzip binary have to be in place first. unzip comes from
# conda-forge -- no sudo needed.
set -euo pipefail

: "${ASSET_CODE:?set ASSET_CODE to the code from https://forms.office.com/r/tFBRFk7u4E}"

. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban

command -v unzip >/dev/null 2>&1 || conda install -y -c conda-forge unzip

cd /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/metaurban-repo
printf '%s\n' "$ASSET_CODE" | python metaurban/pull_asset.py --update

echo
echo "asset version: $(cat metaurban/assets/version.txt 2>/dev/null || echo MISSING)"
ls metaurban/assets | head
