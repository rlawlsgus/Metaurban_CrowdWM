#!/usr/bin/env bash
# Score a run from its per-episode records.
#
#   bash merge.sh                       # the newest run
#   bash merge.sh logs/*_20260729_153645.jsonl   # a specific one
#
# Defaults to the newest stamp rather than the *_latest symlinks: those point at
# whichever task wrote last, so with one task still going they silently mix two
# runs together.
set -uo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"

. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban

if [ "$#" -gt 0 ]; then
    exec python merge_episodes.py "$@"
fi

shopt -s nullglob
NEWEST="$(ls -1t logs/*_[0-9]*.jsonl 2>/dev/null | head -1)"
if [ -z "$NEWEST" ]; then
    echo "no episode records in logs/ yet"
    exit 1
fi
STAMP="$(basename "$NEWEST" | grep -o '[0-9]\{8\}_[0-9]\{6\}')"
echo "=== run $STAMP ==="
exec python merge_episodes.py logs/*_"$STAMP".jsonl
