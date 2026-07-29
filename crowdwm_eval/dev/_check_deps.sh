#!/usr/bin/env bash
# Reports which apt packages MetaUrban needs are missing (no sudo required).
MISSING=""
for p in build-essential cmake libgl1 libglib2.0-0 libxrender1 libsm6 libxext6 libegl1 mesa-utils; do
    if dpkg -s "$p" >/dev/null 2>&1; then
        echo "OK   $p"
    else
        echo "MISS $p"
        MISSING="$MISSING $p"
    fi
done
echo
if [ -n "$MISSING" ]; then
    echo "sudo apt-get update && sudo apt-get install -y$MISSING"
else
    echo "all apt dependencies present"
fi
