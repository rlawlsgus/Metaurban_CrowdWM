#!/usr/bin/env bash
# Builds the ORCA pybind extension MetaUrban's navigation needs.
set -x
for hook in "$HOME/miniconda3/etc/profile.d/conda.sh"; do
    [ -f "$hook" ] && . "$hook"
done
conda activate metaurban
which cmake make g++ python
cmake --version | head -1
cd /mnt/d/Users/iiixr/Documents/GitHub/Metaurban/metaurban-repo/metaurban/orca_algo
rm -rf build
mkdir -p build
cd build
cmake -DCMAKE_BUILD_TYPE=Release -DFULL_OUTPUT_FLAG=OFF -DFULL_LOG_FLAG=OFF -DMAPF_LOG_FLAG=OFF ..
make -j8
