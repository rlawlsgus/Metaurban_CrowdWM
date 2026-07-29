#!/usr/bin/env bash
# Installs Miniconda into $HOME/miniconda3 inside WSL. No sudo required.
set -euo pipefail

# Clean up a earlier botched install whose prefix was mangled by PowerShell.
rm -rf "$HOME/C:Usersiiixr" 2>/dev/null || true

if [ -x "$HOME/miniconda3/bin/conda" ]; then
    echo "ALREADY_INSTALLED"
else
    echo "downloading miniconda..."
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
    bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
    "$HOME/miniconda3/bin/conda" init bash >/dev/null
    rm -f /tmp/miniconda.sh
    echo "INSTALLED"
fi
"$HOME/miniconda3/bin/conda" --version
