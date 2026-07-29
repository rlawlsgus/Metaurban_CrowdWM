#!/usr/bin/env bash
# The diagnostics in dev/ import the harness from the parent directory. They
# used to sit beside it, so their sys.path line pointed at their own folder.
set -uo pipefail
cd "$(dirname "$0")"

OLD='sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))'
NEW='sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))'

for f in _ego_body_check.py _profile.py _traj_dump.py _window_probe.py; do
    [ -e "$f" ] || continue
    python3 - "$f" "$OLD" "$NEW" <<'PY'
import sys
path, old, new = sys.argv[1:4]
text = open(path).read()
if old in text:
    open(path, "w").write(text.replace(old, new))
    print("fixed", path)
else:
    print("no change needed", path)
PY
done
