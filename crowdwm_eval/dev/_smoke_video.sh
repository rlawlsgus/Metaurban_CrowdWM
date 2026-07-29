#!/usr/bin/env bash
# Prove the mp4 recorder writes a real, decodable file before a long run
# depends on it.
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1
. "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate metaurban
OUT="/tmp/_vid_smoke"
rm -rf "$OUT"

python -u eval_crowdwm.py \
    --task socialnav --server "${1:-http://163.152.162.171:8011/predict}" \
    --start-seed 1 --num-episodes 1 \
    --goal-mode waypoint --goal-lookahead 12 --replan-period 4 \
    --server-fps 25 --max-speed 4.0 --horizon 0 --max-steps 400 \
    --stall-steps 300 --no-out-of-road-done --cc-limit 10 \
    --keep-degenerate --log-every 1 \
    --record-dir "$OUT" --record-mode "${2:-policy}" 2>&1 \
    | grep -v -e pkg_resources -e "from pkg_resources" | grep -e "seed=" -e "episodes="

echo
echo "=== files written ==="
ls -la "$OUT" 2>/dev/null | grep -v '^total' | sed 's/^/  /'

echo
echo "=== is it decodable? ==="
python - "$OUT" <<'PY'
import glob, os, sys
import cv2
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.mp4"))):
    cap = cv2.VideoCapture(p)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    ok, frame = cap.read()
    cap.release()
    print("  %s: %dx%d %d frames @%.1f fps (%.1f s), first frame readable=%s, %.1f KB"
          % (os.path.basename(p), w, h, n, fps, n / max(fps, 1e-6), ok,
             os.path.getsize(p) / 1024.0))
PY
