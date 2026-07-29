#!/usr/bin/env bash
# Split a running eval's RSS into private vs file-backed. File-backed pages
# (the 5.5 GB of assets, mmapped) are shared between concurrent workers; only
# the anonymous part multiplies. That ratio decides how many workers fit.
PID="${1:-$(pgrep -f 'eval_crowdwm.py --task' | head -1)}"
[ -z "$PID" ] && { echo "no eval process running"; exit 1; }
echo "pid $PID"
grep -e ^VmRSS -e ^RssAnon -e ^RssFile -e ^RssShmem /proc/"$PID"/status | sed 's/^/  /'
echo
echo "  -> RssAnon is what each extra worker costs; RssFile is shared."
free -m | head -2 | sed 's/^/  /'
exit 0
