#!/usr/bin/env bash
# Quick progress report for the pipeline started with `bash start.sh`.
cd "$(dirname "$(readlink -f "$0")")"

echo "════════════ Breast Cancer pipeline status ════════════"
if [ -f logs/.active.pid ] && kill -0 "$(cat logs/.active.pid)" 2>/dev/null; then
    echo "State:   RUNNING (pid $(cat logs/.active.pid), started $(cat logs/.active.ts 2>/dev/null))"
else
    echo "State:   not running"
fi
LOG="$(ls -t logs/launcher_*.out 2>/dev/null | head -1)"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader \
        | sed 's/^/GPU:     /'
fi

if [ -n "$LOG" ]; then
    grep -m1 -E "W&B login OK|logging OFFLINE" "$LOG" | sed 's/^/W\&B:     /'
fi

if [ -f data/dataset_status.json ]; then
    python3 - <<'PY'
import json
s = json.load(open('data/dataset_status.json'))
ok = [k for k, v in s.items() if v.get('ok')]
bad = [k for k, v in s.items() if not v.get('ok')]
print(f"Data:    ready={ok}" + (f"  FAILED={bad}" if bad else ""))
PY
fi

echo "Done:    $(ls outputs/*/*/summary.json 2>/dev/null | wc -l) model runs finished"
for f in outputs/*/comparison.csv; do
    [ -f "$f" ] && echo "         $(basename "$(dirname "$f")"): $(($(wc -l < "$f") - 1)) models"
done
[ -f outputs_genomics/comparison_geo_tnbc.csv ] && echo "Genomics: done (outputs_genomics/comparison_geo_tnbc.csv)"

DLOGS=$(ls logs/*_binary.log logs/*_multi.log 2>/dev/null)
ERR=0; [ -n "$DLOGS" ] && ERR=$(cat $DLOGS | grep -c "ERROR running"); ERR=${ERR:-0}
[ "$ERR" -gt 0 ] && { echo "Errors:  $ERR failed model run(s):"; cat $DLOGS | grep "ERROR running" | tail -5 | sed 's/^/         /'; }

if [ -n "$LOG" ]; then
    echo "──────── last lines of $LOG ────────"
    tail -8 "$LOG"
fi
