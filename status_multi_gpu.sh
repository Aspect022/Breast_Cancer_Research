#!/usr/bin/env bash
# Progress of a start_multi_gpu.sh run.
cd "$(dirname "$(readlink -f "$0")")"
pid="$(cat logs/.multi_gpu.pid 2>/dev/null)"
if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then echo "● running (pid $pid)"; else echo "○ not running"; fi
echo; echo "── GPU queues ──"
for f in logs/gpu*_queue.log; do [[ -f "$f" ]] && echo "$(basename "$f" _queue.log): $(tail -1 "$f")"; done
echo; echo "── finished models per dataset/task ──"
for d in outputs/*_*/; do
  [[ "$d" == *_smoke* ]] && continue
  n=$(ls "$d"*/summary.json 2>/dev/null | wc -l); echo "  $(basename "$d"): $n"
done
echo; echo "── errors ──"
grep -h "ERROR running" logs/gpu*_*_*_*.log 2>/dev/null | sort -u | tail -10 || true
command -v nvidia-smi >/dev/null && { echo; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; }
