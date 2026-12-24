#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════
#  start_multi_gpu.sh — the WHOLE study on a multi-GPU node (6–8 GPUs)
#
#      bash start_multi_gpu.sh            # auto-detects the GPU count
#      NUM_GPUS=6 bash start_multi_gpu.sh # force a plan (6 or 8; >=8 uses the 8-GPU plan)
#
#  Phase 1 (once, ~2–3 h): venv + PyTorch, W&B login, weight prefetch, all
#           dataset downloads, genomics (GEO TNBC pCR vs RD).
#  Phase 2: one job queue per GPU, all GPUs in parallel. BreakHis binary
#           (37 models) is split into 4 model groups; IDC and PCam are split in
#           half on the 8-GPU plan. Every queue entry is a run_pipeline.py call,
#           so everything is resumable: re-running this script skips finished
#           folds/models.
#  Phase 3: merge outputs/ALL_RESULTS.csv + significance analysis for every
#           dataset/task.
#
#  Runs detached (survives SSH logout). Progress: bash status_multi_gpu.sh
# ══════════════════════════════════════════════════════════════════════
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
mkdir -p logs

# ── model groups (keys from config.yaml) ──
# Ensemble-distillation MUST stay in the same group as its teachers
# (swin_small, hybrid_vit, efficientnet): their fold checkpoints are only kept
# by a process that also runs the student.
BH_A="triple_branch_fusion triple_branch_fusion_cnn_featuremap_quantum triple_branch_fusion_cnn_featuremap_mlp triple_branch_fusion_cnn_featuremap_lowdim triple_branch_fusion_cnn_featuremap_quantum_q4"
BH_B="triple_branch_fusion_quantum triple_branch_fusion_bottleneck triple_branch_fusion_vit_featuremap_quantum triple_branch_fusion_quantum_stem triple_branch_fusion_quantum_complete"
BH_C="triple_branch_fusion_cnn_featuremap_quantum_q12 triple_branch_fusion_cnn_featuremap_quantum_l1 triple_branch_fusion_cnn_featuremap_quantum_l3 cb_qccf cb_qccf_convnet_efficient cb_qccf_swin_convnet multi_scale_quantum_fusion"
BH_D="efficientnet efficientnet_b5 hybrid_vit vit_tiny swin_tiny swin_small swin_v2_small convnext_tiny convnext_small deit_tiny deit_small deit_base dual_branch_fusion qenn_ry qenn_ry_rz qenn_u3 qenn_rx_ry_rz quantum_enhanced_fusion ensemble_distillation"
CORE1="triple_branch_fusion triple_branch_fusion_cnn_featuremap_quantum triple_branch_fusion_cnn_featuremap_mlp triple_branch_fusion_cnn_featuremap_lowdim efficientnet efficientnet_b5 swin_small convnext_small"
CORE2="deit_small hybrid_vit qenn_u3 dual_branch_fusion quantum_enhanced_fusion triple_branch_fusion_quantum triple_branch_fusion_bottleneck triple_branch_fusion_quantum_stem triple_branch_fusion_quantum_complete"
CORE="$CORE1 $CORE2"

# ── per-GPU queues: entries "dataset:task:GROUPVAR", separated by ';' ──
plan_8() {
  QUEUE[0]="breakhis:binary:BH_A;busbra:binary:CORE;busi:binary:CORE;busi:multi:CORE"
  QUEUE[1]="breakhis:binary:BH_B;cbis_ddsm:binary:CORE"
  QUEUE[2]="breakhis:binary:BH_C;pcam:binary:CORE2"
  QUEUE[3]="breakhis:binary:BH_D;bach:binary:CORE;bach:multi:CORE"
  QUEUE[4]="breakhis:multi:CORE"
  QUEUE[5]="idc:binary:CORE1"
  QUEUE[6]="pcam:binary:CORE1"
  QUEUE[7]="idc:binary:CORE2"
}
plan_6() {
  QUEUE[0]="breakhis:binary:BH_A;breakhis:binary:BH_B;busbra:binary:CORE"
  QUEUE[1]="breakhis:binary:BH_C;breakhis:binary:BH_D"
  QUEUE[2]="breakhis:multi:CORE"
  QUEUE[3]="idc:binary:CORE"
  QUEUE[4]="pcam:binary:CORE"
  QUEUE[5]="cbis_ddsm:binary:CORE;busi:binary:CORE;busi:multi:CORE;bach:binary:CORE;bach:multi:CORE"
}

# ══════════════════════════════════════════════════════════════════════
if [[ "${1:-}" != "--inner" ]]; then
  # ── outer: W&B key, then relaunch detached ──
  if [ ! -s .wandb_key ] && [ -z "${WANDB_API_KEY:-}" ] && [ -f .wandb_key.enc ]; then
    for i in 1 2 3; do
      read -rsp "W&B passphrase (Enter = offline logging): " PASS; echo
      [ -z "$PASS" ] && break
      if printf '%s' "$PASS" | openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -a \
            -in .wandb_key.enc -out .wandb_key.tmp -pass stdin 2>/dev/null \
            && [ "$(wc -c < .wandb_key.tmp)" -ge 30 ]; then
        mv .wandb_key.tmp .wandb_key; chmod 600 .wandb_key; echo "✓ W&B key decrypted"; break
      fi
      rm -f .wandb_key.tmp; echo "❌ Wrong passphrase ($i/3)."
    done
  fi
  N="${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
  if (( N < 6 )); then
    echo "Found $N GPU(s). This launcher needs >= 6; use 'bash start.sh' (1 GPU) instead."; exit 1
  fi
  TS="$(date '+%Y%m%d_%H%M%S')"
  NUM_GPUS="$N" setsid nohup bash "$0" --inner > "logs/multi_gpu_${TS}.out" 2>&1 < /dev/null &
  echo "$!" > logs/.multi_gpu.pid
  echo "✅ Started on $N GPUs (pid $!). Log: tail -f logs/multi_gpu_${TS}.out | progress: bash status_multi_gpu.sh"
  echo "   Phase 1 (setup, downloads, genomics) takes ~2–3 h before the GPUs start training."
  exit 0
fi

# ── inner (detached) ──
log() { printf '\n[%s] ==== %s\n' "$(date '+%F %T')" "$*"; }
N="${NUM_GPUS}"
declare -a QUEUE
if (( N >= 8 )); then plan_8; NQ=8; else plan_6; NQ=6; fi
log "Multi-GPU run on $N GPUs, using the ${NQ}-GPU plan"

log "Phase 1: environment, W&B, weights, genomics"
RUN_IMAGES=0 RUN_GENOMICS="${RUN_GENOMICS:-1}" bash run_server_auto_pipeline.sh || log "WARNING: setup stage reported an error"
# shellcheck source=/dev/null
source .venv/bin/activate || { log "FATAL: .venv missing — setup failed"; exit 1; }
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
log "Phase 1: downloading + indexing image datasets"
python scripts/prepare_datasets.py || log "WARNING: some datasets failed (see data/dataset_status.json)"

run_queue() {
  local gpu="$1" queue="$2" entry ds task grp models
  IFS=';' read -ra entries <<< "$queue"
  for entry in "${entries[@]}"; do
    IFS=':' read -r ds task grp <<< "$entry"
    models="${!grp}"
    if [[ "$ds" != "breakhis" ]] && ! python -c "import json,sys; s=json.load(open('data/dataset_status.json')); sys.exit(0 if s.get('$ds',{}).get('ok') else 1)" 2>/dev/null; then
      echo "[$(date '+%F %T')] GPU$gpu: $ds not prepared — skipped"; continue
    fi
    echo "[$(date '+%F %T')] GPU$gpu: START $ds/$task ($grp)"
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="$gpu" python -u run_pipeline.py --dataset "$ds" --task "$task" --models $models \
      >> "logs/gpu${gpu}_${ds}_${task}_${grp}.log" 2>&1
    echo "[$(date '+%F %T')] GPU$gpu: END $ds/$task ($grp) exit=$?"
  done
}

log "Phase 2: training on $NQ GPUs in parallel"
pids=()
for ((g = 0; g < NQ; g++)); do
  run_queue "$g" "${QUEUE[$g]}" > "logs/gpu${g}_queue.log" 2>&1 &
  pids+=("$!")
  sleep 20   # stagger start-up (dataset indexing / weight loading)
done
for p in "${pids[@]}"; do wait "$p"; done

log "Phase 3: merging results + significance analysis"
python - <<'EOF'
import os, sys
sys.path.insert(0, '.')
from run_all_experiments import collect_results
print('merged:', collect_results('outputs'))
EOF
python scripts/statistical_analysis.py --all outputs
grep -h "ERROR running" logs/gpu*_*_*_*.log 2>/dev/null | sort -u || true
log "ALL DONE — outputs/ALL_RESULTS.csv, outputs/<dataset>_<task>/stats/STATS_SUMMARY.md, outputs_genomics/"
