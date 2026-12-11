#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════
# ONE unattended entry point for the GPU server. Start it with:
#
#   mkdir -p logs && nohup bash run_server_auto_pipeline.sh > logs/nohup.out 2>&1 &
#
# Then you can log out. Follow progress with:  tail -f logs/nohup.out
#
# What it does (each step is idempotent; re-running resumes where it stopped):
#   1. creates .venv, installs PyTorch for THIS server's CUDA driver + requirements
#   2. configures Weights & Biases (online if a key is available, else offline)
#   3. pre-downloads all ImageNet-pretrained backbones
#   4. downloads + indexes all 7 image datasets (failures are skipped, not fatal)
#   5. downloads GEO TNBC cohorts, builds the genomics tables, runs genomics models
#   6. runs every image experiment in experiments.yaml (one after another)
#   7. merges everything into outputs/ALL_RESULTS.csv
#
# Optional environment overrides:
#   WANDB_API_KEY=...        W&B key (or put it in a file named .wandb_key here)
#   WANDB_ENTITY=...         W&B team/user (default from wandb_config.yaml)
#   RUN_PROFILE=full         full model zoo on every dataset (default: core)
#   ONLY_DATASETS="breakhis busbra"   restrict image experiments
#   RUN_GENOMICS=0 / RUN_IMAGES=0     skip a whole stage
#   SMOKE_TEST=1             1-epoch/2-fold/64-image pass over everything first
#   TORCH_CUDA=cu124         force a specific PyTorch CUDA wheel
#   PYTHON_BIN=python3.11    interpreter used to create .venv
#   CUDA_VISIBLE_DEVICES=0   which GPU to use
# ══════════════════════════════════════════════════════════════════════
set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs
RUN_ID="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="logs/pipeline_${RUN_ID}.log"
exec > >(tee -a "$MASTER_LOG") 2>&1

RUN_GENOMICS="${RUN_GENOMICS:-1}"
RUN_IMAGES="${RUN_IMAGES:-1}"
RUN_PROFILE="${RUN_PROFILE:-core}"
ONLY_DATASETS="${ONLY_DATASETS:-}"
SMOKE_TEST="${SMOKE_TEST:-0}"
GENOMICS_CONFIG="${GENOMICS_CONFIG:-config_genomics_a100.yaml}"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1

log()  { printf '\n[%s] ==== %s\n' "$(date '+%F %T')" "$*"; }
warn() { printf '\n[%s] WARNING: %s\n' "$(date '+%F %T')" "$*"; }
die()  { printf '\n[%s] FATAL: %s\n(master log: %s)\n' "$(date '+%F %T')" "$*" "$MASTER_LOG"; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# ── 1. Python environment ────────────────────────────────────────────
pick_python() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then return; fi
  for p in python3.11 python3.12 python3.10 python3; do
    if have "$p"; then PYTHON_BIN="$p"; return; fi
  done
  die "No python3 found on PATH"
}

pick_torch_wheel() {
  if [[ -n "${TORCH_CUDA:-}" ]]; then echo "$TORCH_CUDA"; return; fi
  local v=""
  if have nvidia-smi; then
    v="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -1)"
  fi
  if [[ -z "$v" ]]; then echo "cu121"; return; fi
  local major="${v%%.*}" minor="${v#*.}"
  local n=$((major * 10 + minor))
  if   (( n >= 128 )); then echo "cu128"
  elif (( n >= 126 )); then echo "cu126"
  elif (( n >= 124 )); then echo "cu124"
  elif (( n >= 121 )); then echo "cu121"
  else echo "cu118"; fi
}

setup_env() {
  log "Setting up Python environment"
  pick_python
  "$PYTHON_BIN" --version || die "python not runnable"
  if [[ ! -x .venv/bin/python ]]; then
    "$PYTHON_BIN" -m venv .venv || die "could not create .venv (install python3-venv)"
  fi
  # shellcheck source=/dev/null
  source .venv/bin/activate
  python -m pip install --upgrade pip setuptools wheel -q

  local wheel; wheel="$(pick_torch_wheel)"
  if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    log "PyTorch with CUDA already installed: $(python -c 'import torch; print(torch.__version__)')"
  else
    # Try the wheel matching the driver first, then older CUDA builds
    # (newer PyTorch releases stop publishing very old CUDA wheels).
    local all=(cu128 cu126 cu124 cu121 cu118) started=0 ok=0 w
    for w in "${all[@]}"; do
      [[ "$w" == "$wheel" ]] && started=1
      (( started )) || continue
      log "Installing PyTorch (${w}) — driver reports $(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p' | head -1)"
      if python -m pip install --upgrade torch torchvision --index-url "https://download.pytorch.org/whl/${w}" \
         && python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
        ok=1; break
      fi
      warn "PyTorch ${w} did not give a working CUDA build; trying an older one"
    done
    (( ok )) || die "Could not install a CUDA-enabled PyTorch (set TORCH_CUDA=cuXXX manually)"
  fi
  log "Installing requirements"
  python -m pip install -r requirements.txt || die "pip install -r requirements.txt failed"

  python - <<'PY' || die "CUDA is not available to PyTorch on this machine"
import torch, sys
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
ok = torch.cuda.is_available()
print("CUDA available:", ok)
if ok:
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}  {p.total_memory / 1e9:.1f} GB")
sys.exit(0 if ok else 1)
PY
  df -h "$PROJECT_ROOT" | tail -1 | awk '{print "Free disk here: "$4}'
}

# ── 2. Weights & Biases ──────────────────────────────────────────────
setup_wandb() {
  log "Configuring Weights & Biases"
  if [[ -z "${WANDB_API_KEY:-}" && -s .wandb_key ]]; then
    WANDB_API_KEY="$(tr -d '[:space:]' < .wandb_key)"
  fi
  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    export WANDB_API_KEY
    export WANDB_MODE=online
    if python -c "import os, sys, wandb; sys.exit(0 if wandb.login(key=os.environ['WANDB_API_KEY'], relogin=True, verify=True) else 1)" >/dev/null 2>&1; then
      log "W&B login OK — runs stream live to wandb.ai"
    else
      warn "W&B key rejected or wandb.ai unreachable — logging OFFLINE to wandb_logs/ (upload later: wandb sync wandb_logs/wandb/offline-run-*)"
      export WANDB_MODE=offline
    fi
  else
    warn "No W&B key (set WANDB_API_KEY or create .wandb_key) — logging OFFLINE to wandb_logs/"
    export WANDB_MODE=offline
  fi
  export WANDB_SILENT=true
  export WANDB__SERVICE_WAIT=300
}

# ── 3-4. Weights + datasets ──────────────────────────────────────────
prefetch() {
  log "Pre-downloading pretrained backbones"
  python scripts/prefetch_weights.py || warn "some pretrained weights could not be downloaded (affected models will fail and be reported)"
}

prepare_datasets() {
  log "Downloading and indexing image datasets"
  # shellcheck disable=SC2086
  python scripts/prepare_datasets.py ${ONLY_DATASETS:+--datasets $ONLY_DATASETS} \
    || warn "dataset preparation reported errors (see data/dataset_status.json)"
  [[ -f data/dataset_status.json ]] && cat data/dataset_status.json
}

# ── 5. Genomics ──────────────────────────────────────────────────────
run_genomics() {
  [[ "$RUN_GENOMICS" == "1" ]] || { log "Skipping genomics (RUN_GENOMICS=0)"; return; }
  log "Genomics: building GEO TNBC pCR/RD tables"
  if ! python scripts/genomics/prepare_geo_tnbc.py --root data/geo_tnbc; then
    warn "GEO TNBC preparation failed — genomics skipped"; return
  fi
  log "Genomics: training models (${GENOMICS_CONFIG})"
  python run_genomic.py --config "$GENOMICS_CONFIG" --models g_baseline_mlp g_baseline_trees 2>&1 \
    | tee "logs/genomics_${RUN_ID}.log" || warn "genomics run reported an error"
}

# ── 6. Image experiments ─────────────────────────────────────────────
run_images() {
  [[ "$RUN_IMAGES" == "1" ]] || { log "Skipping image experiments (RUN_IMAGES=0)"; return; }
  if [[ "$SMOKE_TEST" == "1" ]]; then
    log "Smoke test: every experiment with 1 epoch / 2 folds / 64 images"
    # shellcheck disable=SC2086
    python run_all_experiments.py --profile "$RUN_PROFILE" --smoke ${ONLY_DATASETS:+--only $ONLY_DATASETS} \
      || warn "smoke test reported errors"
  fi
  log "Image experiments (profile=${RUN_PROFILE})"
  # shellcheck disable=SC2086
  python run_all_experiments.py --profile "$RUN_PROFILE" ${ONLY_DATASETS:+--only $ONLY_DATASETS}
}

main() {
  log "Run ${RUN_ID} started in ${PROJECT_ROOT} (host $(hostname))"
  setup_env
  setup_wandb
  prefetch
  [[ "$RUN_IMAGES" == "1" ]] && prepare_datasets
  run_genomics
  run_images
  log "ALL DONE"
  echo "Results : outputs/ALL_RESULTS.csv  (per dataset: outputs/<dataset>_<task>/comparison.csv)"
  echo "Genomics: outputs_genomics/comparison_geo_tnbc.csv"
  echo "Logs    : ${MASTER_LOG}, logs/<dataset>_<task>.log"
}

main "$@"
