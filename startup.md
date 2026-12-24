# Startup Guide — one command, fully unattended

## 0. Before the first run (once)

```bash
git clone https://github.com/Aspect022/Breast_Cancer_Research.git
cd Breast_Cancer_Research
echo "YOUR_WANDB_API_KEY" > .wandb_key        # gitignored; or: export WANDB_API_KEY=...
# optional, only if Kaggle downloads are refused anonymously:
#   mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
```

## 1. The command

```bash
git clone https://github.com/Aspect022/Breast_Cancer_Research.git && cd Breast_Cancer_Research && bash start.sh
```

It asks for the W&B passphrase once (decrypts `.wandb_key.enc`), then runs everything
detached. Afterwards: `bash status.sh` to check progress, `bash start.sh` again to resume.
Modes: `bash start.sh smoke` (1-epoch check first), `bash start.sh full` (full zoo everywhere).

Equivalent manual form:

```bash
mkdir -p logs && nohup bash run_server_auto_pipeline.sh > logs/nohup.out 2>&1 &
```

Log out whenever you like. Watch it with `tail -f logs/nohup.out`.
Re-running the same command **resumes** (finished folds/models are skipped).

Useful variants:

```bash
SMOKE_TEST=1 nohup bash run_server_auto_pipeline.sh > logs/nohup.out 2>&1 &   # quick 1-epoch pass first, then the real run
RUN_PROFILE=full nohup bash run_server_auto_pipeline.sh > logs/nohup.out 2>&1 &  # full zoo on EVERY dataset (weeks)
ONLY_DATASETS="breakhis busbra" RUN_GENOMICS=0 nohup bash run_server_auto_pipeline.sh > logs/nohup.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup bash run_server_auto_pipeline.sh > logs/nohup.out 2>&1 &
```

## 2. What the script does

1. Creates `.venv`, installs the PyTorch CUDA wheel matching the server's driver
   (auto-detected from `nvidia-smi`, falls back to older CUDA builds), then `requirements.txt`.
2. W&B: online if `.wandb_key`/`WANDB_API_KEY` works, otherwise offline into `wandb_logs/`
   (upload later with `wandb sync wandb_logs/wandb/offline-run-*`). Logging problems never stop training.
3. Pre-downloads all ImageNet backbones (timm + torchvision).
4. Downloads + indexes the image datasets (`scripts/prepare_datasets.py`). A dataset that fails
   to download is skipped and reported in `data/dataset_status.json`; the rest still run.
5. Genomics: downloads 4 GEO cohorts, builds TNBC pCR/RD tables
   (`scripts/genomics/prepare_geo_tnbc.py`), trains the genomics baselines.
6. Runs every entry of `experiments.yaml`, one dataset/task after another
   (each in its own process — a crash in one cannot stop the others).
7. Merges all tables into `outputs/ALL_RESULTS.csv`.

## 3. Datasets (all downloaded automatically)

| key | modality | source | images / patients | tasks |
|---|---|---|---|---|
| `breakhis` | histopathology | Kaggle `ambarish/breakhis` | 7,909 / 82 | binary, multi (8 subtypes) |
| `busbra` | ultrasound | Zenodo 7730709 | 1,875 / 1,064 | binary |
| `busi` | ultrasound | Kaggle `aryashah2k/breast-ultrasound-images-dataset` | 780 / – | binary, multi (normal/benign/malignant) |
| `cbis_ddsm` | mammography ROI crops | Kaggle `awsaf49/cbis-ddsm-breast-cancer-image-dataset` | ~3,560 / ~1,500 | binary |
| `bach` | histology microscopy | Zenodo 3632035 (ICIAR 2018) | 400 / – | binary, multi (4 classes) |
| `idc` | histopathology patches | Kaggle `paultimothymooney/breast-histopathology-images` | 10,000 of 277k / 279 | binary |
| `pcam` | lymph-node patches | Zenodo 2546921 (valid+test) | 10,000 / Camelyon16 slides | binary |
| `geo_tnbc` | gene expression | NCBI GEO GSE25066, GSE20271, GSE20194, GSE32646 | 270 TNBC patients | pCR vs RD |

All image datasets use the **same models unchanged**: every image is converted to RGB
(grayscale ultrasound/mammograms are replicated to 3 channels) and resized to 224×224 with
ImageNet normalisation. Splits are always **patient-grouped** (fixed 15% test hold-out +
StratifiedGroupKFold on the rest); datasets without patient IDs (BUSI, BACH) group per image.

## 4. Models

Full zoo (BreakHis binary): EfficientNet-B3/B5, CNN+ViT-Hybrid, ViT-Tiny, Swin-T/S/V2-S,
ConvNeXt-T/S, DeiT-T/S/B, DualBranch-Fusion, QENN (RY, RY+RZ, U3, RX+RY+RZ),
Quantum-Enhanced-Fusion, CB-QCCF (+ConvEff, +SwinConv), MSQ-Fusion, Ensemble-Distillation,
TripleBranch-Fusion, TBCA-Quantum-Fusion, TBCA-Quantum-Bottleneck, TBCA-CNN-FeatureMap-Quantum,
TBCA-ViT-FeatureMap-Quantum, **TBCA-Quantum-Stem**, **TBCA-Quantum-Complete**, the 2 classical controls and 4 circuit-size ablations (37 models).

Core set (all other datasets): EfficientNet-B3/B5, Swin-S, ConvNeXt-S, DeiT-S, CNN+ViT-Hybrid,
QENN-U3, DualBranch-Fusion, Quantum-Enhanced-Fusion, TripleBranch-Fusion, TBCA-Quantum-Fusion,
TBCA-Quantum-Bottleneck, TBCA-Quantum-Stem, TBCA-Quantum-Complete, TBCA-CNN-FeatureMap-Quantum
+ its MLP / LowDimProj controls (17 models).

**Reviewer controls (CVIP-2026):** `TBCA-CNN-FeatureMap-MLP` (8-qubit circuit replaced by a
parameter-matched MLP, 42 vs 48 params, same bounded output) and `TBCA-CNN-FeatureMap-LowDimProj`
(no core — plain 8-d residual projection). Everything else is identical to the proposed
`TBCA-CNN-FeatureMap-Quantum`. These three + classical `TripleBranch-Fusion` run **first** on every dataset.
Circuit-size ablation (BreakHis binary only): `TBCA-CNN-FM-Quantum-4q2L / 12q2L / 8q1L / 8q3L`.

**New: TBCA-Quantum-Stem** — a quanvolution-style quantum layer runs on the image *before* it is
split into the Swin / ConvNeXt / EfficientNet branches: 16×16 patches → 8-qubit angle encoding →
2-layer RY+RZ circuit with CNOT ring → ⟨Z⟩ maps → zero-initialised 1×1 conv → residual add.
**TBCA-Quantum-Complete** = quantum stem + quantum bottleneck on all three branches + quantum fusion.

## 5. Expected run time (single A100, from previous BreakHis runtimes)

| stage | approx. |
|---|---|
| setup + downloads | 1–2 h |
| genomics | < 1 h |
| BreakHis binary, full zoo (37 models × 5 folds) | ~4.5 days (reviewer comparison set lands in the first ~12 h) |
| 9 further dataset/task runs, core set (17 models) | ~10–13 days |

Early stopping usually shortens this. Order of `experiments.yaml` puts the most important results first.

## 6. Results

```
outputs/ALL_RESULTS.csv                         every dataset/task/model, mean ± std over folds
outputs/<dataset>_<task>/stats/STATS_SUMMARY.md 95% CIs, paired t / Wilcoxon (folds), McNemar + patient
                                                bootstrap (held-out test images), efficiency + magnification tables
outputs/<dataset>_<task>/<Model>/*_gradcam.png  Grad-CAM per backbone branch + saliency (fold 1, same images for all models)
outputs/<dataset>_<task>/<Model>/*_reliability.png   calibration curve per fold (ECE/Brier in the CSVs)
outputs/<dataset>_<task>/<Model>/*_core_features.png 8-d quantum/MLP core outputs (PCA + per-class means)
outputs/<dataset>_<task>/<Model>/test_predictions_fold*.csv  per-image probabilities (used by the stats)
outputs/<dataset>_<task>/comparison.csv         per dataset/task
outputs/<dataset>_<task>/<Model>/               per-fold CSV/JSON, ROC, confusion matrix, curves
outputs_genomics/comparison_geo_tnbc.csv        genomics
data/geo_tnbc/processed/prep_report.json        cohort counts, removed duplicate patients
logs/pipeline_<time>.log, logs/<dataset>_<task>.log
```

W&B: project `Breast-Cancer-Research-New` (images + genomics), one run per dataset/task/model, grouped by
`<dataset>-<task>`; curves vs `global_epoch`, per-fold test metrics, plots, and a `fold_results` table.

Extra columns in `comparison.csv`: `GFLOPs`, `Mean_Sec_Per_Epoch`, `Mean_ECE`, `Mean_Brier`,
`Mean_Acc_40X … 400X` (BreakHis), `Mean_PatientAcc` / `Mean_PatientRecRate` (datasets with several
images per patient), `Mean_Acc_BlockOff` (feature-map block switched off at test time),
`Mean_Acc_QNoise{0.05,0.1,0.3}` (noise in radians on every circuit angle), `Mean_BranchW_*` (TBCA branch weights).
Re-run the statistics any time: `python scripts/statistical_analysis.py --all outputs`.

## 7. Disk

~40 GB for datasets (BACH archive is 10 GB, deleted after extraction) plus outputs.
Fold checkpoints are deleted after each model finishes, except distillation teachers
(set `output.keep_checkpoints: true` in `config.yaml` to keep everything).
