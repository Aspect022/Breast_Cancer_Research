"""
Weights & Biases integration for the breast-cancer experiments.

API key resolution (first match wins) — the key is NEVER read from git:
    1. WANDB_API_KEY environment variable
    2. <project root>/.wandb_key  (one line, gitignored)
    3. ~/.netrc entry created by `wandb login`

If no key is found, or the W&B servers cannot be reached, the run falls back to
offline mode (sync later with `wandb sync wandb_logs/wandb/offline-run-*`) and
training is NEVER interrupted by logging problems.

One W&B run = one (dataset, task, model). All folds go into the same run:
    - per-epoch curves are logged against `global_epoch` (monotonic across folds)
      with keys `train/*`, `val/*` plus `fold`, and per-fold keys `fold{k}/*`
    - per-fold test metrics go to `test_fold/*` and a `fold_results` table
    - mean/std over folds go to the run summary (`summary/*`)
    - plots (ROC, confusion matrix, curves) are uploaded as images
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import torch.nn as nn
import yaml

try:
    import wandb
    WANDB_AVAILABLE = True
except Exception:  # pragma: no cover - wandb missing
    wandb = None
    WANDB_AVAILABLE = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def resolve_wandb_api_key() -> Optional[str]:
    """Find a W&B API key without ever reading it from a tracked file."""
    key = os.environ.get('WANDB_API_KEY', '').strip()
    if key:
        return key
    key_file = os.path.join(PROJECT_ROOT, '.wandb_key')
    if os.path.exists(key_file):
        with open(key_file, 'r', encoding='utf-8') as fh:
            key = fh.read().strip()
        if key:
            os.environ['WANDB_API_KEY'] = key
            return key
    return None


def load_wandb_settings(path: str = 'wandb_config.yaml') -> Dict[str, Any]:
    if not os.path.isabs(path):
        path = os.path.join(PROJECT_ROOT, path)
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as fh:
        cfg = yaml.safe_load(fh) or {}
    cfg = cfg.get('wandb', cfg) if isinstance(cfg.get('wandb', None), dict) else cfg
    cfg.pop('api_key', None)  # keys in tracked files are ignored on purpose
    return cfg


class WandBLogger:
    """Fault-tolerant W&B logger (one run per dataset/task/model)."""

    def __init__(
        self,
        project: str = "breast-cancer-final",
        config: Optional[Dict] = None,
        wandb_config_path: str = "wandb_config.yaml",
        run_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        group: Optional[str] = None,
        job_type: str = "train",
        log_dir: str = "wandb_logs",
    ):
        self.project = project
        self.config = config or {}
        self.wandb_cfg = load_wandb_settings(wandb_config_path)
        self.run_name = run_name or f"breast_cancer_{datetime.now():%Y%m%d_%H%M%S}"
        self.tags = list(tags or []) + list(self.wandb_cfg.get('tags', []) or [])
        self.group = group
        self.job_type = job_type
        self.log_dir = os.path.join(PROJECT_ROOT, log_dir) if not os.path.isabs(log_dir) else log_dir
        self.initialized = False
        self.current_run = None
        self.mode = 'disabled'
        os.makedirs(self.log_dir, exist_ok=True)

    # ── lifecycle ────────────────────────────────────────────────
    def init(self, model: Optional[nn.Module] = None, model_name: str = "model") -> None:
        if self.initialized or not WANDB_AVAILABLE:
            if not WANDB_AVAILABLE:
                print("⚠ wandb is not installed; W&B logging disabled")
            return

        if wandb.run is not None:  # never let a previous run swallow this one
            wandb.finish()

        has_key = resolve_wandb_api_key() is not None
        requested_mode = os.environ.get('WANDB_MODE', 'online' if has_key else 'offline')
        if requested_mode == 'online' and not has_key:
            print("⚠ No W&B API key (WANDB_API_KEY or .wandb_key); logging offline")
            requested_mode = 'offline'

        base = dict(
            project=self.project,
            name=self.run_name,
            group=self.group,
            job_type=self.job_type,
            tags=sorted(set(t for t in self.tags if t)),
            config=self.config,
            dir=self.log_dir,
            save_code=False,
        )
        entity = os.environ.get('WANDB_ENTITY') or self.wandb_cfg.get('entity')
        attempts = []
        if requested_mode == 'online':
            if entity:
                attempts.append(dict(base, entity=entity, mode='online'))
            attempts.append(dict(base, mode='online'))  # default entity of the API key
        attempts.append(dict(base, mode='offline'))

        for kwargs in attempts:
            try:
                self.current_run = wandb.init(**kwargs)
                self.mode = kwargs['mode']
                self.initialized = True
                break
            except Exception as exc:
                print(f"⚠ wandb.init failed (mode={kwargs['mode']}, entity={kwargs.get('entity')}): {exc}")
                try:
                    wandb.finish()
                except Exception:
                    pass

        if not self.initialized:
            print("⚠ W&B disabled for this run")
            return

        try:
            wandb.define_metric('global_epoch')
            for prefix in ('train/*', 'val/*', 'optimizer/*', 'fold*'):
                wandb.define_metric(prefix, step_metric='global_epoch')
        except Exception:
            pass

        url = getattr(self.current_run, 'url', None)
        print(f"✓ W&B run '{self.run_name}' ({self.mode})" + (f": {url}" if url else ''))
        if model is not None:
            self.log_metrics({'model/total_params': sum(p.numel() for p in model.parameters())})

    def finish(self) -> None:
        if self.initialized:
            try:
                wandb.finish()
            except Exception as exc:
                print(f"⚠ wandb.finish failed: {exc}")
            self.initialized = False
            print("✓ W&B run finished")

    # ── logging helpers (all exception-safe) ─────────────────────
    def _safe_log(self, payload: Dict[str, Any]) -> None:
        if not self.initialized:
            return
        try:
            wandb.log(payload)
        except Exception as exc:
            print(f"⚠ wandb.log failed: {exc}")

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None, commit: bool = True) -> None:
        # `step` is intentionally ignored: explicit W&B steps must be monotonic and
        # mixing them across folds silently drops data. Curves use global_epoch.
        self._safe_log(dict(metrics))

    def log_epoch_metrics(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        val_auc: float,
        lr: float,
        additional_metrics: Optional[Dict] = None,
        fold: Optional[int] = None,
        global_epoch: Optional[int] = None,
    ) -> None:
        metrics = {
            'global_epoch': global_epoch if global_epoch is not None else epoch,
            'epoch': epoch,
            'train/loss': train_loss,
            'train/accuracy': train_acc,
            'val/loss': val_loss,
            'val/accuracy': val_acc,
            'val/auc': val_auc,
            'optimizer/lr': lr,
        }
        if fold is not None:
            metrics['fold'] = fold
            metrics[f'fold{fold}/train_loss'] = train_loss
            metrics[f'fold{fold}/val_loss'] = val_loss
            metrics[f'fold{fold}/val_accuracy'] = val_acc
            metrics[f'fold{fold}/val_auc'] = val_auc
        if additional_metrics:
            metrics.update({k: v for k, v in additional_metrics.items() if isinstance(v, (int, float, np.floating, np.integer))})
        self._safe_log(metrics)

    def log_fold_result(self, fold: int, row: Dict[str, Any], plot_paths: Optional[List[str]] = None) -> None:
        payload = {f'test_fold/{k}': v for k, v in row.items() if isinstance(v, (int, float, np.floating, np.integer))}
        payload['fold'] = fold
        if self.wandb_cfg.get('log_images', True) and plot_paths:
            for p in plot_paths:
                if p and os.path.exists(p):
                    try:
                        payload[f'plots/fold{fold}/{os.path.splitext(os.path.basename(p))[0]}'] = wandb.Image(p)
                    except Exception:
                        pass
        self._safe_log(payload)

    def log_summary(self, summary: Dict[str, Any], fold_rows: Optional[List[Dict]] = None) -> None:
        if not self.initialized:
            return
        try:
            for k, v in summary.items():
                if isinstance(v, (int, float, str, np.floating, np.integer)):
                    self.current_run.summary[f'summary/{k}'] = v
            if fold_rows:
                cols = sorted({k for r in fold_rows for k in r.keys()})
                table = wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in fold_rows])
                wandb.log({'fold_results': table})
        except Exception as exc:
            print(f"⚠ W&B summary logging failed: {exc}")

    def log_files(self, paths: List[str], base_path: Optional[str] = None) -> None:
        if not self.initialized:
            return
        for p in paths:
            if p and os.path.exists(p):
                try:
                    wandb.save(p, base_path=base_path or os.path.dirname(p), policy='now')
                except Exception as exc:
                    print(f"⚠ wandb.save failed for {p}: {exc}")

    def log_weights_and_biases(self, model: nn.Module, epoch: int, log_interval: int = 5,
                               global_epoch: Optional[int] = None) -> None:
        """Histogram of parameters (and gradients) every `log_interval` epochs."""
        if not self.initialized or epoch % log_interval != 0:
            return
        payload: Dict[str, Any] = {'global_epoch': global_epoch if global_epoch is not None else epoch}
        try:
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                values = param.detach().float().cpu().numpy()
                if not np.isfinite(values).all():
                    continue
                kind = 'weights' if param.dim() > 1 else 'biases'
                payload[f'{kind}/{name}'] = wandb.Histogram(values)
                if param.grad is not None and self.wandb_cfg.get('log_gradients', False):
                    g = param.grad.detach().float().cpu().numpy()
                    if np.isfinite(g).all():
                        payload[f'gradients/{name}'] = wandb.Histogram(g)
        except Exception as exc:
            print(f"⚠ weight histogram logging failed: {exc}")
            return
        self._safe_log(payload)

    # Backwards-compatible no-ops / thin wrappers used by legacy scripts
    def log_model_architecture(self, model: nn.Module, model_name: str = "model") -> None:
        self.log_metrics({f"{model_name}/total_params": sum(p.numel() for p in model.parameters())})

    def log_model_checkpoint(self, model, optimizer, epoch, metrics, save_dir="checkpoints") -> None:
        pass  # checkpoints stay on disk; uploading 25+ x 5 multi-GB files would exhaust W&B storage


def get_wandb_logger(config: Dict, model_name: str = "model", run_name: Optional[str] = None) -> WandBLogger:
    return WandBLogger(config=config, run_name=run_name)
