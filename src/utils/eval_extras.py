"""
Extra evaluation outputs requested by the CVIP-2026 reviewers.

- calibration: expected calibration error (top-label, equal-width bins), Brier
  score, reliability diagram;
- per-magnification metrics for BreakHis (40x / 100x / 200x / 400x);
- patient-level accuracy (mean probability per patient) when a dataset has
  several images per patient;
- per-image test predictions (CSV), which the significance script
  (scripts/statistical_analysis.py) uses for McNemar and paired bootstrap tests;
- FLOPs via torch.utils.flop_counter (no extra dependency).
"""

from __future__ import annotations

import os
import re
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


# ─────────────────────────────────────────────
# Calibration
# ─────────────────────────────────────────────

def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Top-label ECE (Guo et al., 2017) with equal-width confidence bins."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def brier_score(labels: np.ndarray, probs: np.ndarray) -> float:
    """Multi-class Brier score (mean over samples of the squared error vector sum)."""
    onehot = np.eye(probs.shape[1])[labels]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def plot_reliability(labels: np.ndarray, probs: np.ndarray, output_dir: str, tag: str,
                     n_bins: int = 15) -> str:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    centres, accs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            centres.append(conf[m].mean())
            accs.append(correct[m].mean())
            counts.append(m.sum())
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5, 6), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    a1.plot([0, 1], [0, 1], '--', color='grey', label='perfect calibration')
    a1.plot(centres, accs, 'o-', label='model')
    a1.set_ylabel('accuracy')
    a1.set_title(f'{tag}\nECE={expected_calibration_error(labels, probs, n_bins):.4f}  '
                 f'Brier={brier_score(labels, probs):.4f}', fontsize=9)
    a1.legend(fontsize=8)
    a1.grid(alpha=0.3)
    a2.bar(centres, counts, width=1.0 / n_bins * 0.9)
    a2.set_xlabel('confidence (max probability)')
    a2.set_ylabel('count')
    plt.tight_layout()
    path = os.path.join(output_dir, f'{tag}_reliability.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


# ─────────────────────────────────────────────
# Sub-group metrics
# ─────────────────────────────────────────────

_MAG_DIR = re.compile(r'[\\/](40|100|200|400)X[\\/]', re.IGNORECASE)
_MAG_FILE = re.compile(r'-(40|100|200|400)-\d+\.png$', re.IGNORECASE)


def breakhis_magnification(path: str) -> Optional[str]:
    """'40X' / '100X' / '200X' / '400X' from a BreakHis path, else None."""
    m = _MAG_DIR.search(path) or _MAG_FILE.search(path)
    return f"{m.group(1)}X" if m else None


def _subset_metrics(labels: np.ndarray, probs: np.ndarray, num_classes: int) -> Dict[str, float]:
    preds = probs.argmax(1)
    out = {
        'Acc': float((preds == labels).mean()),
        'BalAcc': float(balanced_accuracy_score(labels, preds)) if len(np.unique(labels)) > 1 else float('nan'),
        'F1': float(f1_score(labels, preds, average='macro', zero_division=0)),
        'N': int(len(labels)),
    }
    try:
        if len(np.unique(labels)) < 2:
            out['AUC'] = float('nan')
        elif num_classes == 2:
            out['AUC'] = float(roc_auc_score(labels, probs[:, 1]))
        else:
            out['AUC'] = float(roc_auc_score(labels, probs, multi_class='ovr', average='macro',
                                             labels=list(range(num_classes))))
    except ValueError:
        out['AUC'] = float('nan')
    if num_classes == 2:
        pos, neg = labels == 1, labels == 0
        out['Sensitivity'] = float((preds[pos] == 1).mean()) if pos.any() else float('nan')
        out['Specificity'] = float((preds[neg] == 0).mean()) if neg.any() else float('nan')
    return out


def magnification_metrics(paths: Sequence[str], labels: np.ndarray, probs: np.ndarray,
                          num_classes: int) -> Dict[str, float]:
    """Flat dict like {'Test_Acc_40X': ..., 'Test_AUC_100X': ...}; empty if not BreakHis-like."""
    mags = np.array([breakhis_magnification(str(p)) for p in paths], dtype=object)
    out: Dict[str, float] = {}
    for mag in ('40X', '100X', '200X', '400X'):
        m = mags == mag
        if m.sum() == 0:
            continue
        for k, v in _subset_metrics(labels[m], probs[m], num_classes).items():
            if k != 'N':
                out[f'Test_{k}_{mag}'] = round(v, 4) if v == v else v
    return out


def patient_level_metrics(patient_ids: Optional[Sequence], labels: np.ndarray, probs: np.ndarray,
                          num_classes: int) -> Dict[str, float]:
    """Patient-level metrics (mean image probability per patient).

    Also reports the BreakHis "patient recognition rate" (Spanhol et al. 2016):
    the mean over patients of the per-patient image accuracy.
    Returns {} when there is (almost) one image per patient.
    """
    if patient_ids is None:
        return {}
    pid = np.asarray(patient_ids).astype(str)
    if len(np.unique(pid)) >= 0.9 * len(pid):
        return {}
    df = pd.DataFrame(probs, columns=[f'p{i}' for i in range(num_classes)])
    df['pid'], df['label'] = pid, labels
    df['correct'] = (probs.argmax(1) == labels).astype(float)
    g = df.groupby('pid')
    p_probs = g[[f'p{i}' for i in range(num_classes)]].mean().values
    p_labels = g['label'].agg(lambda s: s.value_counts().idxmax()).values.astype(int)
    m = _subset_metrics(p_labels, p_probs, num_classes)
    return {
        'Test_PatientAcc': round(m['Acc'], 4),
        'Test_PatientBalAcc': round(m['BalAcc'], 4) if m['BalAcc'] == m['BalAcc'] else m['BalAcc'],
        'Test_PatientRecRate': round(float(g['correct'].mean().mean()), 4),
        'Test_NPatients': int(len(p_labels)),
    }


def save_predictions(paths: Sequence[str], patient_ids: Optional[Sequence], labels: np.ndarray,
                     probs: np.ndarray, output_dir: str, fold_idx: int) -> str:
    df = pd.DataFrame({'path': list(paths), 'label': labels, 'pred': probs.argmax(1)})
    if patient_ids is not None:
        df['patient_id'] = list(patient_ids)
    for c in range(probs.shape[1]):
        df[f'prob_{c}'] = np.round(probs[:, c], 6)
    path = os.path.join(output_dir, f'test_predictions_fold{fold_idx + 1}.csv')
    df.to_csv(path, index=False)
    return path


# ─────────────────────────────────────────────
# Compute cost
# ─────────────────────────────────────────────

def count_gflops(model: torch.nn.Module, input_size=(1, 3, 224, 224)) -> float:
    """Forward GFLOPs for one image (multiply-add = 2 FLOPs), on CPU in fp32.

    Quantum circuits are counted as the matrix ops of their state-vector
    simulation; NaN if the counter is unavailable.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return float('nan')
    was_training = model.training
    model.eval()
    try:
        x = torch.randn(*input_size, device=next(model.parameters()).device)
        counter = FlopCounterMode(display=False)
        with counter, torch.no_grad():
            model(x)
        return round(counter.get_total_flops() / 1e9, 3)
    except Exception as exc:
        print(f"    ⚠ FLOP count failed: {exc}")
        return float('nan')
    finally:
        model.train(was_training)
