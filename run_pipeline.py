"""
Unified Pipeline — runs every model with patient-grouped K-fold cross-validation
on any registered image dataset.

Reads configuration from config.yaml and trains each enabled model across K
folds. Produces per-fold results, aggregated mean±std, a comparison table per
(dataset, task), W&B runs, and supports resuming an interrupted run.

Usage:
    python run_pipeline.py                                  # config.yaml defaults
    python run_pipeline.py --dataset busbra --task binary
    python run_pipeline.py --models efficientnet triple_branch_fusion_quantum_stem
    python run_pipeline.py --smoke                          # 2 folds, 1 epoch, 64 images

Outputs:
    outputs/<dataset>_<task>/<Model>/...           per-fold CSV, plots, checkpoints
    outputs/<dataset>_<task>/comparison.csv        one row per model (mean ± std)
"""

import gc
import os
import sys
import json
import time
import argparse
import traceback
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import GradScaler, autocast
from typing import Any, Dict, List, Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.dataset import (
    set_seed, get_multidataset_kfold_splits, compute_class_weights, make_loader,
)
from src.data.registry import get_class_names, default_data_dir, SUPPORTED_DATASETS
from src.models.efficientnet import get_efficientnet_b3, get_efficientnet_b5
from src.models.transformer import (
    get_hybrid_vit, get_vit_tiny,
    get_swin_tiny, get_swin_small, get_swin_v2_small,
    get_convnext_tiny, get_convnext_small,
    get_deit_tiny, get_deit_small, get_deit_base,
)
from src.models.quantum import get_quantum_hybrid, get_qenn
from src.models.fusion import (
    get_dual_branch_fusion,
    get_quantum_enhanced_fusion,
    get_triple_branch_fusion,
    get_cb_qccf,
    get_cb_qccf_convnet_efficient,
    get_cb_qccf_swin_convnet,
    get_multi_scale_quantum_fusion,
    get_ensemble_distillation,
    ClassBalancedLoss,
    EnsembleDistillationLoss,
)
from src.utils.metrics import (
    compute_metrics, print_medical_metrics, get_convergence_epoch,
    plot_training_curves, plot_confusion_matrix, plot_roc_curve, plot_per_class_metrics,
    count_parameters, measure_inference_time, get_gpu_memory_peak,
    count_attention_params, count_quantum_params, save_epoch_log,
)
from src.utils.wandb_logger import WandBLogger
from src.utils.eval_extras import (
    expected_calibration_error, brier_score, plot_reliability, magnification_metrics,
    patient_level_metrics, save_predictions, count_gflops,
)
from src.utils import explain


# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────

def load_config(config_path="config.yaml"):
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    # A model key with an empty body (e.g. "efficientnet:" followed by nothing)
    # loads as None; treat it as an empty dict instead of crashing.
    cfg['models'] = {k: (v or {}) for k, v in (cfg.get('models') or {}).items()}
    return cfg


# Canonical run order. Teachers of ensemble_distillation must run before it.
MODEL_ORDER = [
    # Reviewer-critical comparison first (results land within the first day):
    # classical TBCA, the proposed quantum model and its two classical controls.
    'triple_branch_fusion',
    'triple_branch_fusion_cnn_featuremap_quantum',
    'triple_branch_fusion_cnn_featuremap_mlp',       # control: parameter-matched MLP core
    'triple_branch_fusion_cnn_featuremap_lowdim',    # control: plain 8-d residual projection
    # Baseline CNNs
    'efficientnet', 'efficientnet_b5',
    # Transformers
    'hybrid_vit', 'vit_tiny',
    'swin_tiny', 'swin_small', 'swin_v2_small',
    'convnext_tiny', 'convnext_small',
    'deit_tiny', 'deit_small', 'deit_base',
    # Fusion
    'dual_branch_fusion',
    # Quantum
    'qenn_ry', 'qenn_ry_rz', 'qenn_u3', 'qenn_rx_ry_rz',
    'quantum_enhanced_fusion',
    # Advanced fusion
    'cb_qccf', 'cb_qccf_convnet_efficient', 'cb_qccf_swin_convnet',
    'multi_scale_quantum_fusion',
    'ensemble_distillation',
    # TBCA family
    'triple_branch_fusion_quantum',
    'triple_branch_fusion_bottleneck',
    'triple_branch_fusion_vit_featuremap_quantum',
    'triple_branch_fusion_quantum_stem',        # quantum before the triple split
    'triple_branch_fusion_quantum_complete',    # stem + bottleneck + fusion quantum
    # Circuit-size ablation of the proposed model (qubits x layers)
    'triple_branch_fusion_cnn_featuremap_quantum_q4',
    'triple_branch_fusion_cnn_featuremap_quantum_q12',
    'triple_branch_fusion_cnn_featuremap_quantum_l1',
    'triple_branch_fusion_cnn_featuremap_quantum_l3',
    # Legacy
    'quantum', 'spiking',
]

MODEL_DISPLAY = {
    'efficientnet': 'EfficientNet-B3', 'efficientnet_b5': 'EfficientNet-B5',
    'hybrid_vit': 'CNN+ViT-Hybrid', 'vit_tiny': 'ViT-Tiny',
    'swin_tiny': 'Swin-Tiny', 'swin_small': 'Swin-Small', 'swin_v2_small': 'Swin-V2-Small',
    'convnext_tiny': 'ConvNeXt-Tiny', 'convnext_small': 'ConvNeXt-Small',
    'deit_tiny': 'DeiT-Tiny', 'deit_small': 'DeiT-Small', 'deit_base': 'DeiT-Base',
    'dual_branch_fusion': 'DualBranch-Fusion',
    'qenn_ry': 'QENN-RY_ONLY', 'qenn_ry_rz': 'QENN-RY_RZ', 'qenn_u3': 'QENN-U3',
    'qenn_rx_ry_rz': 'QENN-RX_RY_RZ',
    'quantum_enhanced_fusion': 'Quantum-Enhanced-Fusion',
    'cb_qccf': 'CB-QCCF', 'cb_qccf_convnet_efficient': 'CB-QCCF-ConvEff',
    'cb_qccf_swin_convnet': 'CB-QCCF-SwinConv',
    'multi_scale_quantum_fusion': 'MSQ-Fusion',
    'ensemble_distillation': 'Ensemble-Distillation',
    'triple_branch_fusion': 'TripleBranch-Fusion',
    'triple_branch_fusion_quantum': 'TBCA-Quantum-Fusion',
    'triple_branch_fusion_bottleneck': 'TBCA-Quantum-Bottleneck',
    'triple_branch_fusion_cnn_featuremap_quantum': 'TBCA-CNN-FeatureMap-Quantum',
    'triple_branch_fusion_cnn_featuremap_mlp': 'TBCA-CNN-FeatureMap-MLP',
    'triple_branch_fusion_cnn_featuremap_lowdim': 'TBCA-CNN-FeatureMap-LowDimProj',
    'triple_branch_fusion_cnn_featuremap_quantum_q4': 'TBCA-CNN-FM-Quantum-4q2L',
    'triple_branch_fusion_cnn_featuremap_quantum_q12': 'TBCA-CNN-FM-Quantum-12q2L',
    'triple_branch_fusion_cnn_featuremap_quantum_l1': 'TBCA-CNN-FM-Quantum-8q1L',
    'triple_branch_fusion_cnn_featuremap_quantum_l3': 'TBCA-CNN-FM-Quantum-8q3L',
    'triple_branch_fusion_vit_featuremap_quantum': 'TBCA-ViT-FeatureMap-Quantum',
    'triple_branch_fusion_quantum_stem': 'TBCA-Quantum-Stem',
    'triple_branch_fusion_quantum_complete': 'TBCA-Quantum-Complete',
    'quantum': 'CNN+PQC', 'spiking': 'SpikingCNN-LIF',
}

# Teacher names used inside EnsembleDistillation -> run_pipeline model keys
TEACHER_TO_MODEL_KEY = {
    'swin_small': 'swin_small', 'swin_tiny': 'swin_tiny',
    'hybrid_vit': 'hybrid_vit', 'cnn_vit_hybrid': 'hybrid_vit',
    'efficientnet': 'efficientnet', 'efficientnet_b3': 'efficientnet',
    'dual_branch_fusion': 'dual_branch_fusion',
}


def build_wandb_run_config(cfg, model_name, display_name, paradigm_type, model_cfg) -> Dict[str, Any]:
    """A small, readable W&B config instead of the full YAML."""
    clean_cfg = {
        'dataset': cfg['data']['dataset'],
        'task': cfg['data']['task'],
        'n_folds': cfg['cv']['n_folds'],
        'epochs': cfg['training']['epochs'],
        'patience': cfg['training']['patience'],
        'grad_clip': cfg['training'].get('grad_clip', 1.0),
        'model_key': model_name,
        'model_name': display_name,
        'paradigm': paradigm_type,
    }
    skip = {'enabled', 'model_key', 'dataset_name'}
    for key, value in model_cfg.items():
        if key not in skip and isinstance(value, (int, float, str, bool, list)):
            clean_cfg[key] = value
    return clean_cfg


# ─────────────────────────────────────────────
# Model Builders
# ─────────────────────────────────────────────

def _tbca_kwargs(model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Shared TBCA-Fusion hyper-parameters."""
    return dict(
        swin_variant=model_cfg.get('swin_variant', 'small'),
        convnext_variant=model_cfg.get('convnext_variant', 'small'),
        efficientnet_variant=model_cfg.get('efficientnet_variant', 'b5'),
        dropout=model_cfg.get('dropout', 0.3),
        fusion_dim=model_cfg.get('fusion_dim', 768),
        num_heads=model_cfg.get('num_heads', 8),
        entropy_weight=model_cfg.get('entropy_weight', 0.01),
        freeze_backbones=model_cfg.get('freeze_backbones', False),
        quantum_n_qubits=model_cfg.get('quantum_n_qubits', 8),
        quantum_n_layers=model_cfg.get('quantum_n_layers', 2),
        quantum_rotation_config=model_cfg.get('quantum_rotation_config', 'ry_only'),
        quantum_entanglement=model_cfg.get('quantum_entanglement', 'cyclic'),
    )


# CNN-feature-map TBCA family: key -> (core, default qubits, default layers).
# All share the proposed architecture; only the 8-d core / circuit size differs.
CNN_FM_VARIANTS = {
    'triple_branch_fusion_cnn_featuremap_quantum': ('quantum', 8, 2),
    'triple_branch_fusion_cnn_featuremap_mlp': ('mlp', 8, 2),
    'triple_branch_fusion_cnn_featuremap_lowdim': ('identity', 8, 2),
    'triple_branch_fusion_cnn_featuremap_quantum_q4': ('quantum', 4, 2),
    'triple_branch_fusion_cnn_featuremap_quantum_q12': ('quantum', 12, 2),
    'triple_branch_fusion_cnn_featuremap_quantum_l1': ('quantum', 8, 1),
    'triple_branch_fusion_cnn_featuremap_quantum_l3': ('quantum', 8, 3),
}


def build_model(model_name, num_classes, model_cfg):
    """Build model. Returns (model, display_name, paradigm_type)."""
    display = MODEL_DISPLAY.get(model_name, model_name)

    # ── Baseline CNN ─────────────────────────────────────────
    if model_name == 'efficientnet':
        return get_efficientnet_b3(num_classes), display, 'cnn'
    if model_name == 'efficientnet_b5':
        return get_efficientnet_b5(num_classes), display, 'cnn'

    # ── Spiking Neural Network (legacy, disabled) ────────────
    if model_name == 'spiking':
        from src.models.spiking.lif_snn import get_spiking_cnn  # lazy: optional deps
        model = get_spiking_cnn(
            num_classes=num_classes,
            num_steps=model_cfg.get('num_steps', 10),
            beta=model_cfg.get('beta', 0.9),
            threshold=model_cfg.get('threshold', 1.0),
            dropout=model_cfg.get('dropout', 0.5),
        )
        return model, display, 'snn'

    # ── Transformer Models ───────────────────────────────────
    if model_name == 'hybrid_vit':
        model = get_hybrid_vit(
            num_classes=num_classes,
            d_model=model_cfg.get('d_model', 256),
            num_heads=model_cfg.get('num_heads', 4),
            num_layers=model_cfg.get('num_layers', 2),
            dropout=model_cfg.get('dropout', 0.1),
            freeze_backbone=model_cfg.get('freeze_backbone', False),
        )
        return model, display, 'transformer'

    if model_name == 'vit_tiny':
        return get_vit_tiny(num_classes=num_classes, dropout=model_cfg.get('dropout', 0.1)), display, 'transformer'

    swin = {'swin_tiny': (get_swin_tiny, 224), 'swin_small': (get_swin_small, 224),
            'swin_v2_small': (get_swin_v2_small, 256)}
    if model_name in swin:
        factory, default_size = swin[model_name]
        model = factory(
            num_classes=num_classes,
            img_size=model_cfg.get('img_size', default_size),
            pretrained=model_cfg.get('pretrained', True),
            dropout=model_cfg.get('dropout', 0.3),
            freeze_backbone=model_cfg.get('freeze_backbone', False),
        )
        return model, display, 'transformer'

    convnext = {'convnext_tiny': get_convnext_tiny, 'convnext_small': get_convnext_small}
    if model_name in convnext:
        model = convnext[model_name](
            num_classes=num_classes,
            pretrained=model_cfg.get('pretrained', True),
            dropout=model_cfg.get('dropout', 0.3),
            drop_path_rate=model_cfg.get('drop_path_rate', 0.1),
            freeze_backbone=model_cfg.get('freeze_backbone', False),
        )
        return model, display, 'transformer'

    deit = {'deit_tiny': get_deit_tiny, 'deit_small': get_deit_small, 'deit_base': get_deit_base}
    if model_name in deit:
        model = deit[model_name](
            num_classes=num_classes,
            pretrained=model_cfg.get('pretrained', True),
            dropout=model_cfg.get('dropout', 0.1),
            use_distillation=model_cfg.get('use_distillation', True),
            freeze_backbone=model_cfg.get('freeze_backbone', False),
        )
        return model, display, 'transformer'

    # ── Quantum Models ───────────────────────────────────────
    if model_name == 'quantum':
        model = get_quantum_hybrid(
            num_classes=num_classes,
            n_qubits=model_cfg.get('n_qubits', 8),
            n_layers=model_cfg.get('n_layers', 2),
            use_pennylane=model_cfg.get('use_pennylane', True),
            freeze_backbone=model_cfg.get('freeze_backbone', False),
            dropout=model_cfg.get('dropout', 0.3),
        )
        return model, display, 'quantum'

    if model_name.startswith('qenn_'):
        rotation_map = {'ry': 'ry_only', 'ry_rz': 'ry_rz', 'u3': 'u3', 'rx_ry_rz': 'rx_ry_rz'}
        default_rotation = rotation_map.get(model_name.replace('qenn_', ''), 'ry_only')
        rotation_config = model_cfg.get('rotation_config', default_rotation)
        model = get_qenn(
            num_classes=num_classes,
            n_qubits=model_cfg.get('n_qubits', 8),
            n_layers=model_cfg.get('n_layers', 2),
            rotation_config=rotation_config,
            entanglement=model_cfg.get('entanglement', 'cyclic'),
            dropout=model_cfg.get('dropout', 0.3),
            freeze_backbone=model_cfg.get('freeze_backbone', False),
        )
        return model, f'QENN-{rotation_config.upper()}', 'quantum'

    # ── Fusion Models ────────────────────────────────────────
    if model_name == 'dual_branch_fusion':
        model = get_dual_branch_fusion(
            num_classes=num_classes,
            swin_variant=model_cfg.get('swin_variant', 'tiny'),
            convnext_variant=model_cfg.get('convnext_variant', 'tiny'),
            dropout=model_cfg.get('dropout', 0.3),
            entropy_weight=model_cfg.get('entropy_weight', 0.01),
            freeze_backbones=model_cfg.get('freeze_backbones', False),
        )
        return model, display, 'fusion'

    if model_name == 'quantum_enhanced_fusion':
        model = get_quantum_enhanced_fusion(
            num_classes=num_classes,
            swin_variant=model_cfg.get('swin_variant', 'tiny'),
            convnext_variant=model_cfg.get('convnext_variant', 'tiny'),
            n_qubits=model_cfg.get('n_qubits', 8),
            n_layers=model_cfg.get('n_layers', 2),
            rotation_config=model_cfg.get('rotation_config', 'ry_only'),
            entanglement=model_cfg.get('entanglement', 'cyclic'),
            dropout=model_cfg.get('dropout', 0.3),
            entropy_weight=model_cfg.get('entropy_weight', 0.01),
            freeze_backbones=model_cfg.get('freeze_backbones', False),
        )
        return model, display, 'fusion_quantum'

    # ── TBCA-Fusion family ───────────────────────────────────
    if model_name == 'triple_branch_fusion':
        return get_triple_branch_fusion(num_classes=num_classes, **_tbca_kwargs(model_cfg)), display, 'fusion'

    if model_name == 'triple_branch_fusion_quantum':  # Placement 3
        model = get_triple_branch_fusion(num_classes=num_classes, use_quantum_fusion=True, **_tbca_kwargs(model_cfg))
        return model, display, 'fusion_quantum'

    if model_name == 'triple_branch_fusion_bottleneck':  # Placement 2
        model = get_triple_branch_fusion(num_classes=num_classes, use_quantum_bottleneck=True, **_tbca_kwargs(model_cfg))
        return model, display, 'fusion_quantum'

    if model_name in CNN_FM_VARIANTS:
        core, n_q, n_l = CNN_FM_VARIANTS[model_name]
        kw = _tbca_kwargs(model_cfg)
        kw['quantum_rotation_config'] = model_cfg.get('quantum_rotation_config', 'u3')
        kw['quantum_n_qubits'] = model_cfg.get('quantum_n_qubits', n_q)
        kw['quantum_n_layers'] = model_cfg.get('quantum_n_layers', n_l)
        model = get_triple_branch_fusion(num_classes=num_classes, quantum_feature_map_mode='cnn',
                                         feature_map_core=core, **kw)
        return model, display, ('fusion_quantum' if core == 'quantum' else 'fusion')

    if model_name == 'triple_branch_fusion_vit_featuremap_quantum':
        kw = _tbca_kwargs(model_cfg)
        kw['quantum_rotation_config'] = model_cfg.get('quantum_rotation_config', 'u3')
        model = get_triple_branch_fusion(
            num_classes=num_classes,
            quantum_feature_map_mode='vit',
            vit_d_model=model_cfg.get('vit_d_model', 256),
            vit_num_heads=model_cfg.get('vit_num_heads', 4),
            vit_num_layers=model_cfg.get('vit_num_layers', 2),
            **kw,
        )
        return model, display, 'fusion_quantum'

    if model_name in ('triple_branch_fusion_quantum_stem', 'triple_branch_fusion_quantum_complete'):
        # Placement 1: quantum stem BEFORE the image is split into the three
        # branches. The "complete" variant additionally keeps quantum layers at
        # Placement 2 (per-branch bottleneck on all 3 branches) and Placement 3
        # (post-fusion), i.e. quantum processing at every stage of TBCA.
        complete = model_name.endswith('complete')
        model = get_triple_branch_fusion(
            num_classes=num_classes,
            use_quantum_stem=True,
            quantum_stem_n_qubits=model_cfg.get('quantum_stem_n_qubits', 8),
            quantum_stem_n_layers=model_cfg.get('quantum_stem_n_layers', 2),
            quantum_stem_rotation_config=model_cfg.get('quantum_stem_rotation_config', 'ry_rz'),
            quantum_stem_entanglement=model_cfg.get('quantum_stem_entanglement', 'cyclic'),
            quantum_stem_patch_size=model_cfg.get('quantum_stem_patch_size', 16),
            use_quantum_bottleneck=complete,
            use_quantum_fusion=complete,
            quantum_bottleneck_branches=['swin', 'convnext', 'efficientnet'] if complete else None,
            **_tbca_kwargs(model_cfg),
        )
        return model, display, 'fusion_quantum'

    # ── Other quantum fusion models ──────────────────────────
    if model_name == 'cb_qccf':
        model = get_cb_qccf(
            num_classes=num_classes,
            n_qubits=model_cfg.get('n_qubits', 8),
            n_layers=model_cfg.get('n_layers', 2),
            backbone=model_cfg.get('backbone', 'swin_small'),
            quantum_backbone=model_cfg.get('quantum_backbone', 'resnet18'),
            rotation_config=model_cfg.get('rotation_config', 'ry_only'),
            entanglement=model_cfg.get('entanglement', 'cyclic'),
            dropout=model_cfg.get('dropout', 0.3),
            specificity_weight=model_cfg.get('specificity_weight', 2.0),
            freeze_backbones=model_cfg.get('freeze_backbones', False),
        )
        return model, display, 'fusion_quantum'

    cbv = {'cb_qccf_convnet_efficient': get_cb_qccf_convnet_efficient,
           'cb_qccf_swin_convnet': get_cb_qccf_swin_convnet}
    if model_name in cbv:
        model = cbv[model_name](
            num_classes=num_classes,
            n_qubits=model_cfg.get('n_qubits', 8),
            n_layers=model_cfg.get('n_layers', 2),
            rotation_config=model_cfg.get('rotation_config', 'ry_only'),
            entanglement=model_cfg.get('entanglement', 'cyclic'),
            dropout=model_cfg.get('dropout', 0.3),
            specificity_weight=model_cfg.get('specificity_weight', 2.0),
            freeze_backbones=model_cfg.get('freeze_backbones', False),
        )
        return model, display, 'fusion_quantum'

    if model_name == 'multi_scale_quantum_fusion':
        model = get_multi_scale_quantum_fusion(
            num_classes=num_classes,
            backbone=model_cfg.get('backbone', 'resnet34'),
            n_qubits=model_cfg.get('n_qubits', 8),
            n_layers=model_cfg.get('n_layers', 2),
            scale_configs=model_cfg.get('scale_configs', None),
            dropout=model_cfg.get('dropout', 0.3),
            freeze_backbone=model_cfg.get('freeze_backbone', False),
        )
        return model, display, 'fusion_quantum'

    if model_name == 'ensemble_distillation':
        model = get_ensemble_distillation(
            num_classes=num_classes,
            student_model=model_cfg.get('student_model', 'triple_branch_fusion'),
            teacher_models=model_cfg.get('teacher_models', None),
            teacher_weights=model_cfg.get('teacher_weights', None),
            temperature=model_cfg.get('temperature', 4.0),
            distillation_alpha=model_cfg.get('distillation_alpha', 0.7),
            freeze_teachers=model_cfg.get('freeze_teachers', True),
            student_kwargs={'num_classes': num_classes, 'dropout': model_cfg.get('dropout', 0.3)},
        )
        return model, display, 'distillation'

    raise ValueError(f"Unknown model: {model_name}")


def build_criterion(model_name: str, model_cfg: Dict[str, Any],
                    class_weights: Optional[torch.Tensor] = None) -> nn.Module:
    """Objective for the selected model (class weights only for multiclass)."""
    if model_name in {'cb_qccf', 'cb_qccf_convnet_efficient', 'cb_qccf_swin_convnet'}:
        return ClassBalancedLoss(specificity_weight=model_cfg.get('specificity_weight', 2.0))
    if model_name == 'ensemble_distillation':
        return EnsembleDistillationLoss(
            temperature=model_cfg.get('temperature', 4.0),
            alpha=model_cfg.get('distillation_alpha', 0.7),
        )
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=model_cfg.get('label_smoothing', 0.1))


def compute_loss_and_logits(model, images, labels, criterion, model_name):
    """Handle models with custom forward signatures and losses."""
    if model_name in {'cb_qccf', 'cb_qccf_convnet_efficient', 'cb_qccf_swin_convnet'}:
        final_pred, sens_pred, spec_pred = model(images, return_all=True)
        return final_pred, criterion(final_pred, sens_pred, spec_pred, labels)

    if model_name == 'ensemble_distillation':
        student_logits, ensemble_logits = model(images, return_ensemble=True)
        loss, _ = criterion(student_logits, ensemble_logits, labels)
        return student_logits, loss

    logits = model(images)
    return logits, criterion(logits, labels)


def logits_fn(model, model_name):
    """Plain image -> logits callable (deployment path; distillation = student only)."""
    if model_name == 'ensemble_distillation':
        return lambda x: model(x, return_ensemble=False)[0]
    return model


class LogitsOnly(nn.Module):
    """Wrap a model so forward() returns only the deployment logits (timing / FLOPs)."""

    def __init__(self, model, model_name):
        super().__init__()
        self.model = model
        self._fn = logits_fn(model, model_name)

    def forward(self, x):
        return self._fn(x)


def load_distillation_teachers(model, num_classes, fold_idx, results_root):
    """Load the fold-matched, already fine-tuned teachers into the ensemble.

    BUGFIX: teachers used to be ImageNet backbones with RANDOM classification
    heads (frozen), so the student was distilled towards noise. Each teacher is
    now the checkpoint of the same fold from its own earlier run in this
    pipeline (same train split -> no leakage into the student's val/test).
    """
    for i, tname in enumerate(model.teacher_names):
        key = TEACHER_TO_MODEL_KEY.get(tname, tname)
        ckpt = os.path.join(results_root, MODEL_DISPLAY[key], f'best_model_fold{fold_idx + 1}.pth')
        if not os.path.exists(ckpt):
            raise FileNotFoundError(
                f"Teacher checkpoint missing: {ckpt}. Run model '{key}' on this dataset/task first "
                f"(it must come before ensemble_distillation in the model list)."
            )
        state = torch.load(ckpt, map_location='cpu', weights_only=True)
        model.teachers[i].load_state_dict(state)
        print(f"    ✓ teacher {tname} <- {ckpt}")


# ─────────────────────────────────────────────
# Training & Evaluation
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device,
                    use_amp=True, scaler=None, grad_clip=1.0, model_name=''):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp and scaler is not None:
            with autocast('cuda'):
                outputs, loss = compute_loss_and_logits(model, images, labels, criterion, model_name)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs, loss = compute_loss_and_logits(model, images, labels, criterion, model_name)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp=True, model_name=''):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_labels, all_probs = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, dtype=torch.long, non_blocking=True)

        with autocast('cuda', enabled=use_amp and device.type == 'cuda'):
            outputs, loss = compute_loss_and_logits(model, images, labels, criterion, model_name)

        running_loss += loss.item() * images.size(0)
        correct += outputs.argmax(1).eq(labels).sum().item()
        total += labels.size(0)
        all_labels.append(labels.cpu().numpy())
        all_probs.append(torch.softmax(outputs.float(), dim=1).cpu().numpy())

    return (running_loss / max(total, 1), correct / max(total, 1),
            np.concatenate(all_labels), np.concatenate(all_probs))


# ─────────────────────────────────────────────
# Single-Fold Training
# ─────────────────────────────────────────────

def train_fold(model, model_cfg, train_cfg, train_loader, val_loader, device, output_dir,
               fold_idx, display_name, num_classes, wandb_logger: Optional[WandBLogger] = None,
               class_weights: Optional[torch.Tensor] = None):
    lr = float(model_cfg.get('lr', 1e-4))
    wd = float(model_cfg.get('weight_decay', 1e-4))
    epochs = int(train_cfg.get('epochs', 30))
    patience = int(train_cfg.get('patience', 7))
    grad_clip = float(train_cfg.get('grad_clip', 1.0))
    use_amp = bool(model_cfg.get('use_amp', True)) and device.type == 'cuda'
    warmup_epochs = int(model_cfg.get('warmup_epochs', 0))

    model_name = model_cfg.get('model_key', display_name)
    weights_on_device = class_weights.to(device) if class_weights is not None else None
    criterion = build_criterion(model_name, model_cfg, class_weights=weights_on_device)
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
    scaler = GradScaler('cuda') if use_amp else None

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': [], 'val_auc': [], 'lr': []}
    best_val_primary, best_val_acc, best_epoch, patience_counter = -1.0, 0.0, 0, 0
    best_path = os.path.join(output_dir, f'best_model_fold{fold_idx + 1}.pth')
    log_weights = wandb_logger is not None and wandb_logger.wandb_cfg.get('log_weights', False)
    fold_start = time.time()

    for epoch in range(1, epochs + 1):
        if warmup_epochs > 0 and epoch <= warmup_epochs:
            for pg in optimizer.param_groups:
                pg['lr'] = lr * (epoch / warmup_epochs)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            use_amp=use_amp, scaler=scaler, grad_clip=grad_clip, model_name=model_name,
        )
        val_loss, val_acc, val_labels, val_probs = evaluate(
            model, val_loader, criterion, device, use_amp=use_amp, model_name=model_name,
        )
        val_metrics = compute_metrics(val_labels, val_probs, num_classes)
        val_auc = float(val_metrics['auc'])
        # Missing classes in a val fold can make AUC undefined -> fall back to accuracy.
        val_primary = val_auc if val_auc > 0.0 else val_acc

        current_lr = optimizer.param_groups[0]['lr']
        if epoch > warmup_epochs:
            scheduler.step()

        for k, v in [('train_loss', train_loss), ('val_loss', val_loss), ('train_acc', train_acc),
                     ('val_acc', val_acc), ('val_auc', val_auc), ('lr', current_lr)]:
            history[k].append(v)

        print(f"    Ep {epoch:02d}/{epochs} | T-Loss: {train_loss:.4f} T-Acc: {train_acc:.4f} | "
              f"V-Acc: {val_acc:.4f} AUC: {val_auc:.4f} | LR: {current_lr:.2e}"
              + (" [acc-mode]" if val_auc == 0.0 else ""), flush=True)

        if wandb_logger is not None:
            global_epoch = fold_idx * epochs + epoch
            wandb_logger.log_epoch_metrics(
                epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                val_loss=val_loss, val_acc=val_acc, val_auc=val_auc, lr=current_lr,
                fold=fold_idx + 1, global_epoch=global_epoch,
                additional_metrics={
                    'val/f1': val_metrics['f1'], 'val/mcc': val_metrics['mcc'],
                    'val/sensitivity': val_metrics['sensitivity'],
                    'val/specificity': val_metrics['specificity'],
                    'val/fnr': val_metrics['fnr'], 'val/ppv': val_metrics['ppv'],
                    'val/npv': val_metrics['npv'],
                    'val/balanced_accuracy': val_metrics['balanced_accuracy'],
                },
            )
            if log_weights and fold_idx == 0:
                wandb_logger.log_weights_and_biases(model, epoch, log_interval=5, global_epoch=global_epoch)

        best_val_acc = max(best_val_acc, val_acc)
        if val_primary > best_val_primary:
            best_val_primary, best_epoch, patience_counter = val_primary, epoch, 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"    Early stop at epoch {epoch}")
                break

    if not os.path.exists(best_path):
        torch.save(model.state_dict(), best_path)

    fold_name = f"{display_name}_fold{fold_idx + 1}"
    save_epoch_log(history, output_dir, fold_name)
    curves = plot_training_curves(history, output_dir, fold_name)

    return {
        'best_val_auc': best_val_primary,
        'best_val_acc': best_val_acc,
        'best_epoch': best_epoch,
        'fold_time_s': time.time() - fold_start,
        'best_path': best_path,
        'epochs_run': len(history['train_loss']),
        'convergence_epoch': get_convergence_epoch(history),
        'curves_path': curves,
    }


def evaluate_on_test(model, model_name, model_cfg, best_path, test_loader, device, num_classes,
                     class_names, display_name, output_dir, fold_idx, use_amp):
    model.load_state_dict(torch.load(best_path, weights_only=True, map_location=device))
    criterion = build_criterion(model_name, model_cfg)
    _, _, test_labels, test_probs = evaluate(
        model, test_loader, criterion, device, use_amp=use_amp, model_name=model_name
    )
    test_metrics = compute_metrics(test_labels, test_probs, num_classes, class_names)

    fold_name = f"{display_name}_fold{fold_idx + 1}"
    plots = [
        plot_confusion_matrix(test_metrics['confusion_matrix'], class_names, output_dir, fold_name),
        plot_roc_curve(test_labels, test_probs, num_classes, class_names, output_dir, fold_name),
        plot_reliability(test_labels, test_probs, output_dir, fold_name),
    ]
    if num_classes > 2:
        plots.append(plot_per_class_metrics(test_metrics, class_names, output_dir, fold_name))
    print_medical_metrics(test_metrics, class_names, num_classes)
    return test_metrics, plots, test_labels, test_probs


def _short_metrics(labels, probs, num_classes):
    m = compute_metrics(labels, probs, num_classes)
    return float(m['accuracy']), float(m['auc'])


def run_test_analyses(model, model_name, model_cfg, cfg, test_loader, device, num_classes, class_names,
                      display_name, output_dir, fold_idx, use_amp, test_labels, test_probs):
    """Reviewer-requested analyses on the trained fold model. Never raises.

    Returns (extra fold columns, extra plot paths).
    """
    a_cfg = cfg.get('analysis', {}) or {}
    extras: Dict[str, Any] = {}
    plots: List[str] = []
    ds = test_loader.dataset
    paths = list(ds.paths)
    pids = list(ds.patient_ids) if getattr(ds, 'patient_ids', None) is not None else None
    fold_name = f"{display_name}_fold{fold_idx + 1}"

    def guarded(label, fn):
        try:
            fn()
        except Exception as exc:
            print(f"    ⚠ {label} failed: {exc}", flush=True)
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    # 1) calibration, per-magnification, patient level, per-image predictions
    def _basic():
        extras['Test_ECE'] = round(expected_calibration_error(test_labels, test_probs), 4)
        extras['Test_Brier'] = round(brier_score(test_labels, test_probs), 4)
        extras.update(magnification_metrics(paths, test_labels, test_probs, num_classes))
        extras.update(patient_level_metrics(pids, test_labels, test_probs, num_classes))
        save_predictions(paths, pids, test_labels, test_probs, output_dir, fold_idx)
    guarded('calibration/sub-group metrics', _basic)

    # 2) quantum / feature-map block probes
    if a_cfg.get('quantum_probes', True):
        criterion = build_criterion(model_name, model_cfg)

        def _eval():
            _, _, y, p = evaluate(model, test_loader, criterion, device, use_amp=use_amp, model_name=model_name)
            return _short_metrics(y, p, num_classes)

        def _probes():
            block = explain.feature_map_block(model)
            if block is not None:
                extras['Diag_Core_Params'] = sum(p.numel() for p in block.quantum.parameters())
                with explain.zero_feature_map_block(model):
                    acc, auc = _eval()
                extras['Test_Acc_BlockOff'] = round(acc, 4)
                extras['Test_AUC_BlockOff'] = round(auc, 4)
            if explain.quantum_circuits(model):
                for sigma in a_cfg.get('quantum_noise_sigmas', [0.05, 0.1, 0.3]):
                    with explain.perturb_quantum_angles(model, float(sigma), seed=fold_idx):
                        acc, auc = _eval()
                    extras[f'Test_Acc_QNoise{sigma}'] = round(acc, 4)
                    extras[f'Test_AUC_QNoise{sigma}'] = round(auc, 4)
            if block is not None and a_cfg.get('save_core_features', True) and fold_idx == 0:
                data = explain.collect_core_features(model, test_loader, device)
                if data is not None:
                    np.savez_compressed(os.path.join(output_dir, f'{fold_name}_core_features.npz'), **data)
                    pth = explain.plot_core_features(data, class_names, output_dir, fold_name, block.core_type)
                    if pth:
                        plots.append(pth)
        guarded('quantum probes', _probes)

    # 3) TBCA branch weights (learned contribution of Swin / ConvNeXt / third branch)
    if hasattr(model, 'get_branch_weights'):
        guarded('branch weights', lambda: extras.update(
            {f'Diag_BranchW_{k}': round(v, 4) for k, v in model.get_branch_weights().items()}))

    # 4) Grad-CAM + saliency on fixed, class-balanced test images
    if a_cfg.get('gradcam', True) and (fold_idx + 1) in a_cfg.get('gradcam_folds', [1]):
        def _cam():
            pth = explain.run_gradcam_analysis(
                model, ds, device, class_names, output_dir, fold_name,
                n_per_class=int(a_cfg.get('gradcam_per_class', 4)),
                forward_fn=logits_fn(model, model_name))
            if pth:
                plots.append(pth)
                print(f"    ✓ Grad-CAM: {pth}")
        guarded('Grad-CAM', _cam)
    return extras, plots


def get_paradigm_extras(model, paradigm_type, test_loader, device, model_cfg):
    extras = {}
    try:
        if paradigm_type == 'snn':
            test_images = next(iter(test_loader))[0][:4].to(device)
            spike_stats = model.get_spike_stats(test_images)
            extras['Avg_Firing_Rate'] = round(spike_stats['avg_firing_rate'], 4)
            extras['Avg_Sparsity'] = round(spike_stats['avg_sparsity'], 4)
        elif paradigm_type == 'transformer':
            info = count_attention_params(model)
            extras.update({'Backbone_Params': info['backbone_params'],
                           'Attention_Params': info['attention_params'],
                           'Head_Params': info['head_params']})
        elif paradigm_type in ('quantum', 'fusion_quantum'):
            q = count_quantum_params(model)
            extras.update({'Classical_Params': q['classical_params'], 'Quantum_Params': q['quantum_params']})
            n_q = model_cfg.get('n_qubits', model_cfg.get('quantum_n_qubits', 8))
            extras['N_Qubits'] = n_q
            extras['PQC_Layers'] = model_cfg.get('n_layers', model_cfg.get('quantum_n_layers', 2))
    except Exception as exc:
        print(f"    ⚠ paradigm extras failed: {exc}")
    return extras


# ─────────────────────────────────────────────
# Results bookkeeping
# ─────────────────────────────────────────────

def aggregate_folds(fold_rows: List[Dict], display_name, paradigm_type, task, dataset,
                    total_params, model_cfg, total_time, gflops=float('nan')) -> Dict[str, Any]:
    fold_df = pd.DataFrame(fold_rows)
    agg = {'Dataset': dataset, 'Model': display_name, 'Paradigm': paradigm_type, 'Task': task,
           'Folds': len(fold_rows), 'Total_Params': total_params, 'GFLOPs': gflops}
    agg['Mean_Best_Val_Acc'] = round(fold_df['Val_Best_Acc'].mean(), 4)
    agg['Std_Best_Val_Acc'] = round(fold_df['Val_Best_Acc'].std(), 4)
    for col in [c for c in fold_df.columns if c.startswith(('Test_', 'Diag_'))]:
        if not pd.api.types.is_numeric_dtype(fold_df[col]):
            continue
        clean = col.replace('Test_', '').replace('Diag_', '')
        agg[f'Mean_{clean}'] = round(fold_df[col].mean(), 4)
        agg[f'Std_{clean}'] = round(fold_df[col].std(), 4)
    agg['Mean_Inference_ms'] = round(fold_df['Inference_ms'].mean(), 2)
    agg['Max_GPU_Mem_GB'] = round(fold_df['GPU_Mem_GB'].max(), 2)
    agg['Total_Time_s'] = round(total_time, 1)
    agg['LR'] = model_cfg.get('lr', 1e-4)
    agg['Batch_Size'] = int(fold_df['Batch_Size'].min()) if 'Batch_Size' in fold_df else model_cfg.get('batch_size')
    skip = {'Fold', 'Best_Epoch', 'Convergence_Ep', 'Val_AUC', 'Val_Best_Acc', 'Fold_Time_s', 'Model',
            'Paradigm', 'Inference_ms', 'GPU_Mem_GB', 'Batch_Size'}
    for key, value in fold_rows[-1].items():
        if key not in agg and key not in skip and not key.startswith(('Test_', 'Diag_')):
            agg[key] = value
    return agg


def update_comparison(results_root: str, agg: Dict[str, Any]) -> str:
    """Rebuild <results_root>/comparison.csv from every model's summary.json.

    Rebuilding (instead of read-modify-write) makes it safe when several
    processes / GPUs train different models of the same dataset-task at once:
    whoever writes last includes every model finished so far, and the write is
    atomic (temp file + os.replace), so a reader never sees a half file.
    """
    import glob as _glob
    rows = {}
    for f in sorted(_glob.glob(os.path.join(results_root, '*', 'summary.json'))):
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                row = json.load(fh)
            rows[row.get('Model', os.path.basename(os.path.dirname(f)))] = row
        except Exception as exc:  # a summary being written right now
            print(f"    ⚠ skipped {f} while rebuilding comparison.csv: {exc}")
    rows[agg['Model']] = agg
    order = {MODEL_DISPLAY.get(k, k): i for i, k in enumerate(MODEL_ORDER)}
    df = pd.DataFrame(sorted(rows.values(), key=lambda r: order.get(r.get('Model'), 999)))
    path = os.path.join(results_root, 'comparison.csv')
    tmp = f"{path}.{os.getpid()}.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def is_cuda_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or 'out of memory' in str(exc).lower()


# ─────────────────────────────────────────────
# Main Model Runner
# ─────────────────────────────────────────────

def run_model_pipeline(model_name, cfg, all_results, resume=True, teacher_keys=frozenset()):
    data_cfg, cv_cfg, train_cfg, out_cfg = cfg['data'], cfg['cv'], cfg['training'], cfg['output']
    model_cfg = dict(cfg['models'].get(model_name) or {})

    dataset, task = data_cfg['dataset'], data_cfg['task']
    class_names = get_class_names(dataset, task)
    num_classes = len(class_names)
    n_folds = int(cv_cfg['n_folds'])
    seed = int(data_cfg.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_cfg['model_key'] = model_name
    model_cfg['dataset_name'] = dataset

    display_name = MODEL_DISPLAY.get(model_name, model_name)
    results_root = os.path.join(out_cfg['output_dir'], f"{dataset}_{task}")
    model_output_dir = os.path.join(results_root, display_name)
    os.makedirs(model_output_dir, exist_ok=True)
    summary_path = os.path.join(model_output_dir, 'summary.json')

    if resume and os.path.exists(summary_path):
        with open(summary_path, 'r', encoding='utf-8') as fh:
            agg = json.load(fh)
        if agg.get('Folds') == n_folds:
            print(f"\n✓ {display_name} on {dataset}/{task} already complete — skipping (resume)")
            all_results.append(agg)
            update_comparison(results_root, agg)
            return

    set_seed(seed, deterministic=cfg.get('gpu', {}).get('deterministic', False))
    model_proto, display_name, paradigm_type = build_model(model_name, num_classes, model_cfg)
    total_params, trainable_params = count_parameters(model_proto)
    gflops = (count_gflops(LogitsOnly(model_proto, model_name))
              if (cfg.get('analysis') or {}).get('flops', True) else float('nan'))
    del model_proto

    print(f"\n{'═' * 70}")
    print(f"  MODEL: {display_name} | Paradigm: {paradigm_type.upper()}")
    print(f"  Dataset: {dataset} | Task: {task} ({num_classes} classes) | Device: {device}")
    print(f"  Params: {total_params:,} total, {trainable_params:,} trainable | GFLOPs/img: {gflops}")
    print(f"  {n_folds}-Fold CV | Max Epochs: {train_cfg['epochs']} | Batch: {model_cfg.get('batch_size', 32)}")
    print(f"{'═' * 70}", flush=True)

    wandb_logger = None
    if out_cfg.get('wandb_enabled', False):
        wandb_logger = WandBLogger(
            project=out_cfg.get('wandb_project', 'breast-cancer-final'),
            config=build_wandb_run_config(cfg, model_name, display_name, paradigm_type, model_cfg),
            run_name=f"{dataset}-{task}-{display_name}",
            group=f"{dataset}-{task}",
            tags=[dataset, task, paradigm_type, model_name],
        )
        wandb_logger.init(model=None, model_name=display_name)

    fold_rows: List[Dict[str, Any]] = []
    model_start_time = time.time()
    class_weights = None
    batch_size = int(model_cfg.get('batch_size', 32))
    num_workers = int(data_cfg.get('num_workers', 4))
    effective_bs = batch_size  # shrinks permanently after a CUDA OOM

    try:
        for fold_idx, train_loader, val_loader, test_loader, _ in get_multidataset_kfold_splits(
            dataset_name=dataset,
            data_dir=data_cfg.get('data_dir'),
            task=task,
            n_folds=n_folds,
            batch_size=batch_size,
            subset_size=data_cfg.get('subset', None),
            num_workers=num_workers,
            seed=seed,
        ):
            print(f"\n  ── Fold {fold_idx + 1}/{n_folds} ──", flush=True)
            fold_json = os.path.join(model_output_dir, f'fold{fold_idx + 1}_result.json')
            if resume and os.path.exists(fold_json):
                with open(fold_json, 'r', encoding='utf-8') as fh:
                    fold_rows.append(json.load(fh))
                print(f"    ✓ fold {fold_idx + 1} already done — loaded {fold_json}")
                continue

            if class_weights is None and num_classes > 2:
                class_weights = compute_class_weights(train_loader.dataset.labels.tolist(), num_classes)
                print("  ⚙️  Class weights: " + " | ".join(
                    f"{class_names[i]}: {class_weights[i]:.3f}" for i in range(num_classes)))

            fold_bs = effective_bs
            for attempt in range(4):
                model = None
                hit_oom = False
                try:
                    if fold_bs != batch_size:
                        train_loader = make_loader(train_loader.dataset, fold_bs, True, num_workers, drop_last=True)
                        val_loader = make_loader(val_loader.dataset, fold_bs, False, num_workers)
                    if device.type == 'cuda':
                        torch.cuda.reset_peak_memory_stats(device)
                    set_seed(seed + fold_idx)
                    model, _, _ = build_model(model_name, num_classes, model_cfg)
                    if model_name == 'ensemble_distillation':
                        load_distillation_teachers(model, num_classes, fold_idx, results_root)
                    model = model.to(device)

                    fold_result = train_fold(
                        model, model_cfg, train_cfg, train_loader, val_loader, device,
                        model_output_dir, fold_idx, display_name, num_classes,
                        wandb_logger=wandb_logger, class_weights=class_weights,
                    )
                    use_amp = bool(model_cfg.get('use_amp', True)) and device.type == 'cuda'
                    test_metrics, plots, test_labels, test_probs = evaluate_on_test(
                        model, model_name, model_cfg, fold_result['best_path'], test_loader, device,
                        num_classes, class_names, display_name, model_output_dir, fold_idx, use_amp,
                    )
                    effective_bs = fold_bs
                    break
                except Exception as exc:
                    if not is_cuda_oom(exc) or fold_bs <= 2 or attempt == 3:
                        raise
                    hit_oom = True
                # Free memory only AFTER leaving the except block: the live
                # exception's traceback still references the failed fold's
                # model/optimizer/activations.
                if hit_oom:
                    model = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    fold_bs = max(2, fold_bs // 2)
                    print(f"    ⚠ CUDA OOM — retrying fold {fold_idx + 1} with batch_size={fold_bs}", flush=True)

            # Training peak memory, read BEFORE the post-hoc analyses (Grad-CAM runs in fp32).
            gpu_mem = get_gpu_memory_peak(device)
            paradigm_extras = get_paradigm_extras(model, paradigm_type, test_loader, device, model_cfg)
            analysis_extras, analysis_plots = run_test_analyses(
                model, model_name, model_cfg, cfg, test_loader, device, num_classes, class_names,
                display_name, model_output_dir, fold_idx, use_amp, test_labels, test_probs,
            )
            plots = plots + analysis_plots
            try:
                avg_inf, _ = measure_inference_time(LogitsOnly(model, model_name), device, num_runs=30)
            except Exception as exc:
                print(f"    ⚠ inference timing failed: {exc}")
                avg_inf = float('nan')

            fold_entry = {
                'Model': display_name,
                'Paradigm': paradigm_type,
                'Fold': fold_idx + 1,
                'Batch_Size': fold_bs,
                'Best_Epoch': fold_result['best_epoch'],
                'Convergence_Ep': fold_result['convergence_epoch'],
                'Val_AUC': round(float(fold_result['best_val_auc']), 4),
                'Val_Best_Acc': round(float(fold_result['best_val_acc']), 4),
                'Test_Acc': round(float(test_metrics['accuracy']), 4),
                'Test_BalAcc': round(float(test_metrics['balanced_accuracy']), 4),
                'Test_Sensitivity': round(float(test_metrics['sensitivity']), 4),
                'Test_Specificity': round(float(test_metrics['specificity']), 4),
                'Test_F1': round(float(test_metrics['f1']), 4),
                'Test_AUC': round(float(test_metrics['auc']), 4),
                'Test_MCC': round(float(test_metrics['mcc']), 4),
                'Test_FNR': round(float(test_metrics['fnr']), 4),
                'Test_PPV': round(float(test_metrics['ppv']), 4),
                'Test_NPV': round(float(test_metrics['npv']), 4),
                'Inference_ms': round(float(avg_inf), 2),
                'GPU_Mem_GB': round(float(gpu_mem), 2),
                'Fold_Time_s': round(float(fold_result['fold_time_s']), 1),
                'Diag_Epochs_Run': int(fold_result['epochs_run']),
                'Diag_Sec_Per_Epoch': round(float(fold_result['fold_time_s']) / max(1, fold_result['epochs_run']), 1),
            }
            fold_entry.update({k: (v.item() if hasattr(v, 'item') else v) for k, v in paradigm_extras.items()})
            fold_entry.update({k: (v.item() if hasattr(v, 'item') else v) for k, v in analysis_extras.items()})
            fold_rows.append(fold_entry)
            with open(fold_json, 'w', encoding='utf-8') as fh:
                json.dump(fold_entry, fh, indent=2, default=float)

            if wandb_logger is not None:
                wandb_logger.log_fold_result(fold_idx + 1, fold_entry, plots + [fold_result.get('curves_path')])

            print(f"    → ValAcc: {fold_result['best_val_acc']:.4f} | TestAcc: {test_metrics['accuracy']:.4f} | "
                  f"AUC: {test_metrics['auc']:.4f} | F1: {test_metrics['f1']:.4f} | "
                  f"MCC: {test_metrics['mcc']:.4f} | FNR: {test_metrics['fnr']:.4f}", flush=True)

            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        if not fold_rows:
            raise RuntimeError("no folds were produced")

        total_model_time = time.time() - model_start_time
        fold_df = pd.DataFrame(fold_rows)
        fold_csv = os.path.join(model_output_dir, f"{display_name}_fold_results.csv")
        fold_df.to_csv(fold_csv, index=False)

        agg = aggregate_folds(fold_rows, display_name, paradigm_type, task, dataset,
                              total_params, model_cfg, total_model_time, gflops)
        with open(summary_path, 'w', encoding='utf-8') as fh:
            json.dump(agg, fh, indent=2, default=float)
        comparison_path = update_comparison(results_root, agg)
        all_results.append(agg)

        if wandb_logger is not None:
            wandb_logger.log_summary(agg, fold_rows)
            wandb_logger.log_files([fold_csv, summary_path], base_path=model_output_dir)

        # Disk hygiene: fold checkpoints are only needed for distillation teachers
        # (or if explicitly requested). TBCA checkpoints are ~0.5 GB each.
        if not out_cfg.get('keep_checkpoints', False) and model_name not in teacher_keys:
            for fold_idx in range(n_folds):
                ckpt = os.path.join(model_output_dir, f'best_model_fold{fold_idx + 1}.pth')
                if os.path.exists(ckpt):
                    os.remove(ckpt)

        print(f"\n  ╔═══ {display_name} SUMMARY ({dataset}/{task}, {n_folds}-Fold) ═══╗")
        print(f"  ║ Val Accuracy:   {agg['Mean_Best_Val_Acc']:.4f} ± {agg['Std_Best_Val_Acc']:.4f}")
        for label, key in [('Test Accuracy', 'Acc'), ('Balanced Acc', 'BalAcc'), ('F1 (macro)', 'F1'),
                           ('AUC', 'AUC'), ('MCC', 'MCC'), ('Sensitivity', 'Sensitivity'),
                           ('Specificity', 'Specificity'), ('FNR', 'FNR')]:
            print(f"  ║ {label + ':':<15} {agg[f'Mean_{key}']:.4f} ± {agg[f'Std_{key}']:.4f}")
        print(f"  ║ Time:           {agg['Total_Time_s']:.0f}s")
        print(f"  ╚{'═' * 40}╝")
        print(f"  Comparison table: {comparison_path}", flush=True)
    finally:
        if wandb_logger is not None:
            wandb_logger.finish()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Unified Training Pipeline')
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--models', nargs='+', default=None, help='Specific models to run (overrides config)')
    parser.add_argument('--dataset', type=str, default=None, help=f'One of {SUPPORTED_DATASETS}')
    parser.add_argument('--task', type=str, default=None, help='binary or multi')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--folds', type=int, default=None)
    parser.add_argument('--subset', type=int, default=None)
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--no-resume', action='store_true', help='retrain even if results exist')
    parser.add_argument('--no-wandb', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='quick check: 2 folds, 1 epoch, 64 images')
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.dataset:
        cfg['data']['dataset'] = args.dataset
        cfg['data']['data_dir'] = args.data_dir or default_data_dir(args.dataset)
    elif args.data_dir:
        cfg['data']['data_dir'] = args.data_dir
    if args.task:
        cfg['data']['task'] = args.task
    if args.epochs:
        cfg['training']['epochs'] = args.epochs
    if args.folds:
        cfg['cv']['n_folds'] = args.folds
    if args.subset:
        cfg['data']['subset'] = args.subset
    if args.output_dir:
        cfg['output']['output_dir'] = args.output_dir
    if args.no_wandb:
        cfg['output']['wandb_enabled'] = False
    if args.smoke:
        cfg['training']['epochs'] = 1
        cfg['cv']['n_folds'] = 2
        cfg['data']['subset'] = cfg['data'].get('subset') or 64
        cfg['output']['output_dir'] = os.path.join(cfg['output']['output_dir'], '_smoke')
        cfg['output']['wandb_enabled'] = False

    if args.models:
        unknown = [m for m in args.models if m not in MODEL_ORDER]
        if unknown:
            print(f"⚠ Unknown model keys ignored: {unknown}")
        # keep canonical order so distillation teachers always run first
        models_to_run = [m for m in MODEL_ORDER if m in args.models]
    else:
        models_to_run = [m for m in MODEL_ORDER if cfg['models'].get(m, {}).get('enabled', False)]

    if not models_to_run:
        print("No models enabled! Check config.yaml or use --models flag.")
        return

    gpu_cfg = cfg.get('gpu', {})
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = bool(gpu_cfg.get('use_tf32', True))
        torch.backends.cudnn.allow_tf32 = bool(gpu_cfg.get('use_tf32', True))
        torch.backends.cudnn.benchmark = bool(gpu_cfg.get('benchmark_mode', True))
        print(f"\n🚀 GPU: {torch.cuda.get_device_name(0)} | TF32: {torch.backends.cuda.matmul.allow_tf32} "
              f"| cuDNN benchmark: {torch.backends.cudnn.benchmark}")
    else:
        print("\n⚠ CUDA not available — running on CPU")

    teacher_keys = set()
    if 'ensemble_distillation' in models_to_run:
        for t in cfg['models'].get('ensemble_distillation', {}).get('teacher_models', []) or []:
            teacher_keys.add(TEACHER_TO_MODEL_KEY.get(t, t))
        missing = [t for t in teacher_keys if t not in models_to_run]
        results_root = os.path.join(cfg['output']['output_dir'], f"{cfg['data']['dataset']}_{cfg['data']['task']}")
        missing = [t for t in missing if not os.path.exists(os.path.join(results_root, MODEL_DISPLAY.get(t, t)))]
        if missing:
            print(f"⚠ ensemble_distillation teachers {missing} are not scheduled; adding them before it")
            models_to_run = [m for m in MODEL_ORDER if m in set(models_to_run) | set(missing)]

    print("╔══════════════════════════════════════════════════════════════╗")
    print("║   BREAST CANCER — MULTI-PARADIGM MODEL COMPARISON            ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"  Dataset: {cfg['data']['dataset']} ({cfg['data'].get('data_dir')}) | Task: {cfg['data']['task']}")
    print(f"  Folds: {cfg['cv']['n_folds']} | Epochs: {cfg['training']['epochs']} | Subset: {cfg['data'].get('subset')}")
    print(f"  Models ({len(models_to_run)}): {', '.join(models_to_run)}", flush=True)

    pipeline_start = time.time()
    all_results, failed = [], []

    for model_name in models_to_run:
        try:
            run_model_pipeline(model_name, cfg, all_results, resume=not args.no_resume,
                               teacher_keys=frozenset(teacher_keys))
        except Exception as e:
            print(f"\n  ✗ ERROR running {model_name}: {e}", flush=True)
            traceback.print_exc()
            failed.append(model_name)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    pipeline_time = time.time() - pipeline_start
    if all_results:
        comparison_df = pd.DataFrame(all_results)
        key_cols = ['Model', 'Mean_Acc', 'Mean_F1', 'Mean_AUC', 'Mean_MCC', 'Mean_Sensitivity',
                    'Mean_Specificity', 'Mean_FNR', 'Total_Params', 'Total_Time_s']
        print(f"\n{'═' * 70}\n  COMPARISON — {cfg['data']['dataset']} / {cfg['data']['task']}\n{'═' * 70}")
        print(comparison_df[[c for c in key_cols if c in comparison_df.columns]].to_string(index=False))
    # Significance tests / CIs / efficiency + magnification tables for this dataset-task.
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scripts'))
        from statistical_analysis import analyse
        analyse(os.path.join(cfg['output']['output_dir'], f"{cfg['data']['dataset']}_{cfg['data']['task']}"),
                (cfg.get('analysis') or {}).get('stats_references'))
    except Exception as exc:
        print(f"⚠ statistical analysis failed: {exc}")
    print(f"\nTotal pipeline time: {pipeline_time / 3600:.2f} h")
    if failed:
        print(f"✗ Failed models: {failed}")
    print("\n✓ Pipeline complete!")


if __name__ == '__main__':
    main()
