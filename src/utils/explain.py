"""
Post-training explainability and quantum-component analyses (reviewer requests).

Everything here runs on an already-trained model, on the fixed held-out test
set, and never changes the model's weights (perturbations are undone).

1. Grad-CAM, architecture-agnostic
   The target layer is found automatically: the last module (in execution
   order) whose output is a spatial map -- NCHW / NHWC conv or Swin maps, or
   ViT/DeiT token sequences that can be reshaped to a square grid. For
   multi-backbone fusion models (TBCA, Dual-Branch, ...) one CAM is produced
   per top-level branch, plus their mean, so the paper can show what the Swin,
   ConvNeXt and EfficientNet branches each look at.
2. Vanilla-gradient saliency (|d score / d input|, max over RGB).
3. Quantum / feature-map block probes
   - block ablation: the feature-map block's residual output is zeroed at test
     time -> how much the classifier relies on it (fair for quantum, MLP and
     identity cores alike);
   - circuit sensitivity: Gaussian noise of sigma radians added to every
     variational angle of every quantum circuit in the model;
   - the block's low-dimensional core outputs (e.g. 8 <Z> values) are saved
     for the test set with a 2-D PCA plot and per-class means.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

# Largest spatial size accepted as a "branch" CAM layer: anything bigger is a
# stem / patch-embedding output, not a semantic feature map.
_MAX_CAM_SIDE = 56
_MIN_CAM_SIDE = 4


# ─────────────────────────────────────────────
# Spatial-layer discovery
# ─────────────────────────────────────────────

def _as_nchw(t: torch.Tensor) -> Optional[torch.Tensor]:
    """Return a (B, C, H, W) view of a spatial activation, or None."""
    if not torch.is_tensor(t) or not t.is_floating_point():
        return None
    if t.ndim == 4:
        _, a, b, c = t.shape
        if b == c:                      # NCHW (also when C == H == W)
            return t
        if a == b:                      # NHWC (timm Swin)
            return t.permute(0, 3, 1, 2)
        return None
    if t.ndim == 3:                     # tokens (B, N, C)
        n = t.shape[1]
        for extra in (0, 1, 2):         # plain / CLS / CLS+distillation
            side = int(math.isqrt(n - extra)) if n - extra > 0 else 0
            if side >= _MIN_CAM_SIDE and side * side == n - extra:
                grid = t[:, extra:, :]
                return grid.transpose(1, 2).reshape(t.shape[0], t.shape[2], side, side)
    return None


def _spatial_side(t: torch.Tensor) -> int:
    v = _as_nchw(t)
    return -1 if v is None else int(v.shape[-1])


def discover_cam_layers(model: nn.Module, example: torch.Tensor,
                        forward_fn: Optional[Callable] = None) -> Dict[str, str]:
    """Map 'branch name' -> module name of the last spatial layer in that branch.

    Branch = top-level child of the model. Also returns key '__last__' for the
    last spatial layer of the whole forward pass.
    """
    order: List[Tuple[str, int]] = []
    hooks = []
    for name, module in model.named_modules():
        if not name:
            continue

        def hook(mod, inp, out, _name=name):
            out = out[0] if isinstance(out, (tuple, list)) and len(out) else out
            if torch.is_tensor(out):
                side = _spatial_side(out)
                if _MIN_CAM_SIDE <= side <= _MAX_CAM_SIDE:
                    order.append((_name, side))
        hooks.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            (forward_fn or model)(example)
    finally:
        for h in hooks:
            h.remove()

    layers: Dict[str, str] = {}
    for name, _ in order:                       # later entries overwrite -> last executed wins
        layers[name.split('.')[0]] = name
    if order:
        layers['__last__'] = order[-1][0]
    return layers


# ─────────────────────────────────────────────
# Grad-CAM / saliency
# ─────────────────────────────────────────────

def _get_module(model: nn.Module, name: str) -> nn.Module:
    return dict(model.named_modules())[name]


def grad_cam(model: nn.Module, images: torch.Tensor, layer_names: Sequence[str],
             target: Optional[torch.Tensor] = None,
             forward_fn: Optional[Callable] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Grad-CAM for several layers in ONE forward/backward pass.

    Returns ({layer_name: cams (B, H, W) in [0,1] at input resolution}, predicted classes).
    The score explained is the logit of `target` (default: the predicted class).
    """
    forward_fn = forward_fn or model
    acts: Dict[str, torch.Tensor] = {}
    hooks = []
    for lname in layer_names:
        def fwd_hook(mod, inp, out, _n=lname):
            out = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(out) and out.requires_grad:
                out.retain_grad()
                acts[_n] = out
        hooks.append(_get_module(model, lname).register_forward_hook(fwd_hook))

    model.eval()
    model.zero_grad(set_to_none=True)
    x = images.clone().requires_grad_(True)
    try:
        with torch.enable_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            logits = forward_fn(x).float()
            preds = logits.argmax(1)
            tgt = preds if target is None else target
            logits.gather(1, tgt.view(-1, 1)).sum().backward()
    finally:
        for h in hooks:
            h.remove()

    cams: Dict[str, np.ndarray] = {}
    size = images.shape[-2:]
    for lname, a in acts.items():
        if a.grad is None:
            continue
        a_map, g_map = _as_nchw(a.detach()), _as_nchw(a.grad.detach())
        if a_map is None or g_map is None:
            continue
        weights = g_map.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * a_map).sum(1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam.float(), size=size, mode='bilinear', align_corners=False)[:, 0]
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        cams[lname] = cam.cpu().numpy()
    model.zero_grad(set_to_none=True)
    return cams, preds.detach().cpu().numpy()


def saliency(model: nn.Module, images: torch.Tensor, target: Optional[torch.Tensor] = None,
             forward_fn: Optional[Callable] = None) -> np.ndarray:
    """Vanilla gradient saliency, (B, H, W) in [0, 1]."""
    model.eval()
    model.zero_grad(set_to_none=True)
    x = images.clone().requires_grad_(True)
    with torch.enable_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        logits = (forward_fn or model)(x).float()
        tgt = logits.argmax(1) if target is None else target
        logits.gather(1, tgt.view(-1, 1)).sum().backward()
    sal = x.grad.detach().abs().amax(1)
    sal = sal / (sal.flatten(1).quantile(0.99, dim=1).view(-1, 1, 1) + 1e-8)
    model.zero_grad(set_to_none=True)
    return sal.clamp(0, 1).cpu().numpy()


def _denorm(img: torch.Tensor) -> np.ndarray:
    arr = img.detach().cpu().numpy().transpose(1, 2, 0)
    return np.clip(arr * IMAGENET_STD + IMAGENET_MEAN, 0, 1)


def pick_examples(dataset, n_per_class: int, num_classes: int, seed: int = 0) -> List[int]:
    """Deterministic, class-balanced test indices -- identical for every model."""
    labels = np.asarray(dataset.labels)
    rng = np.random.RandomState(seed)
    idx: List[int] = []
    for c in range(num_classes):
        pool = np.where(labels == c)[0]
        if len(pool):
            idx.extend(rng.choice(pool, size=min(n_per_class, len(pool)), replace=False).tolist())
    return idx


_BRANCH_PRETTY = {
    'swin_branch': 'Swin', 'convnext_branch': 'ConvNeXt', 'efficientnet_branch': 'EfficientNet',
    'efficientnet_backbone': 'EfficientNet', 'vit_branch': 'Hybrid-ViT', 'swin': 'Swin',
    'convnext': 'ConvNeXt', 'backbone': 'Backbone', 'features': 'Backbone',
    'quantum_stem': 'Quantum-Stem', 'student': 'Student',
}


def run_gradcam_analysis(model: nn.Module, dataset, device: torch.device, class_names: Sequence[str],
                         output_dir: str, tag: str, n_per_class: int = 4, seed: int = 0,
                         forward_fn: Optional[Callable] = None) -> Optional[str]:
    """Save a Grad-CAM / saliency figure + raw maps for a few fixed test images."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    idx = pick_examples(dataset, n_per_class, len(class_names), seed)
    if not idx:
        return None
    images = torch.stack([dataset[i][0] for i in idx]).to(device)
    labels = np.array([int(dataset.labels.iloc[i]) for i in idx])

    layers = discover_cam_layers(model, images[:1], forward_fn)
    if not layers:
        print("    ⚠ Grad-CAM: no spatial layer found — skipped")
        return None
    branch_layers = {k: v for k, v in layers.items() if k != '__last__'}
    # Single-backbone model -> one CAM column; fusion -> one per branch + mean.
    if len(branch_layers) <= 1:
        columns = {'Grad-CAM': layers['__last__']}
    else:
        columns = {_BRANCH_PRETTY.get(k, k): v for k, v in branch_layers.items()}

    # Batches of 4 keep memory low even for the 140M-parameter TBCA models.
    cams: Dict[str, List[np.ndarray]] = {c: [] for c in columns}
    preds_all, sal_all = [], []
    for s in range(0, len(idx), 4):
        chunk = images[s:s + 4]
        c, p = grad_cam(model, chunk, list(columns.values()), forward_fn=forward_fn)
        for col, lname in columns.items():
            cams[col].append(c.get(lname, np.zeros((len(chunk),) + tuple(chunk.shape[-2:]))))
        preds_all.append(p)
        sal_all.append(saliency(model, chunk, forward_fn=forward_fn))
    cams_np = {k: np.concatenate(v) for k, v in cams.items()}
    if len(columns) > 1:
        cams_np['Mean CAM'] = np.mean(np.stack(list(cams_np.values())), axis=0)
    preds = np.concatenate(preds_all)
    sal = np.concatenate(sal_all)

    np.savez_compressed(os.path.join(output_dir, f'{tag}_gradcam.npz'), indices=np.array(idx), labels=labels,
                        preds=preds, saliency=sal, layers=np.array([f'{k}={v}' for k, v in columns.items()]),
                        **{f'cam_{k.replace(" ", "_")}': v for k, v in cams_np.items()})

    col_names = ['Image'] + list(cams_np.keys()) + ['Saliency']
    n_rows, n_cols = len(idx), len(col_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.3 * n_cols, 2.3 * n_rows), squeeze=False)
    for r in range(n_rows):
        img = _denorm(images[r])
        for c, cname in enumerate(col_names):
            ax = axes[r, c]
            ax.axis('off')
            if cname == 'Image':
                ax.imshow(img)
                ok = 'OK' if preds[r] == labels[r] else 'WRONG'
                ax.set_title(f"GT {class_names[labels[r]]}\nPred {class_names[preds[r]]} ({ok})", fontsize=8)
            elif cname == 'Saliency':
                ax.imshow(sal[r], cmap='inferno')
                if r == 0:
                    ax.set_title('Saliency', fontsize=9)
            else:
                ax.imshow(img)
                ax.imshow(cams_np[cname][r], cmap='jet', alpha=0.45)
                if r == 0:
                    ax.set_title(cname, fontsize=9)
    plt.tight_layout()
    path = os.path.join(output_dir, f'{tag}_gradcam.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path


# ─────────────────────────────────────────────
# Quantum / feature-map block probes
# ─────────────────────────────────────────────

def quantum_circuits(model: nn.Module) -> List[nn.Module]:
    from ..models.quantum.vectorized_circuit import VectorizedQuantumCircuit
    return [m for m in model.modules() if isinstance(m, VectorizedQuantumCircuit)]


def feature_map_block(model: nn.Module) -> Optional[nn.Module]:
    return getattr(model, 'feature_map_quantum', None)


@contextmanager
def zero_feature_map_block(model: nn.Module):
    """Temporarily make the feature-map block contribute nothing."""
    block = feature_map_block(model)
    if block is None:
        yield False
        return
    handle = block.register_forward_hook(lambda m, i, o: torch.zeros_like(o))
    try:
        yield True
    finally:
        handle.remove()


@contextmanager
def perturb_quantum_angles(model: nn.Module, sigma: float, seed: int = 0):
    """Temporarily add N(0, sigma^2) radians to every variational angle."""
    circuits = quantum_circuits(model)
    saved = []
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for circ in circuits:
            for p in circ.parameters():
                saved.append((p, p.detach().clone()))
                p.add_((torch.randn(p.shape, generator=gen) * sigma).to(p.device, p.dtype))
    try:
        yield len(circuits) > 0
    finally:
        with torch.no_grad():
            for p, orig in saved:
                p.copy_(orig)


@torch.no_grad()
def collect_core_features(model: nn.Module, loader, device: torch.device) -> Optional[Dict[str, np.ndarray]]:
    """Outputs of the feature-map block's low-dimensional core for every test image."""
    block = feature_map_block(model)
    if block is None:
        return None
    feats, labels = [], []
    handle = block.quantum.register_forward_hook(lambda m, i, o: feats.append(o.detach().float().cpu()))
    model.eval()
    try:
        for x, y in loader:
            model(x.to(device, non_blocking=True))
            labels.append(np.asarray(y))
    finally:
        handle.remove()
    return {'features': torch.cat(feats).numpy(), 'labels': np.concatenate(labels)}


def plot_core_features(data: Dict[str, np.ndarray], class_names: Sequence[str], output_dir: str,
                       tag: str, core_type: str) -> Optional[str]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    f, y = data['features'], data['labels']
    if f.ndim != 2 or len(f) < 3:
        return None
    centred = f - f.mean(0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    pcs = centred @ vt[:2].T
    var = (s ** 2) / max((s ** 2).sum(), 1e-12)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for c in np.unique(y):
        m = y == c
        a1.scatter(pcs[m, 0], pcs[m, 1], s=6, alpha=0.5, label=class_names[c] if c < len(class_names) else c)
    a1.set_xlabel(f'PC1 ({var[0]:.0%})')
    a1.set_ylabel(f'PC2 ({var[1]:.0%})' if len(var) > 1 else 'PC2')
    a1.set_title(f'{core_type} core outputs (test set)')
    a1.legend(markerscale=3, fontsize=8)
    width = 0.8 / max(len(np.unique(y)), 1)
    for j, c in enumerate(np.unique(y)):
        a2.bar(np.arange(f.shape[1]) + j * width, f[y == c].mean(0), width,
               yerr=f[y == c].std(0), capsize=2, label=class_names[c] if c < len(class_names) else c)
    a2.set_xlabel('qubit / unit')
    a2.set_ylabel('mean output' + (' ⟨Z⟩' if core_type == 'quantum' else ''))
    a2.set_title('Per-class mean ± std')
    a2.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(output_dir, f'{tag}_core_features.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return path
