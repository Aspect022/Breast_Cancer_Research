"""
Print tensor dimensions at every major stage of a TBCA model (for the paper's
architecture figure, reviewer R1 minor comment) plus parameter counts per part.

    python scripts/tbca_tensor_shapes.py                       # proposed TBCA-CNN-FM-Quantum
    python scripts/tbca_tensor_shapes.py --core mlp
    python scripts/tbca_tensor_shapes.py --model triple_branch_fusion_quantum_stem
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='triple_branch_fusion_cnn_featuremap_quantum')
    ap.add_argument('--config', default='config.yaml')
    args = ap.parse_args()

    import run_pipeline as rp
    cfg = rp.load_config(args.config)
    model_cfg = dict(cfg['models'][args.model])
    model, display, _ = rp.build_model(args.model, 2, model_cfg)
    model.eval()

    stages = {
        'quantum_stem': 'Quantum stem (pre-split)',
        'swin_branch.backbone': 'Swin-S backbone (pooled)',
        'convnext_branch.backbone': 'ConvNeXt-S backbone (pooled)',
        'efficientnet_branch.features': 'EfficientNet-B5 feature map',
        'feature_map_quantum.compress': 'FM block: compress -> angles',
        'feature_map_quantum.quantum': 'FM block: core (VQC <Z> / MLP / identity)',
        'feature_map_quantum.expand': 'FM block: expand',
        'swin_proj': 'Projection Swin', 'convnext_proj': 'Projection ConvNeXt', 'effnet_proj': 'Projection EffNet',
        'quantum_bottleneck': 'Quantum bottleneck',
        'swin_to_convnext': 'Cross-attn Swin<-ConvNeXt', 'swin_to_effnet': 'Cross-attn Swin<-EffNet',
        'convnext_to_swin': 'Cross-attn ConvNeXt<-Swin', 'effnet_to_swin': 'Cross-attn EffNet<-Swin',
        'quantum_fusion': 'Quantum fusion', 'fusion_attention': 'Self-attention refinement',
        'classifier': 'Classifier',
    }
    modules = dict(model.named_modules())
    rows, hooks = [], []
    for name, label in stages.items():
        if name in modules and not isinstance(modules[name], torch.nn.Identity):
            def hook(m, i, o, _l=label, _n=name):
                shape = tuple(o.shape) if torch.is_tensor(o) else [tuple(t.shape) for t in o if torch.is_tensor(t)]
                rows.append((_l, shape, sum(p.numel() for p in m.parameters())))
            hooks.append(modules[name].register_forward_hook(hook))
    with torch.no_grad():
        model(torch.randn(1, 3, 224, 224))
    for h in hooks:
        h.remove()

    print(f"\n{display}: input (1, 3, 224, 224), total params {sum(p.numel() for p in model.parameters()):,}\n")
    print(f"{'stage':<45} {'output shape':<26} params")
    for label, shape, n in rows:
        print(f"{label:<45} {str(shape):<26} {n:,}")


if __name__ == '__main__':
    main()
