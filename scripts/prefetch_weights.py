"""
Download every ImageNet-pretrained backbone used by the model zoo ONCE,
before the multi-day run starts (retries included).

Why: the timm wrappers now refuse to silently fall back to random weights,
so a transient Hugging Face / PyTorch-hub outage in the middle of the run
would fail a model. Prefetching moves all downloads to the start.

    python scripts/prefetch_weights.py
"""

import sys
import time

import timm
from torchvision import models

TIMM_MODELS = [
    'swin_tiny_patch4_window7_224',
    'swin_small_patch4_window7_224',
    'swinv2_small_window16_256',
    'convnext_tiny',
    'convnext_small',
    'deit_tiny_distilled_patch16_224',
    'deit_small_distilled_patch16_224',
    'deit_base_distilled_patch16_224',
]

TORCHVISION = [
    (models.efficientnet_b3, models.EfficientNet_B3_Weights.IMAGENET1K_V1),
    (models.efficientnet_b5, models.EfficientNet_B5_Weights.IMAGENET1K_V1),
    (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
]


def with_retries(label, fn, attempts=6):
    for i in range(1, attempts + 1):
        try:
            fn()
            print(f"  ✓ {label}", flush=True)
            return True
        except Exception as exc:
            print(f"  attempt {i}/{attempts} failed for {label}: {exc}", flush=True)
            time.sleep(min(120, 10 * i))
    return False


def main():
    failed = []
    print("Prefetching timm weights (Hugging Face Hub)...")
    for name in TIMM_MODELS:
        if not with_retries(name, lambda n=name: timm.create_model(n, pretrained=True, num_classes=0)):
            failed.append(name)
    print("Prefetching torchvision weights...")
    for ctor, weights in TORCHVISION:
        if not with_retries(str(weights), lambda c=ctor, w=weights: c(weights=w)):
            failed.append(str(weights))
    if failed:
        print(f"⚠ Could not prefetch: {failed} (models needing them will fail and be reported)")
        sys.exit(1)
    print("All pretrained weights cached.")


if __name__ == '__main__':
    main()
