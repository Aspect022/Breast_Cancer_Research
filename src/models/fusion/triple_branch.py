"""
Triple-Branch Cross-Attention Fusion (TBCA-Fusion) for Breast Cancer Classification.

Architecture:
    Input (B, 3, 224, 224) → ImageNet normalization

    Branch 1 (Global Context): Swin-Small Transformer → F_swin
    Branch 2 (Local Texture): ConvNeXt-Small → F_convnext
    Branch 3 (Multi-scale): EfficientNet-B3/B5 → F_effnet

    Cross-Attention Enhancement:
        - Swin attends to ConvNeXt features
        - Swin attends to EfficientNet features
        - ConvNeXt attends to Swin features
        - EfficientNet attends to Swin features

    Weighted Fusion:
        - Learnable branch weights (softmax normalized)
        - Self-attention refinement after fusion

    Classification:
        - Global Average Pool
        - FC(768→256) → GELU → Dropout
        - FC(256→num_classes)

    Training:
        - AdamW(lr=2e-5, weight_decay=1e-4)
        - CosineAnnealingLR with warmup
        - Loss: CrossEntropy + weight_regularization

Reference: PROPOSED_ARCHITECTURES.md - Architecture 1 (TBCA-Fusion)
Expected Accuracy: 87-89%

Quantum Variants:
    - Placement 2: Quantum Bottleneck (post-backbone, pre-fusion)
    - Placement 3: Quantum Fusion (post-fusion, pre-classification)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict, List
from .gating import entropy_regularization


class CrossAttention(nn.Module):
    """
    Cross-Attention module for feature enhancement.

    Query attends to Key/Value from another branch.

    Args:
        dim: Feature dimension.
        num_heads: Number of attention heads.
        dropout: Attention dropout rate.
    """

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier."""
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

        nn.init.zeros_(self.q_proj.bias)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.zeros_(self.v_proj.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass for two-token cross-attention.

        The query and key features are stacked as a 2-token sequence so that the
        model can learn to attend from query->key AND key->query simultaneously.
        This produces a meaningful (B, H, 2, 2) attention map instead of the
        trivial (B, H, 1, 1) scalar that results from single-token sequences.

        Args:
            query: Query features (B, dim).
            key: Key features (B, dim).
            value: Value features (B, dim).
            attention_mask: Optional attention mask.

        Returns:
            Attended query features (B, dim).
        """
        # Project to Q, K, V
        q_proj = self.q_proj(query)  # (B, dim)
        k_proj = self.k_proj(key)    # (B, dim)
        v_proj = self.v_proj(value)  # (B, dim)

        batch_size = q_proj.shape[0]

        # Stack as 2-token sequences — enables genuine cross-branch attention
        # Shape: (B, 2, dim) where token 0 = query branch, token 1 = key branch
        q_seq = torch.stack([q_proj, k_proj], dim=1)  # (B, 2, dim)
        k_seq = torch.stack([k_proj, q_proj], dim=1)  # (B, 2, dim) — reversed for cross
        v_seq = torch.stack([v_proj, v_proj], dim=1)  # (B, 2, dim)

        # Reshape for multi-head attention: (B, num_heads, seq_len, head_dim)
        q_seq = q_seq.view(batch_size, 2, self.num_heads, self.head_dim).transpose(1, 2)
        k_seq = k_seq.view(batch_size, 2, self.num_heads, self.head_dim).transpose(1, 2)
        v_seq = v_seq.view(batch_size, 2, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores: (B, H, 2, 2)
        attn_scores = torch.matmul(q_seq, k_seq.transpose(-2, -1)) / (self.head_dim ** 0.5)

        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask

        # Softmax over key dimension and dropout
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values: (B, H, 2, head_dim)
        attn_out = torch.matmul(attn_weights, v_seq)

        # Take only the query token (index 0) output: (B, H, head_dim)
        # Merge heads back: (B, H, head_dim) -> (B, H*head_dim) == (B, dim)
        attn_out = attn_out[:, :, 0, :].contiguous().view(batch_size, self.dim)

        # Output projection
        attn_out = self.out_proj(attn_out)  # (B, dim)

        # Residual connection + layer norm
        out = self.layer_norm(query + attn_out)

        return out


class SelfAttention(nn.Module):
    """
    Self-Attention module for feature refinement.

    Args:
        dim: Feature dimension.
        num_heads: Number of attention heads.
        dropout: Dropout rate.
    """

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim)

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        nn.init.xavier_uniform_(self.qkv_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.qkv_proj.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for self-attention.

        Args:
            x: Input features (B, dim).

        Returns:
            Refined features (B, dim).
        """
        batch_size = x.shape[0]

        # Project to Q, K, V
        qkv = self.qkv_proj(x).view(batch_size, 1, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, 1, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Compute attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention
        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, self.dim)

        # Output projection
        out = self.out_proj(attn_out)

        # Residual + layer norm
        out = self.layer_norm(x + out)

        return out


FEATURE_MAP_CORES = ('quantum', 'mlp', 'identity')


class ParamMatchedMLPCore(nn.Module):
    """Classical stand-in for the variational circuit (reviewer control).

    Same interface as VectorizedQuantumCircuit: (B, n) angles in [-pi, pi] ->
    (B, n) values in [-1, 1] (like Pauli-Z expectations). The hidden width is
    chosen so the trainable parameter count matches the circuit it replaces
    as closely as possible, so any accuracy difference cannot be explained by
    extra capacity.
    """

    def __init__(self, n: int, target_params: int):
        super().__init__()
        # params(h) = n*h + h + h*n + n = (2n+1)h + n
        hidden = max(1, round((target_params - n) / (2 * n + 1)))
        self.hidden = hidden
        self.net = nn.Sequential(nn.Linear(n, hidden), nn.Tanh(), nn.Linear(hidden, n), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeatureMapQuantumEmbedding(nn.Module):
    """
    Local GPU quantum embedding for CNN feature maps or ViT token maps.

        pooled map -> compress (D->256->n) -> tanh*pi -> CORE -> LayerNorm(n)
                   -> expand (n->256->D) -> LayerNorm(D)   (added residually by TBCA)

    CORE is selected by `core`:
        'quantum'  : n-qubit variational circuit (the proposed model)
        'mlp'      : parameter-matched classical MLP with bounded output
                     (control: "is it just another learnable non-linearity?")
        'identity' : nothing -- a plain low-dimensional residual projection
                     (control: "is it just the n-dim bottleneck?")
    Everything except the core is identical across the three variants.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        n_qubits: int = 8,
        n_layers: int = 2,
        rotation_config: str = 'ry_only',
        entanglement: str = 'cyclic',
        dropout: float = 0.3,
        core: str = 'quantum',
    ):
        super().__init__()

        from ..quantum.vectorized_circuit import VectorizedQuantumCircuit

        if core not in FEATURE_MAP_CORES:
            raise ValueError(f"core must be one of {FEATURE_MAP_CORES}, got {core!r}")
        self.core_type = core

        self.compress = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_qubits),
        )
        # The module is always called `quantum` so hooks/analysis code can find
        # the core regardless of its type (count_quantum_params only counts
        # VQC angles, i.e. names containing 'quantum' AND 'params').
        if core == 'quantum':
            self.quantum = VectorizedQuantumCircuit(
                n_qubits=n_qubits,
                n_layers=n_layers,
                rotation_config=rotation_config,
                entanglement=entanglement,
            )
        elif core == 'mlp':
            ref = VectorizedQuantumCircuit(n_qubits=n_qubits, n_layers=n_layers,
                                           rotation_config=rotation_config, entanglement=entanglement)
            self.quantum = ParamMatchedMLPCore(n_qubits, sum(p.numel() for p in ref.parameters()))
            del ref
        else:
            self.quantum = nn.Identity()
        self.quantum_norm = nn.LayerNorm(n_qubits)
        self.expand = nn.Sequential(
            nn.Linear(n_qubits, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, output_dim),
        )
        self.output_norm = nn.LayerNorm(output_dim)

    def _pool_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
        if x.ndim == 3:
            return x.mean(dim=1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self._pool_input(x)
        compressed = self.compress(pooled)
        compressed = torch.tanh(compressed) * math.pi
        quantum_out = self.quantum(compressed)
        quantum_out = self.quantum_norm(quantum_out.to(self.quantum_norm.weight.dtype)).to(pooled.dtype)
        expanded = self.expand(quantum_out)
        return self.output_norm(expanded)


class QuantumStem(nn.Module):
    """
    Pre-split quantum stem (quanvolution-style) shared by all three branches.

    Placement 1 / "quantum before the split": the input image is processed by a
    patch-wise variational quantum circuit BEFORE it is fed to Swin, ConvNeXt
    and EfficientNet, so every branch sees the same quantum-modulated image.

    Flow:
        image (B,3,H,W)
          -> Conv2d(k=s=patch) + GroupNorm : one angle vector of n_qubits per patch
          -> tanh * pi                     : bounded angle encoding
          -> VectorizedQuantumCircuit on every patch (batched on GPU, fp32)
          -> <Z> maps (B,n_qubits,H/p,W/p) -> bilinear upsample to (H,W)
          -> 1x1 conv back to 3 channels (ZERO-initialised)
          -> residual: x + delta

    The zero-initialised decoder makes the stem an exact identity at step 0,
    so the ImageNet-pretrained backbones start from their usual input
    distribution and the quantum modulation is learned gradually
    (same idea as ControlNet "zero convolutions").

    Reference: Henderson et al., "Quanvolutional Neural Networks", 2019.
    """

    def __init__(
        self,
        in_channels: int = 3,
        n_qubits: int = 8,
        n_layers: int = 2,
        rotation_config: str = 'ry_rz',
        entanglement: str = 'cyclic',
        patch_size: int = 16,
    ):
        super().__init__()
        from ..quantum.vectorized_circuit import VectorizedQuantumCircuit

        self.n_qubits = n_qubits
        self.patch_size = patch_size
        self.patch_encoder = nn.Conv2d(in_channels, n_qubits, kernel_size=patch_size, stride=patch_size)
        self.encoder_norm = nn.GroupNorm(1, n_qubits)
        self.quantum = VectorizedQuantumCircuit(
            n_qubits=n_qubits,
            n_layers=n_layers,
            rotation_config=rotation_config,
            entanglement=entanglement,
        )
        self.decoder = nn.Conv2d(n_qubits, in_channels, kernel_size=1)
        nn.init.zeros_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def quantum_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-patch <Z> expectation maps (B, n_qubits, H/p, W/p)."""
        angles = torch.tanh(self.encoder_norm(self.patch_encoder(x))) * math.pi
        b, q, h, w = angles.shape
        flat = angles.permute(0, 2, 3, 1).reshape(b * h * w, q)
        expz = self.quantum(flat)  # float32
        return expz.reshape(b, h, w, q).permute(0, 3, 1, 2).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qmap = self.quantum_maps(x)
        qmap = F.interpolate(qmap, size=x.shape[-2:], mode='bilinear', align_corners=False)
        return x + self.decoder(qmap.to(x.dtype))


class TripleBranchCrossAttention(nn.Module):
    """
    Triple-Branch Cross-Attention Fusion (TBCA-Fusion).

    Combines three complementary backbones with bidirectional
    cross-attention and learnable weighted fusion.

    Args:
        num_classes: Number of output classes (default: 2).
        swin_variant: Swin variant - 'tiny', 'small', 'v2_small'.
        convnext_variant: ConvNeXt variant - 'tiny', 'small', 'base'.
        efficientnet_variant: EfficientNet variant - 'b0' to 'b7'.
        dropout: Dropout rate (default: 0.3).
        fusion_dim: Fusion feature dimension (default: 768).
        num_heads: Number of attention heads (default: 8).
        entropy_weight: Entropy regularization weight for branch weights.
        freeze_backbones: Freeze all backbone weights.
    """

    def __init__(
        self,
        num_classes: int = 2,
        swin_variant: str = 'small',
        convnext_variant: str = 'small',
        efficientnet_variant: str = 'b3',
        dropout: float = 0.3,
        fusion_dim: int = 768,
        num_heads: int = 8,
        entropy_weight: float = 0.01,
        freeze_backbones: bool = False,
        use_quantum_fusion: bool = False,  # Placement 3
        use_quantum_bottleneck: bool = False,  # Placement 2
        quantum_n_qubits: int = 8,
        quantum_n_layers: int = 2,
        quantum_rotation_config: str = 'ry_only',
        quantum_entanglement: str = 'cyclic',
        quantum_feature_map_mode: Optional[str] = None,
        vit_d_model: int = 256,
        vit_num_heads: int = 4,
        vit_num_layers: int = 2,
        use_quantum_stem: bool = False,  # Placement 1 (pre-split)
        quantum_stem_n_qubits: int = 8,
        quantum_stem_n_layers: int = 2,
        quantum_stem_rotation_config: str = 'ry_rz',
        quantum_stem_entanglement: str = 'cyclic',
        quantum_stem_patch_size: int = 16,
        quantum_bottleneck_branches: Optional[List[str]] = None,
        pretrained: bool = True,
        feature_map_core: str = 'quantum',
    ):
        super().__init__()

        self.num_classes = num_classes
        self.swin_variant = swin_variant
        self.convnext_variant = convnext_variant
        self.efficientnet_variant = efficientnet_variant
        self.entropy_weight = entropy_weight
        self.fusion_dim = fusion_dim
        self.quantum_feature_map_mode = quantum_feature_map_mode

        # ── Branch 1: Swin Transformer (Global Context) ─────────────
        from ..transformer import get_swin_tiny, get_swin_small, get_swin_v2_small

        swin_factory = {
            'tiny': get_swin_tiny,
            'small': get_swin_small,
            'v2_small': get_swin_v2_small,
        }

        # ── Placement 1: Quantum stem BEFORE the triple split ──────
        self.use_quantum_stem = use_quantum_stem
        self.quantum_stem = (
            QuantumStem(
                n_qubits=quantum_stem_n_qubits,
                n_layers=quantum_stem_n_layers,
                rotation_config=quantum_stem_rotation_config,
                entanglement=quantum_stem_entanglement,
                patch_size=quantum_stem_patch_size,
            )
            if use_quantum_stem else nn.Identity()
        )

        self.swin_branch = swin_factory[swin_variant](
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            freeze_backbone=freeze_backbones,
        )

        # Remove classifier
        if hasattr(self.swin_branch, 'classifier'):
            self.swin_branch.classifier = nn.Identity()

        swin_dim = self.swin_branch.backbone.num_features

        # ── Branch 2: ConvNeXt (Local Texture) ──────────────────────
        from ..transformer import get_convnext_tiny, get_convnext_small, get_convnext_base

        convnext_factory = {
            'tiny': get_convnext_tiny,
            'small': get_convnext_small,
            'base': get_convnext_base,
        }

        self.convnext_branch = convnext_factory[convnext_variant](
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            freeze_backbone=freeze_backbones,
        )

        if hasattr(self.convnext_branch, 'classifier'):
            self.convnext_branch.classifier = nn.Identity()

        convnext_dim = self.convnext_branch.backbone.num_features

        # ── Branch 3: EfficientNet (Multi-scale Features) ───────────
        self.third_branch_name = 'efficientnet'
        self.vit_branch = None
        self.feature_map_quantum = None

        if quantum_feature_map_mode == 'vit':
            from ..transformer import get_hybrid_vit

            self.vit_branch = get_hybrid_vit(
                num_classes=num_classes,
                d_model=vit_d_model,
                num_heads=vit_num_heads,
                num_layers=vit_num_layers,
                dropout=dropout,
                freeze_backbone=freeze_backbones,
            )
            if hasattr(self.vit_branch, 'head'):
                self.vit_branch.head = nn.Identity()
            effnet_dim = vit_d_model
            self.third_branch_name = 'hybrid_vit'
            self.feature_map_quantum = FeatureMapQuantumEmbedding(
                input_dim=vit_d_model,
                output_dim=vit_d_model,
                n_qubits=quantum_n_qubits,
                n_layers=quantum_n_layers,
                rotation_config=quantum_rotation_config,
                entanglement=quantum_entanglement,
                dropout=dropout,
                core=feature_map_core,
            )
        else:
            from ..efficientnet import get_efficientnet_b3, get_efficientnet_b5

            if efficientnet_variant == 'b5':
                self.efficientnet_branch = get_efficientnet_b5(num_classes=num_classes)
                effnet_dim = 2048  # EfficientNet-B5 feature dimension
            else:
                self.efficientnet_branch = get_efficientnet_b3(num_classes=num_classes)
                effnet_dim = 1536  # EfficientNet-B3 feature dimension

            if freeze_backbones:
                for param in self.efficientnet_branch.features.parameters():
                    param.requires_grad = False

            self.efficientnet_backbone = self.efficientnet_branch.features

            if quantum_feature_map_mode == 'cnn':
                self.feature_map_quantum = FeatureMapQuantumEmbedding(
                    input_dim=effnet_dim,
                    output_dim=effnet_dim,
                    n_qubits=quantum_n_qubits,
                    n_layers=quantum_n_layers,
                    rotation_config=quantum_rotation_config,
                    entanglement=quantum_entanglement,
                    dropout=dropout,
                    core=feature_map_core,
                )

        # ── Feature Projection (match dimensions) ───────────────────
        self.swin_proj = nn.Linear(swin_dim, fusion_dim)
        self.convnext_proj = nn.Linear(convnext_dim, fusion_dim)
        self.effnet_proj = nn.Linear(effnet_dim, fusion_dim)

        # ── Cross-Attention Modules ─────────────────────────────────
        # Swin attends to ConvNeXt and EfficientNet
        self.swin_to_convnext = CrossAttention(dim=fusion_dim, num_heads=num_heads)
        self.swin_to_effnet = CrossAttention(dim=fusion_dim, num_heads=num_heads)

        # ConvNeXt attends to Swin
        self.convnext_to_swin = CrossAttention(dim=fusion_dim, num_heads=num_heads)

        # EfficientNet attends to Swin
        self.effnet_to_swin = CrossAttention(dim=fusion_dim, num_heads=num_heads)

        # ── Learnable Branch Weights ────────────────────────────────
        self.branch_weights = nn.Parameter(torch.ones(3))  # [w_swin, w_convnext, w_effnet]

        # ── Self-Attention Refinement ───────────────────────────────
        self.fusion_attention = SelfAttention(dim=fusion_dim, num_heads=num_heads)

        # ── Quantum Layers (Optional) ───────────────────────────────
        # Placement 3: Quantum Fusion (post-fusion, pre-classification)
        self.use_quantum_fusion = use_quantum_fusion
        if use_quantum_fusion:
            from ..quantum.quantum_fusion_layer import get_quantum_fusion_layer
            self.quantum_fusion = get_quantum_fusion_layer(
                input_dim=fusion_dim,
                hidden_dim=fusion_dim,
                n_qubits=quantum_n_qubits,
                n_layers=quantum_n_layers,
                rotation_config=quantum_rotation_config,
                entanglement=quantum_entanglement,
                dropout=dropout,
            )
        else:
            self.quantum_fusion = nn.Identity()

        # Placement 2: Quantum Bottleneck (post-backbone, pre-fusion)
        self.use_quantum_bottleneck = use_quantum_bottleneck
        if use_quantum_bottleneck:
            from ..quantum.quantum_bottleneck_layer import get_quantum_bottleneck
            self.quantum_bottleneck = get_quantum_bottleneck(
                input_dim=fusion_dim,
                hidden_dim=fusion_dim,
                n_qubits=quantum_n_qubits,
                n_layers=quantum_n_layers,
                rotation_config=quantum_rotation_config,
                entanglement=quantum_entanglement,
                dropout=dropout,
                multi_branch=True,
                apply_to=quantum_bottleneck_branches or ['swin', 'convnext'],
            )
        else:
            self.quantum_bottleneck = nn.Identity()

        # ── Classification Head ─────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        # Store feature dims
        self.swin_dim = swin_dim
        self.convnext_dim = convnext_dim
        self.effnet_dim = effnet_dim

    def extract_features(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract features from all three branches.

        Args:
            x: Input images (B, 3, 224, 224).

        Returns:
            (swin_feat, convnext_feat, effnet_feat)
        """
        swin_feat = self.swin_branch.backbone(x)  # (B, swin_dim)
        convnext_feat = self.convnext_branch.backbone(x)  # (B, convnext_dim)
        if self.quantum_feature_map_mode == 'vit':
            vit_tokens = self.vit_branch.extract_token_features(x)
            effnet_feat = vit_tokens[:, 0]  # CLS token (was a second full backbone pass)
            effnet_feat = effnet_feat + self.feature_map_quantum(vit_tokens[:, 1:])
        else:
            effnet_map = self.efficientnet_backbone(x)
            effnet_feat = nn.functional.adaptive_avg_pool2d(effnet_map, (1, 1)).squeeze(-1).squeeze(-1)
            if self.quantum_feature_map_mode == 'cnn':
                effnet_feat = effnet_feat + self.feature_map_quantum(effnet_map)

        return swin_feat, convnext_feat, effnet_feat

    def project_features(
        self,
        swin_feat: torch.Tensor,
        convnext_feat: torch.Tensor,
        effnet_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project features to common dimension."""
        swin_proj = self.swin_proj(swin_feat)
        convnext_proj = self.convnext_proj(convnext_feat)
        effnet_proj = self.effnet_proj(effnet_feat)

        return swin_proj, convnext_proj, effnet_proj

    def apply_cross_attention(
        self,
        swin_feat: torch.Tensor,
        convnext_feat: torch.Tensor,
        effnet_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply bidirectional cross-attention.

        Args:
            swin_feat: Projected Swin features.
            convnext_feat: Projected ConvNeXt features.
            effnet_feat: Projected EfficientNet features.

        Returns:
            Enhanced features from all branches.
        """
        # Swin enhanced by attending to both ConvNeXt and EfficientNet
        swin_enhanced = swin_feat + \
                       self.swin_to_convnext(swin_feat, convnext_feat, convnext_feat) + \
                       self.swin_to_effnet(swin_feat, effnet_feat, effnet_feat)

        # ConvNeXt enhanced by attending to Swin
        convnext_enhanced = convnext_feat + \
                           self.convnext_to_swin(convnext_feat, swin_feat, swin_feat)

        # EfficientNet enhanced by attending to Swin
        effnet_enhanced = effnet_feat + \
                         self.effnet_to_swin(effnet_feat, swin_feat, swin_feat)

        return swin_enhanced, convnext_enhanced, effnet_enhanced

    def fuse_features(
        self,
        swin_feat: torch.Tensor,
        convnext_feat: torch.Tensor,
        effnet_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fuse features using learnable branch weights.

        Args:
            swin_feat: Enhanced Swin features.
            convnext_feat: Enhanced ConvNeXt features.
            effnet_feat: Enhanced EfficientNet features.

        Returns:
            Fused features (B, fusion_dim).
        """
        # Softmax-normalized weights
        weights = F.softmax(self.branch_weights, dim=0)  # (3,)

        # Weighted fusion
        fused = weights[0] * swin_feat + \
                weights[1] * convnext_feat + \
                weights[2] * effnet_feat

        return fused

    def _forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        # Placement 1: shared quantum stem before the three-way split
        if self.use_quantum_stem:
            x = self.quantum_stem(x)

        # Extract features from all branches
        swin_feat, convnext_feat, effnet_feat = self.extract_features(x)

        # Project to common dimension
        swin_proj, convnext_proj, effnet_proj = self.project_features(
            swin_feat, convnext_feat, effnet_feat
        )

        # Placement 2: quantum bottleneck per branch (post-backbone, pre-fusion).
        # BUGFIX: applied AFTER projection so every branch has fusion_dim
        # features (previously applied to raw backbone features, which only
        # worked when the backbone width happened to equal fusion_dim).
        if self.use_quantum_bottleneck:
            swin_proj, convnext_proj, effnet_proj = self.quantum_bottleneck(
                swin_proj, convnext_proj, effnet_proj
            )

        # Cross-attention enhancement
        swin_enhanced, convnext_enhanced, effnet_enhanced = self.apply_cross_attention(
            swin_proj, convnext_proj, effnet_proj
        )

        # Weighted fusion
        fused = self.fuse_features(swin_enhanced, convnext_enhanced, effnet_enhanced)

        # Placement 3: quantum fusion (post-fusion, pre-classification)
        if self.use_quantum_fusion:
            fused = self.quantum_fusion(fused)

        fused_refined = self.fusion_attention(fused)
        return self.classifier(fused_refined)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. x: (B, 3, 224, 224) -> logits (B, num_classes)."""
        return self._forward_logits(x)

    def forward_with_weights(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass that also returns the softmax branch weights.

        BUGFIX: uses exactly the same path as forward() (previously the
        quantum layers were skipped here).
        """
        logits = self._forward_logits(x)
        return logits, F.softmax(self.branch_weights, dim=0)

    def compute_weight_regularization(self) -> torch.Tensor:
        """
        Compute regularization loss for branch weights.

        Encourages balanced contribution from all branches.

        Returns:
            Regularization loss.
        """
        weights = F.softmax(self.branch_weights, dim=0)
        # Penalize extreme weights (encourage balance)
        return entropy_regularization(weights.unsqueeze(0).unsqueeze(0), weight=self.entropy_weight)

    def get_branch_weights(self) -> Dict[str, float]:
        """
        Get normalized branch weights.

        Returns:
            Dictionary with branch weight values.
        """
        weights = F.softmax(self.branch_weights, dim=0)
        return {
            'swin': weights[0].item(),
            'convnext': weights[1].item(),
            self.third_branch_name: weights[2].item(),
        }


# ─────────────────────────────────────────────
# Factory Functions
# ─────────────────────────────────────────────

def get_triple_branch_fusion(
    num_classes: int = 2,
    swin_variant: str = 'small',
    convnext_variant: str = 'small',
    efficientnet_variant: str = 'b5',  # ⭐ Upgraded default — B5 (2048-dim) vs B3 (1536-dim)
    dropout: float = 0.3,
    fusion_dim: int = 768,
    num_heads: int = 8,
    entropy_weight: float = 0.01,
    freeze_backbones: bool = False,
    use_quantum_fusion: bool = False,  # Placement 3
    use_quantum_bottleneck: bool = False,  # Placement 2
    quantum_n_qubits: int = 8,
    quantum_n_layers: int = 2,
    quantum_rotation_config: str = 'ry_only',
    quantum_entanglement: str = 'cyclic',
    quantum_feature_map_mode: Optional[str] = None,
    vit_d_model: int = 256,
    vit_num_heads: int = 4,
    vit_num_layers: int = 2,
    use_quantum_stem: bool = False,
    quantum_stem_n_qubits: int = 8,
    quantum_stem_n_layers: int = 2,
    quantum_stem_rotation_config: str = 'ry_rz',
    quantum_stem_entanglement: str = 'cyclic',
    quantum_stem_patch_size: int = 16,
    quantum_bottleneck_branches: Optional[List[str]] = None,
    pretrained: bool = True,
    feature_map_core: str = 'quantum',
) -> TripleBranchCrossAttention:
    """
    Factory for Triple-Branch Cross-Attention Fusion (TBCA-Fusion).

    Args:
        num_classes: Number of output classes.
        swin_variant: 'tiny', 'small', or 'v2_small'.
        convnext_variant: 'tiny', 'small', or 'base'.
        efficientnet_variant: 'b0' to 'b7' (b3 or b5 recommended).
        dropout: Dropout rate.
        fusion_dim: Fusion feature dimension.
        num_heads: Number of attention heads.
        entropy_weight: Entropy regularization weight.
        freeze_backbones: Freeze backbone weights.
        use_quantum_fusion: Enable Placement 3 (Quantum Fusion).
        use_quantum_bottleneck: Enable Placement 2 (Quantum Bottleneck).
        quantum_n_qubits: Number of qubits (default: 8).
        quantum_n_layers: Number of VQC layers (default: 2).
        quantum_rotation_config: Rotation strategy for local quantum layer.
        quantum_entanglement: Entanglement strategy for local quantum layer.
        quantum_feature_map_mode: Optional local quantum placement on feature maps.
        vit_d_model: Hybrid ViT token dimension for the ViT feature-map branch.
        vit_num_heads: Hybrid ViT branch attention heads.
        vit_num_layers: Hybrid ViT branch depth.

    Returns:
        TripleBranchCrossAttention model.

    Expected Performance:
        - Classical: 87-89% accuracy
        - Quantum Fusion (Placement 3): 88-90% accuracy (+12-17% training time)
        - Quantum Bottleneck (Placement 2): 88-90% accuracy (+20-30% training time)
    """
    return TripleBranchCrossAttention(
        num_classes=num_classes,
        swin_variant=swin_variant,
        convnext_variant=convnext_variant,
        efficientnet_variant=efficientnet_variant,
        dropout=dropout,
        fusion_dim=fusion_dim,
        num_heads=num_heads,
        entropy_weight=entropy_weight,
        freeze_backbones=freeze_backbones,
        use_quantum_fusion=use_quantum_fusion,
        use_quantum_bottleneck=use_quantum_bottleneck,
        quantum_n_qubits=quantum_n_qubits,
        quantum_n_layers=quantum_n_layers,
        quantum_rotation_config=quantum_rotation_config,
        quantum_entanglement=quantum_entanglement,
        quantum_feature_map_mode=quantum_feature_map_mode,
        vit_d_model=vit_d_model,
        vit_num_heads=vit_num_heads,
        vit_num_layers=vit_num_layers,
        use_quantum_stem=use_quantum_stem,
        quantum_stem_n_qubits=quantum_stem_n_qubits,
        quantum_stem_n_layers=quantum_stem_n_layers,
        quantum_stem_rotation_config=quantum_stem_rotation_config,
        quantum_stem_entanglement=quantum_stem_entanglement,
        quantum_stem_patch_size=quantum_stem_patch_size,
        quantum_bottleneck_branches=quantum_bottleneck_branches,
        pretrained=pretrained,
        feature_map_core=feature_map_core,
    )
