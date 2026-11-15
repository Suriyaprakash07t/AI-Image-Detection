from __future__ import annotations

import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer


class ViTCIFAKE(nn.Module):
    """A compact ViT implementation designed for CIFAKE's 32x32 RGB images."""

    def __init__(
        self,
        num_classes: int = 2,
        img_size: int = 32,
        patch_size: int = 4,
        emb_dim: int = 192,
        depth: int = 8,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        in_chans: int = 3,
    ):
        super().__init__()
        self.model = VisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,
            embed_dim=emb_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            global_pool="token",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
