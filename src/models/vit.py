from __future__ import annotations

import torch
import torch.nn as nn
from timm import create_model


class ViTCIFAKE(nn.Module):
    """ImageNet-pretrained ViT-Small/16 (224x224) with a 2-class head."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True, in_chans: int = 3):
        super().__init__()
        self.model = create_model(
            "vit_small_patch16_224",
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=in_chans,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
