from __future__ import annotations

import torch
import torch.nn as nn
from timm import create_model


class EfficientNetB0CIFAKE(nn.Module):
    """EfficientNet-B0 adapted for CIFAKE's compact input resolution."""

    def __init__(self, num_classes: int = 2, pretrained: bool = False, in_chans: int = 3):
        super().__init__()
        self.model = create_model(
            "efficientnet_b0",
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=in_chans,
        )

        # The stem is adjusted for small 32x32 images to remain informative while preserving spatial detail.
        self.model.conv_stem = nn.Conv2d(
            in_channels=in_chans,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
