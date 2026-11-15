from __future__ import annotations

import torch
import torch.nn as nn
from timm import create_model


class ResNet50CIFAKE(nn.Module):
    """ResNet50 adapted for CIFAKE's 32x32 RGB images."""

    def __init__(self, num_classes: int = 2, pretrained: bool = False, in_chans: int = 3):
        super().__init__()
        self.model = create_model(
            "resnet50",
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=in_chans,
        )

        # CIFAKE images are small (32x32), so the early downsampling is adjusted to preserve fine detail.
        self.model.conv1 = nn.Conv2d(
            in_channels=in_chans,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.model.maxpool = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
