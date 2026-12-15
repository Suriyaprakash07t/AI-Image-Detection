from __future__ import annotations

import torch
import torch.nn as nn
from timm import create_model


class ResNet50CIFAKE(nn.Module):
    """ImageNet-pretrained ResNet50 adapted for CIFAKE binary classification."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True, in_chans: int = 3):
        super().__init__()
        self.model = create_model(
            "resnet50",
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=in_chans,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
