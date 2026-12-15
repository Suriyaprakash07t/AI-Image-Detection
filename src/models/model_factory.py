from __future__ import annotations

import torch.nn as nn

from src.models.efficientnet_b0 import EfficientNetB0CIFAKE
from src.models.resnet50 import ResNet50CIFAKE
from src.models.vit import ViTCIFAKE


def build_model(
    model_name: str,
    num_classes: int = 2,
    pretrained: bool = True,
    in_chans: int = 3,
) -> nn.Module:
    """Build one of the supported pretrained CIFAKE model backbones."""
    model_name = model_name.lower()

    if model_name == "resnet50":
        return ResNet50CIFAKE(
            num_classes=num_classes, pretrained=pretrained, in_chans=in_chans
        )
    if model_name == "efficientnet_b0":
        return EfficientNetB0CIFAKE(
            num_classes=num_classes, pretrained=pretrained, in_chans=in_chans
        )
    if model_name in {"vit", "vit_cifake", "vision_transformer"}:
        return ViTCIFAKE(
            num_classes=num_classes, pretrained=pretrained, in_chans=in_chans
        )

    raise ValueError(
        f"Unsupported model '{model_name}'. Choose from: resnet50, efficientnet_b0, vit."
    )
