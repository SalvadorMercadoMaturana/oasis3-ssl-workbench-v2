"""3D ConvNeXt (``convnext_tiny_3d``, ``convnext_small_3d``): the encoder of every campaign.

torchvision's 2D ConvNeXt inflated to 3D (``inflate3d``: each 2D kernel repeated along
depth and rescaled, so a volume constant along depth reproduces the 2D features). Stem
stride 4, four stages, global average pool -> 768 features.

Weights (``pretrained``): ``False`` = random; ``True`` = torchvision ImageNet-1k;
``"in22k"`` / ``"in22k_ft_in1k"`` = the ImageNet-22k checkpoints of the original ConvNeXt
release (``convnext_weights``), inflated the same way.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import nn
from torchvision import models

from t5_ssl.models.backbones.base import BaseBackbone
from t5_ssl.models.backbones.convnext_weights import RELEASE_WEIGHTS, load_release_features
from t5_ssl.models.backbones.inflate3d import inflate_conv, inflate_module


class ConvNeXt3DBackbone(BaseBackbone):
    """ConvNeXt feature extractor for (B, C, D, H, W) volumes (stem stride 4)."""

    _DIMS: ClassVar[dict[str, int]] = {"convnext_tiny": 768, "convnext_small": 768}

    def __init__(
        self, variant: str = "convnext_tiny", in_channels: int = 1, pretrained: bool | str = False
    ) -> None:
        super().__init__()
        variant = variant.lower().removesuffix("_3d")
        if variant not in self._DIMS:
            raise ValueError(
                f"Unknown 3D ConvNeXt variant '{variant}'. "
                f"Choose from {[v + '_3d' for v in self._DIMS]}."
            )
        if isinstance(pretrained, str) and pretrained not in RELEASE_WEIGHTS:
            raise ValueError(
                f"ConvNeXt pretrained must be a bool or one of {RELEASE_WEIGHTS}, "
                f"got {pretrained!r}"
            )
        self.variant, self.in_channels, self._out_dim = variant, in_channels, self._DIMS[variant]
        self.weights = (
            pretrained if isinstance(pretrained, str) else ("in1k" if pretrained else None)
        )
        base = getattr(models, variant)(weights="DEFAULT" if self.weights == "in1k" else None)
        if self.weights in RELEASE_WEIGHTS:
            load_release_features(base.features, variant, self.weights)
        base.features[0][0] = inflate_conv(base.features[0][0], in_channels)
        inflate_module(base.features)
        self.features = base.features
        self.avgpool = nn.AdaptiveAvgPool3d(1)

    @property
    def out_dim(self) -> int:
        """Return the output feature embedding dimension."""
        return self._out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, C, D, H, W)`` volumes to ``(B, out_dim)`` embeddings."""
        return torch.flatten(self.avgpool(self.features(x)), 1)
