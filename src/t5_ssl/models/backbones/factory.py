"""``model.backbone`` of a composed config -> the encoder module (step 4 of t5_ssl.train).

``build_encoder``: the network, by ``model.backbone.variant``. ``ENCODERS`` is checked in
order and the first family whose rule matches builds it:

| variant | module | ``pretrained`` |
|---|---|---|
| ``medicalnet<depth>`` | ``medicalnet`` (MedicalNet 3D ResNets) | ``medicalnet`` |
| ``brainsfcn[_c4]``, ``brainsimclr18`` | ``brain_mri`` (SFCN brain age, 3D-Neuro-SimCLR) | ``brainmri`` |
| ``vit_small_3d`` | ``vit3d`` | ``deit_small_in1k`` / ``dinov2_vits14`` |
| ``convnext_*_3d`` | ``convnext3d`` (2D weights inflated, ``inflate3d``) | ``true`` = ImageNet-1k, ``in22k``, ``in22k_ft_in1k`` |
| ``resnet*_3d`` | ``resnet3d`` (2D weights inflated) | ``true`` = ImageNet-1k |
| ``vit_small`` | 2D ``vit`` | none |
| ``resnet*``, ``convnext_*`` | 2D ``resnet`` / ``convnext`` | ``true`` = ImageNet-1k |

To add an encoder: write its module (a ``BaseBackbone`` with ``out_dim``), add a builder
function below and one row to ``ENCODERS``.

``build_backbone``: that encoder, inside a wrapper when the config says how the input
reaches it (2026-11-22):

- ``model.backbone.ingest``: ``ingest.IngestBackbone`` (normalization, hemispheres as
  separate passes, resampling, 2D slices of the ROI cube);
- ``model.backbone.triplane``: ``triplane.TriPlaneBackbone`` (the whole-brain axial,
  coronal and sagittal planes of ``data.source=brain2d``).

Without either, the plain encoder. ``t5_ssl.recipes.BACKBONES`` names these settings
(``--backbone`` of train.py); ``t5_ssl.train`` re-exports ``build_backbone``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from t5_ssl.models.backbones.convnext import ConvNeXtBackbone
from t5_ssl.models.backbones.resnet import ResNetBackbone
from t5_ssl.models.backbones.vit import ViTBackbone
from t5_ssl.utils.logging import get_logger

logger = get_logger(__name__)
# Encoders with native 3D weights (no inflation): never 2D slice encoders.
NATIVE_3D = ("medicalnet", "brainsfcn", "brainsimclr")

Option = Callable[..., Any]  # cfg.model.backbone.get


def build_backbone(cfg: DictConfig) -> nn.Module:
    """Build the encoder of ``model.backbone``, inside its ingestion wrapper if it has one."""
    if cfg.model.backbone.get("triplane"):
        backbone = _triplane_backbone(cfg)
    elif cfg.model.backbone.get("ingest"):
        backbone = _ingest_backbone(cfg)
    else:
        return build_encoder(cfg)
    logger.info("Ingestion: %r", backbone)
    return backbone


def _settings(node: Any) -> dict[str, Any]:
    return dict(OmegaConf.to_container(node, resolve=True))


def _triplane_backbone(cfg: DictConfig) -> nn.Module:
    """Put a 2D encoder on the brain planes; each plane is repeated on its 3 RGB inputs."""
    from t5_ssl.models.backbones.triplane import TriPlaneBackbone

    encoder = build_encoder(cfg, in_channels=3).to(memory_format=torch.channels_last)
    return TriPlaneBackbone(
        encoder,
        planes=int(cfg.model.backbone.get("in_channels", 3)),
        **_settings(cfg.model.backbone.triplane),
    )


def _ingest_backbone(cfg: DictConfig) -> nn.Module:
    """Put the encoder behind the ingestion settings of ``model.backbone.ingest``."""
    from t5_ssl.models.backbones.ingest import IngestBackbone, encoder_in_channels

    spec = _settings(cfg.model.backbone.ingest)
    spec.pop("in_channels", None)
    if "axes" in spec:
        spec["axes"] = tuple(spec["axes"])
    in_channels = int(cfg.model.backbone.get("in_channels", 1))
    variant = str(cfg.model.backbone.get("variant", "convnext_tiny"))
    two_d = not (variant.endswith("_3d") or variant.startswith(NATIVE_3D))
    encoder = build_encoder(cfg, in_channels=encoder_in_channels(spec, in_channels, two_d))
    if two_d:
        encoder = encoder.to(memory_format=torch.channels_last)
    return IngestBackbone(encoder, in_channels, two_d=two_d, **spec)


# ---------------------------------------------------------------- encoder families
def _medicalnet(variant: str, in_channels: int, option: Option) -> nn.Module:
    from t5_ssl.models.backbones.medicalnet import MedicalNetBackbone

    depth = int(variant.removeprefix("medicalnet").removeprefix("_") or 18)
    return MedicalNetBackbone(
        depth=depth,
        in_channels=in_channels,
        pretrained=option("pretrained", False) in (True, "medicalnet"),
    )


def _sfcn(variant: str, in_channels: int, option: Option) -> nn.Module:
    from t5_ssl.models.backbones.brain_mri import SFCNBackbone

    return SFCNBackbone(
        in_channels=in_channels,
        pretrained=option("pretrained", False) in (True, "brainmri"),
        blocks=5 if variant.endswith("_c4") else 6,
        checkpoint=int(option("checkpoint", 0) or 0),
    )


def _brain_simclr(variant: str, in_channels: int, option: Option) -> nn.Module:
    from t5_ssl.models.backbones.brain_mri import SimCLRBrainBackbone

    return SimCLRBrainBackbone(
        in_channels=in_channels,
        pretrained=option("pretrained", False) in (True, "brainmri"),
        checkpoint=int(option("checkpoint", 0) or 0),
    )


def _vit_3d(variant: str, in_channels: int, option: Option) -> nn.Module:
    from t5_ssl.models.backbones.vit3d import ViT3DBackbone

    return ViT3DBackbone(
        in_channels=in_channels,
        image_size=option("image_size", 32),
        patch_size=option("patch_size", 8),
        embed_dim=option("embed_dim", 384),
        depth=option("depth", 12),
        num_heads=option("num_heads", 6),
        mlp_ratio=option("mlp_ratio", 4.0),
        pool=option("pool", "cls"),
        pretrained=option("pretrained", False) or None,
        drop_path=option("drop_path", 0.0),
        layer_scale=option("layer_scale", None),
    )


def _convnext_3d(variant: str, in_channels: int, option: Option) -> nn.Module:
    from t5_ssl.models.backbones.convnext3d import ConvNeXt3DBackbone

    return ConvNeXt3DBackbone(
        variant=variant, in_channels=in_channels, pretrained=option("pretrained", False)
    )


def _resnet_3d(variant: str, in_channels: int, option: Option) -> nn.Module:
    from t5_ssl.models.backbones.resnet3d import ResNet3DBackbone

    return ResNet3DBackbone(
        variant=variant, in_channels=in_channels, pretrained=option("pretrained", False)
    )


def _vit_2d(variant: str, in_channels: int, option: Option) -> nn.Module:
    return ViTBackbone(
        in_channels=in_channels,
        image_size=option("image_size", 64),
        patch_size=option("patch_size", 8),
        embed_dim=option("embed_dim", 192),
        depth=option("depth", 4),
        num_heads=option("num_heads", 3),
        pool=option("pool", "cls"),
    )


def _resnet_2d(variant: str, in_channels: int, option: Option) -> nn.Module:
    return ResNetBackbone(
        variant=variant, in_channels=in_channels, pretrained=option("pretrained", False)
    )


def _convnext_2d(variant: str, in_channels: int, option: Option) -> nn.Module:
    return ConvNeXtBackbone(
        variant=variant, in_channels=in_channels, pretrained=option("pretrained", False)
    )


# (rule on the variant name, builder): the first matching rule wins.
ENCODERS: list[tuple[Callable[[str], bool], Callable[[str, int, Option], nn.Module]]] = [
    (lambda v: v.startswith("medicalnet"), _medicalnet),
    (lambda v: v.startswith("brainsfcn"), _sfcn),
    (lambda v: v == "brainsimclr18", _brain_simclr),
    (lambda v: v == "vit_small_3d", _vit_3d),
    (lambda v: v.endswith("_3d") and v.startswith("convnext"), _convnext_3d),
    (lambda v: v.endswith("_3d"), _resnet_3d),
    (lambda v: v == "vit_small", _vit_2d),
    (lambda v: v.startswith("resnet"), _resnet_2d),
    (lambda v: True, _convnext_2d),
]


def build_encoder(cfg: DictConfig, in_channels: int | None = None) -> nn.Module:
    """Build the network of ``model.backbone`` (``in_channels`` overrides its input channels)."""
    option = cfg.model.backbone.get
    variant = str(option("variant", "convnext_tiny"))
    if in_channels is None:
        in_channels = option("in_channels", 1)
    logger.info("Initializing backbone: %s (in_channels=%d)", variant, in_channels)
    builder = next(build for matches, build in ENCODERS if matches(variant))
    return builder(variant, in_channels, option)
