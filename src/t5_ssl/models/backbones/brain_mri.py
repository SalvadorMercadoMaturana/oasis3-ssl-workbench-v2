"""3D encoders pretrained on brain MRI (2026-11-26): SFCN brain age and 3D-Neuro-SimCLR.

Native 3D weights learned on T1 brain MRI registered to MNI at 1 mm (feed the 2 mm cubes
with ``ingest.scale=2``), as alternatives to MedicalNet (``medicalnet``, CT/MRI
segmentation) and to the ImageNet weights inflated to 3D:

- ``brainsfcn``: SFCN of Peng et al. (Medical Image Analysis 2021), brain-age regression
  on ~13k UK Biobank T1 scans (``run_20190719_00_epoch_best_mae.p`` of
  github.com/ha-ha-ha-han/UKBiobank_deep_pretrain, MIT). Five 3^3 conv + BatchNorm +
  max-pool + ReLU blocks (32, 64, 128, 256, 256 channels) and a 1^3 conv block to 64
  channels; inputs were divided by their mean (``ingest.norm=mean``). The embedding is the
  global average of the last block (64) or, with ``brainsfcn_c4``, of block 4 (256). The
  brain-age classifier is dropped.
- ``brainsimclr18``: the ResNet-18 3D (MONAI layout: 7^3 stem with stride 1, max-pool,
  shortcut B with a biased 1^3 conv) of Kaczmarek et al. 2025, "3D-Neuro-SimCLR", SimCLR on
  44,958 T1 scans of 11 public datasets (``simclr_3d_brain_foundation.tar`` of
  github.com/emilykaczmarek/3D-Neuro-SimCLR release v1.0.0, MIT). Inputs were z-scored
  inside the brain mask (``ingest.norm=zscore``). Embedding = global average of layer4
  (512); the projector is dropped. Its stem keeps full resolution (a 64^3 cube gives
  64^3 x 64 activations), so ``checkpoint`` = N > 0 runs stem + layer1 in chunks of N
  volumes under activation checkpointing while training (recomputed chunk by chunk in the
  backward pass: the peak is one chunk's activations). BatchNorm then normalizes each chunk
  with its own statistics (ghost batches of N; the other methods' batches are 32 volumes
  per pass) and its running statistics see each chunk twice. SFCN takes the same option
  for its first two blocks. Without gradients both encoders run 16 volumes at a time.

Weights: ``model.backbone.pretrained=brainmri`` downloads the checkpoint into
``$TORCH_HOME/brain_mri`` (or reads ``$BRAIN_MRI_DIR``) and loads it with
``weights_only=True``. A multi-channel input shares the grey stem kernel.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import torch
import torch.utils.checkpoint
from torch import nn

from t5_ssl.models.backbones.base import BaseBackbone
from t5_ssl.models.backbones.medicalnet import BasicBlock

SFCN_URL = (
    "https://github.com/ha-ha-ha-han/UKBiobank_deep_pretrain/raw/master/brain_age/"
    "run_20190719_00_epoch_best_mae.p"
)
SIMCLR_URL = (
    "https://github.com/emilykaczmarek/3D-Neuro-SimCLR/releases/download/v1.0.0/"
    "simclr_3d_brain_foundation.tar"
)


def download(url: str) -> Path:
    folder = Path(
        os.environ.get("BRAIN_MRI_DIR")
        or Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "brain_mri"
    )
    path = folder / url.rsplit("/", 1)[1]
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".part{os.getpid()}")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def share_stem(state: dict[str, torch.Tensor], key: str, in_channels: int) -> None:
    """Grey stem kernel shared by every input channel (summed, then divided)."""
    stem = state[key]
    if stem.shape[1] != in_channels:
        state[key] = stem.sum(1, keepdim=True).repeat(1, in_channels, 1, 1, 1) / in_channels


def load_strict(module: nn.Module, state: dict[str, torch.Tensor], name: str) -> None:
    missing, unexpected = module.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"{name} checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}"
        )


EVAL_CHUNK = 16  # volumes per forward without gradients (64^3 stems: ~0.5 GB per volume)


def run_chunked(fn, x: torch.Tensor, train_chunk: int, training: bool) -> torch.Tensor:
    """``fn(x)`` on the full-resolution blocks without holding every volume's activations.

    Without gradients: chunks of ``EVAL_CHUNK`` volumes (identical output, BatchNorm in eval
    mode). Training with ``train_chunk`` > 0: chunks under activation checkpointing,
    recomputed one at a time in the backward pass (BatchNorm statistics per chunk). Else the
    whole batch at once.
    """
    if not torch.is_grad_enabled():
        return torch.cat([fn(part) for part in x.split(EVAL_CHUNK)])
    if training and train_chunk > 0:
        return torch.cat(
            [
                torch.utils.checkpoint.checkpoint(fn, part, use_reentrant=False)
                for part in x.split(train_chunk)
            ]
        )
    return fn(x)


class SFCNBackbone(BaseBackbone):
    """SFCN feature extractor (Peng et al. 2021) for ``(B, C, D, H, W)`` volumes."""

    CHANNELS = (32, 64, 128, 256, 256, 64)

    def __init__(
        self, in_channels: int = 1, pretrained: bool = False, blocks: int = 6, checkpoint: int = 0
    ) -> None:
        super().__init__()
        if blocks not in (5, 6):
            raise ValueError("SFCN embedding after block 5 (256) or 6 (64)")
        self.in_channels, self.blocks, self.checkpoint = in_channels, blocks, int(checkpoint)
        self.feature_extractor = nn.Sequential()
        previous = in_channels
        for i, width in enumerate(self.CHANNELS):
            if i < len(self.CHANNELS) - 1:
                layer = nn.Sequential(
                    nn.Conv3d(previous, width, 3, padding=1),
                    nn.BatchNorm3d(width),
                    nn.MaxPool3d(2, stride=2),
                    nn.ReLU(),
                )
            else:
                layer = nn.Sequential(
                    nn.Conv3d(previous, width, 1), nn.BatchNorm3d(width), nn.ReLU()
                )
            self.feature_extractor.add_module(f"conv_{i}", layer)
            previous = width
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        self._out_dim = self.CHANNELS[blocks - 1]
        if pretrained:
            self.load_pretrained()

    @property
    def out_dim(self) -> int:
        return self._out_dim

    def load_pretrained(self) -> None:
        state = torch.load(download(SFCN_URL), map_location="cpu", weights_only=True)
        state = {
            k.removeprefix("module."): v
            for k, v in state.items()
            if k.removeprefix("module.").startswith("feature_extractor.")
        }
        share_stem(state, "feature_extractor.conv_0.0.weight", self.in_channels)
        load_strict(self, state, "SFCN")

    def _stem(self, x: torch.Tensor) -> torch.Tensor:  # blocks 1-2: full and half resolution
        return self.feature_extractor.conv_1(self.feature_extractor.conv_0(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = run_chunked(self._stem, x, self.checkpoint, self.training)
        for layer in list(self.feature_extractor)[2 : self.blocks]:
            x = layer(x)
        return torch.flatten(self.avgpool(x), 1)


class SimCLRBrainBackbone(BaseBackbone):
    """ResNet-18 3D in MONAI's layout, the encoder of 3D-Neuro-SimCLR (Kaczmarek et al.)."""

    def __init__(
        self, in_channels: int = 1, pretrained: bool = False, checkpoint: int = 0
    ) -> None:
        super().__init__()
        self.in_channels, self.checkpoint = in_channels, int(checkpoint)
        self.inplanes = 64
        self.conv1 = nn.Conv3d(in_channels, 64, 7, stride=1, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(3, stride=2, padding=1)
        self.layer1 = self._layer(64, 2)
        self.layer2 = self._layer(128, 2, stride=2)
        self.layer3 = self._layer(256, 2, stride=2)
        self.layer4 = self._layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool3d(1)
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if pretrained:
            self.load_pretrained()

    def _layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv3d(self.inplanes, planes, 1, stride=stride), nn.BatchNorm3d(planes)
            )
        layers = [BasicBlock(self.inplanes, planes, stride, 1, downsample)]
        self.inplanes = planes
        layers += [BasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    @property
    def out_dim(self) -> int:
        return 512

    def load_pretrained(self) -> None:
        doc = torch.load(download(SIMCLR_URL), map_location="cpu", weights_only=True)
        state = doc.get("model_state_dict", doc)
        prefix = "module.encoder."
        state = {
            k.removeprefix(prefix): v
            for k, v in state.items()
            if k.startswith(prefix) and not k.startswith(prefix + "fc.")
        }
        share_stem(state, "conv1.weight", self.in_channels)
        load_strict(self, state, "3D-Neuro-SimCLR")

    def _stem(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer1(self.maxpool(self.relu(self.bn1(self.conv1(x)))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = run_chunked(self._stem, x, self.checkpoint, self.training)
        x = self.layer4(self.layer3(self.layer2(x)))
        return torch.flatten(self.avgpool(x), 1)
