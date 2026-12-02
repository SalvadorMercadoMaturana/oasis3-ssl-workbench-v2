"""Intensity normalization: how raw MRI values become network inputs.

There are two stages, and this module holds the first one plus the shared constants:

1. **Cache time** (here, numpy only): :func:`normalize_volume` maps every whole-brain MNI
   volume of the LMDB to ``[0, 1]`` using its nonzero voxels (robust percentiles p1-p99,
   background kept at 0). Every cube cache (``t5_ssl.data.cubes``), 2D slice and deployed
   scan goes through it before anything else. ``BRAIN_THRESHOLD`` is the normalized
   intensity that counts as brain tissue (shared brain box, empty-slice checks).
2. **Encoder time** (torch, ``t5_ssl.models.backbones.ingest.IngestBackbone``): the
   ``model.backbone.ingest.norm`` setting - ``none`` (keep the [0, 1] values; every
   campaign default), ``imagenet`` (``IMAGENET_MEAN`` / ``IMAGENET_STD`` below), ``zscore``
   (per channel and sample) or ``mean`` (divide by the channel mean, as SFCN).

No torch import, so data scripts and the deploy can use it without the training stack.
"""

from __future__ import annotations

import numpy as np

BRAIN_THRESHOLD = 0.05  # normalized intensity that counts as brain tissue
# ImageNet statistics of the pretrained 2D weights (per RGB channel).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Map nonzero signed MRI intensities to [0, 1] by robust percentiles."""
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D MRI, got {volume.shape}")
    volume = np.asarray(volume, dtype=np.float32).copy()
    if not np.isfinite(volume).all():
        volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)
    foreground_mask = volume != 0
    foreground = volume[foreground_mask]
    if foreground.size:
        low, high = np.percentile(foreground, [1, 99])
        volume = np.clip((volume - low) / max(float(high - low), 1e-6), 0, 1)
        volume[~foreground_mask] = 0
    else:
        volume = np.zeros_like(volume)
    return volume.astype(np.float32, copy=False)
