"""Augmentations of the 3D cube pipeline: SSL views, probe input and their builders.

Input: one cached cube pair ``(C, E, E, E)`` (``t5_ssl.data.cubes``: channels
``[left, right mirrored]`` per region, ``E = round(1.2 * size)``, values in [0, 1]).

Training views (:class:`ROIView3DTransform`, two per sample plus optional DINOv2 local
crops), each built in this order:

1. TorchIO acquisition artifacts on the whole cached cube (``t5_ssl.data.torchio_artifacts``);
2. a random (or centered) sub-cube of ``side_range`` x E voxels, resized to ``size``;
3. left-right flip of the head = hemisphere channel swap (:func:`swap_hemispheres`),
   optional anterior-posterior flip;
4. random rotation about the three axes (``degrees``; ``rotation_padding`` fills corners);
5. photometry: Gaussian blur, intensity scale, Gaussian noise, clamp to [0, 1].

Recipes with ``tio_gpu_elastic`` defer the crop (``defer_crop``): the loader returns whole
cubes and the SSL module deforms them on the GPU and crops the center
(:func:`finish_deferred_views`, ``t5_ssl.data.gpu_augment``).

Evaluation: :class:`ROIEval3D` = the central ``size`` cube, unaugmented (probe input);
:class:`ROIEvalViews3D` = that cube and its left-right flip (fixed SSL validation pair).

The recipe fields come from ``augmentation`` in the config (``t5_ssl.recipes.AUG_RECIPES``);
:func:`build_roi3d_transforms` reads them.
"""

from __future__ import annotations

import math
import random
from typing import Any

import torch
import torch.nn.functional as F

from t5_ssl.data.torchio_artifacts import build_torchio_transform


def swap_hemispheres(view: torch.Tensor) -> torch.Tensor:
    """Anatomical left-right flip: swap the [left, right mirrored] channels of every pair.

    One sample ``(C, D, H, W)``; on a batch the reshape would pair samples instead.
    """
    if view.ndim != 4 or view.shape[0] % 2:
        raise ValueError(
            f"swap_hemispheres expects one (C, D, H, W) sample with "
            f"[left, right] channel pairs, got shape {tuple(view.shape)}"
        )
    return view.reshape(-1, 2, *view.shape[1:]).flip(1).reshape(view.shape)


def _rotation_matrix(degrees: float) -> torch.Tensor:
    angles = [math.radians(random.uniform(-degrees, degrees)) for _ in range(3)]
    rx, ry, rz = angles
    x = torch.tensor(
        [[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]]
    )
    y = torch.tensor(
        [[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]]
    )
    z = torch.tensor(
        [[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]]
    )
    return (z @ y @ x).float()


def _gaussian_blur3d(view: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = 2  # kernel 5, as the 2D pipeline
    grid = torch.arange(-radius, radius + 1, dtype=view.dtype)
    kernel = torch.exp(-(grid**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    out = view.unsqueeze(1)  # (C, 1, D, H, W): blur every channel independently
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = len(kernel)
        padding = [0, 0, 0]
        padding[dim] = radius
        out = F.conv3d(out, kernel.view(shape), padding=tuple(padding))
    return out.squeeze(1)


def center_crop(cube: torch.Tensor, size: int) -> torch.Tensor:
    margin = (cube.shape[-1] - size) // 2
    return cube[:, margin : margin + size, margin : margin + size, margin : margin + size]


class ROIView3DTransform:
    """Two SSL views of a cached ``(2, E, E, E)`` hippocampal pair.

    Mirrors ``SSLViewTransform``: TorchIO artifacts on the full cached cube,
    then a random sub-cube resized to ``size``, flips, rotation about the three
    axes, blur, intensity scale and Gaussian noise.

    ``rotation_padding`` is ``grid_sample``'s ``padding_mode`` for the voxels
    the rotation brings in from outside the view. ``"zeros"`` (the default and
    every campaign up to 2026-10-01) fills the corners with black wedges whose
    shape depends only on the angles; BYOL's trained encoder collapsed onto
    that subject-independent cue (campaign_ssl3d_v2/byol_sensitivity.json).
    ``"border"`` repeats the edge voxels and ``"reflection"`` mirrors them.
    ``centered_crop`` takes the sub-cube at the center instead of a random offset
    (no translation): with a side of ``size`` it is exactly the evaluation cube.
    """

    def __init__(
        self,
        size: int = 32,
        side_range: tuple[float, float] = (0.84, 1.0),
        lr_swap_p: float = 0.5,
        ap_flip_p: float = 0.0,
        degrees: float = 10.0,
        blur_p: float = 0.0,
        blur_sigma: tuple[float, float] = (0.1, 1.5),
        noise_std: float = 0.0,
        intensity_scale: tuple[float, float] = (1.0, 1.0),
        torchio_transforms: list[dict] | None = None,
        n_local_crops: int = 0,
        local_size: int = 16,
        local_side_range: tuple[float, float] = (0.4, 0.6),
        rotation_padding: str = "zeros",
        centered_crop: bool = False,
        defer_crop: bool = False,
    ) -> None:
        if rotation_padding not in ("zeros", "border", "reflection"):
            raise ValueError("rotation_padding must be 'zeros', 'border' or 'reflection'")
        self.size, self.side_range = size, side_range
        self.rotation_padding = rotation_padding
        self.centered_crop = centered_crop
        # DINOv2 multi-crop: extra smaller views, like DINOv2ViewTransform in 2D.
        self.n_local_crops, self.local_size = n_local_crops, local_size
        self.local_side_range = local_side_range
        self.lr_swap_p, self.ap_flip_p, self.degrees = lr_swap_p, ap_flip_p, degrees
        self.blur_p, self.blur_sigma = blur_p, blur_sigma
        self.noise_std, self.intensity_scale = noise_std, intensity_scale
        self.torchio_transform = build_torchio_transform(torchio_transforms, spatial_dims=3)
        # defer_crop: return the whole cached cube (flips only); a GPU deformation of the
        # cube and the central crop follow (finish_deferred_views). Valid only for views
        # that are the evaluation cube itself: centered, eval side, no rotation/photometry.
        self.defer_crop = defer_crop
        if defer_crop and not (
            centered_crop
            and degrees == 0
            and torchio_transforms is None
            and blur_p == 0
            and noise_std == 0
            and n_local_crops == 0
            and tuple(intensity_scale) == (1.0, 1.0)
        ):
            raise ValueError(
                "defer_crop needs centered evaluation-cube views without "
                "rotation, TorchIO, photometric changes or local crops"
            )

    def _make_view(
        self,
        cube: torch.Tensor,
        size: int | None = None,
        side_range: tuple[float, float] | None = None,
    ) -> torch.Tensor:
        size, side_range = size or self.size, side_range or self.side_range
        if self.defer_crop:
            if random.random() < self.lr_swap_p:
                cube = swap_hemispheres(cube)
            return cube.flip(2) if random.random() < self.ap_flip_p else cube
        if self.torchio_transform is not None:
            cube = self.torchio_transform(cube)
        extract = cube.shape[-1]
        side = random.randint(round(side_range[0] * extract), round(side_range[1] * extract))
        o = (
            [(extract - side) // 2] * 3
            if self.centered_crop
            else [random.randint(0, extract - side) for _ in range(3)]
        )
        view = cube[:, o[0] : o[0] + side, o[1] : o[1] + side, o[2] : o[2] + side]
        view = F.interpolate(view[None], size=(size,) * 3, mode="trilinear", align_corners=False)[
            0
        ]
        if random.random() < self.lr_swap_p:  # anatomical left-right flip of the head
            view = swap_hemispheres(view)
        if random.random() < self.ap_flip_p:
            view = view.flip(2)
        if self.degrees > 0:
            theta = torch.zeros(1, 3, 4)
            theta[0, :, :3] = _rotation_matrix(self.degrees)
            grid = F.affine_grid(theta, [1, *view.shape], align_corners=False)
            view = F.grid_sample(
                view[None],
                grid,
                mode="bilinear",
                padding_mode=self.rotation_padding,
                align_corners=False,
            )[0]
        return self._photometric(view)

    def photometric_only(self, cube: torch.Tensor) -> torch.Tensor:
        """TorchIO artifacts and intensity changes on the central cube, no geometry."""
        if self.torchio_transform is not None:
            cube = self.torchio_transform(cube)
        return self._photometric(center_crop(cube, self.size))

    def _photometric(self, view: torch.Tensor) -> torch.Tensor:
        if random.random() < self.blur_p:
            view = _gaussian_blur3d(view, random.uniform(*self.blur_sigma))
        view = view * random.uniform(*self.intensity_scale)
        if self.noise_std > 0:
            view = view + torch.randn_like(view) * self.noise_std
        return view.clamp_(0.0, 1.0)

    def __call__(self, cube: torch.Tensor) -> tuple[torch.Tensor, ...]:
        locals_ = tuple(
            self._make_view(cube, self.local_size, self.local_side_range)
            for _ in range(self.n_local_crops)
        )
        return self._make_view(cube), self._make_view(cube), *locals_


class ROIEval3D:
    """The central ``size`` cube, unaugmented (probe input)."""

    def __init__(self, size: int = 32) -> None:
        self.size = size

    def __call__(self, cube: torch.Tensor) -> torch.Tensor:
        return center_crop(cube, self.size).clamp(0.0, 1.0)


def probe_transform(cfg: Any) -> Any:
    """Return the probe input of a run: the central ROI cube, or the brain planes (brain2d)."""
    if str(cfg.data.get("source", "")) == "brain2d":
        from t5_ssl.data.brain2d import TriPlaneEval

        return TriPlaneEval(int(cfg.data.roi_size), float(cfg.data.get("min_tissue", 0.15)))
    return ROIEval3D(int(cfg.data.roi_size))


class ROIEvalViews3D(ROIEval3D):
    """Fixed validation pair for the SSL loss: the cube and its left-right flip."""

    def __call__(self, cube: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        first = super().__call__(cube)
        return first, swap_hemispheres(first)


def finish_deferred_views(
    views: torch.Tensor, spec: dict, size: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """TorchIO elastic deformation of whole cubes ``(B, C, E, E, E)``, central crop, clamp.

    ``generator`` (on the views' device) fixes the deformation, e.g. for validation views.
    """
    from t5_ssl.data.gpu_augment import tio_elastic_deform

    deformed = tio_elastic_deform(views, **spec, generator=generator)
    margin = (views.shape[-1] - size) // 2
    crop = deformed[:, :, margin : margin + size, margin : margin + size, margin : margin + size]
    return crop.clamp(0.0, 1.0)


class FinishedViews:
    """Deferred views finished per sample (CPU analyses: identity, collapse, supervised)."""

    def __init__(self, transform: ROIView3DTransform, spec: dict, size: int) -> None:
        self.transform, self.spec, self.size = transform, spec, size

    def _finish(self, view: torch.Tensor) -> torch.Tensor:
        return finish_deferred_views(view[None], self.spec, self.size)[0]

    def _make_view(self, cube: torch.Tensor) -> torch.Tensor:
        return self._finish(self.transform._make_view(cube))

    def __call__(self, cube: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(self._finish(view) for view in self.transform(cube))


def analysis_views(cfg: Any) -> Any:
    """Return the run's own training views as finished samples (deferred GPU recipes too)."""
    train = build_roi3d_transforms(cfg)[0]
    spec = cfg.augmentation.get("tio_gpu_elastic")
    if spec:
        from omegaconf import OmegaConf

        return FinishedViews(
            train, dict(OmegaConf.to_container(spec, resolve=True)), int(cfg.data.roi_size)
        )
    return train


def build_roi3d_transforms(cfg: Any) -> tuple[ROIView3DTransform, ROIEvalViews3D]:
    aug, size = cfg.augmentation, int(cfg.data.roi_size)
    from omegaconf import OmegaConf

    train = ROIView3DTransform(
        size=size,
        side_range=tuple(aug.get("side_range", (0.84, 1.0))),
        lr_swap_p=aug.get("lr_swap_p", 0.5),
        ap_flip_p=aug.get("ap_flip_p", 0.0),
        degrees=aug.get("affine_degrees", 10.0),
        blur_p=aug.get("blur_p", 0.0),
        blur_sigma=tuple(aug.get("blur_sigma", (0.1, 1.5))),
        noise_std=aug.get("noise_std", 0.0),
        intensity_scale=tuple(aug.get("intensity_scale", (1.0, 1.0))),
        torchio_transforms=(
            OmegaConf.to_container(aug.torchio, resolve=True) if aug.get("torchio") else None
        ),
        n_local_crops=aug.get("n_local_crops", 0),
        local_size=aug.get("local_size", 16),
        local_side_range=tuple(aug.get("local_side_range", (0.4, 0.6))),
        rotation_padding=str(aug.get("rotation_padding", "zeros")),
        centered_crop=bool(aug.get("centered_crop", False)),
        defer_crop=bool(aug.get("tio_gpu_elastic")),
    )
    return train, ROIEvalViews3D(size)
