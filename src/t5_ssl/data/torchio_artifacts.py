"""Acquisition artifacts with TorchIO (bias field, motion, ghosting, spike, noise, elastic).

A recipe lists TorchIO transforms as specs, e.g. ``{"name": "RandomMotion", "p": 0.5}`` or
``{"name": "OneOf", "transforms": [...], "p": 0.7}`` (``t5_ssl.recipes.AUG_RECIPES``,
``augmentation.torchio`` in the configs). :func:`build_torchio_transform` turns the list
into one callable; the 3D views apply it to the whole cached cube before cropping
(``t5_ssl.data.views3d``), the 2D views to the whole slice (``t5_ssl.data.views2d``).

``RandomBiasField`` is swapped for a bit-identical separable version (~6x faster) when the
installed TorchIO gives exactly the same field.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch


def _tupleize(value: Any) -> Any:
    """TorchIO parses ranges from tuples; Hydra hands them over as lists."""
    if isinstance(value, list | tuple):
        return tuple(_tupleize(item) for item in value)
    return value


def build_torchio_transform(
    specs: Sequence[dict[str, Any]] | None, spatial_dims: int = 2
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Compose TorchIO transforms from specs like ``{"name": "RandomMotion", "p": 0.5}``.

    ``{"name": "OneOf", "transforms": [...], "p": ...}`` picks one child per call.
    Returns a callable on (C, H, W) slices, which TorchIO sees as 2D (C, H, W, 1)
    images with 1 mm spacing, so mm parameters are pixels of the source slice;
    with ``spatial_dims=3`` it takes (C, D, H, W) volumes as they are.
    """
    if not specs:
        return None
    import torchio as tio

    _patch_bias_field()

    def build(spec: dict[str, Any]) -> Any:
        kwargs = dict(spec)
        name = kwargs.pop("name")
        if name == "OneOf":
            return tio.OneOf(
                [build(child) for child in kwargs.pop("transforms")],
                **{k: _tupleize(v) for k, v in kwargs.items()},
            )
        return getattr(tio, name)(**{k: _tupleize(v) for k, v in kwargs.items()})

    return _TorchIOApply(tio.Compose([build(spec) for spec in specs]), spatial_dims)


def _separable_bias_field(data: Any, order: int, coefficients: Sequence[float]) -> Any:
    """``torchio`` 1.2 ``BiasField.generate_bias_field``, bit-identical and ~6x faster.

    The polynomial field is a sum of products of 1-D powers, so each term is formed from
    the three axis ranges by broadcasting instead of from three full meshgrids, with the
    same float64 operations in the same order ((c * x^i) * y^j) * z^k, summed in the same
    term order (torchio's meshgrid 'xy' + transpose(1, 0, 2) is this axis order). Checked
    equal to the original with ``np.array_equal`` on 48^3, 32^3, 58^3 and odd shapes, and
    the full geo_photo views identical (2026-12-02); 8-channel 48^3 views 184 -> 115 ms CPU.
    """
    import numpy as np

    shape = np.array(data.shape[1:])  # first axis is channels
    ranges = [np.arange(-n, n) + 0.5 for n in shape / 2]
    x, y, z = (r / r.max() if r.max() > 0 else r for r in ranges)
    field = np.zeros(tuple(shape))
    i = 0
    for x_order in range(order + 1):
        for y_order in range(order + 1 - x_order):
            for z_order in range(order + 1 - (x_order + y_order)):
                field += (
                    (coefficients[i] * x[:, None, None] ** x_order) * y[None, :, None] ** y_order
                ) * z[None, None, :] ** z_order
                i += 1
    return np.exp(field).astype(np.float32)


def _patch_bias_field() -> None:
    """Swap in ``_separable_bias_field`` (idempotent; also run in spawned workers).

    torchio is not pinned (cloud/setup.sh): the swap happens only when the installed
    ``generate_bias_field`` gives exactly the same field on small odd and even shapes.
    """
    import numpy as np
    from torchio.transforms.augmentation.intensity.random_bias_field import BiasField

    original = BiasField.__dict__["generate_bias_field"].__func__
    if original is _separable_bias_field or getattr(original, "_differs", False):
        return
    rng = np.random.default_rng(0)
    same = True
    for shape, order in (((1, 6, 5, 4), 2), ((2, 8, 8, 8), 3), ((1, 7, 4, 9), 1)):
        data = torch.zeros(shape)
        coefficients = rng.uniform(-0.5, 0.5, 20).tolist()
        same = same and np.array_equal(
            original(data, order, coefficients), _separable_bias_field(data, order, coefficients)
        )
    if same:
        BiasField.generate_bias_field = staticmethod(_separable_bias_field)
    else:
        original._differs = True


class _TorchIOApply:
    """Picklable wrapper (DataLoader workers started with spawn pickle the transform)."""

    def __init__(self, compose: Any, spatial_dims: int) -> None:
        self.compose, self.spatial_dims = compose, spatial_dims

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        _patch_bias_field()

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if self.spatial_dims == 3:
            return self.compose(image)
        return self.compose(image.unsqueeze(-1)).squeeze(-1)
