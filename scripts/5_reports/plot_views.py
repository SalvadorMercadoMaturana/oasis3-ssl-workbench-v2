#!/usr/bin/env python
"""Explainer figure: the training views of each final recipe, from the real view code.

    python scripts/5_reports/plot_views.py [--session 0]

One cached session of ``data/roi3d/hippo_s32`` (the same one as plot_cube_inflation.py),
central sagittal slice of channel 1 (left hippocampus) of each 32^3 view:

- first column: the probe input (``ROIEval3D``, the clean central cube);
- one row per augmentation recipe of the final runs, four random views each, built by
  ``t5_ssl.data.views3d.ROIView3DTransform`` from ``t5_ssl.recipes.aug_spec`` exactly as
  ``build_roi3d_transforms`` does in training: ``geo`` (VICReg, rotation pretext),
  ``noise`` (BYOL), ``elastic`` (DINOv2; its ``elastic_tio_gpu`` computes the same TorchIO
  deformation on the GPU);
- last row: the rotation pretext on one ``geo`` view, four of its 24 cube rotations
  (``t5_ssl.models.pretext_module``); the network has to say which one was applied.

Writes ``campaign_ssl3d_runpod/figures/vistas_recetas.png``.
"""

from __future__ import annotations

import argparse
import json
import random

import numpy as np
import torch

from t5_ssl import reporting as base
from t5_ssl.data.views3d import ROIEval3D, ROIView3DTransform
from t5_ssl.models.pretext_module import _rotation_ops, apply_rotation
from t5_ssl.recipes import aug_spec

plt = base.plt
CACHE = base.ROOT / "data/roi3d/hippo_s32"
SIZE, VIEWS = 32, 4
RECIPES = (
    (
        "geo",
        "geo · VICReg y rotación",
        "recorte al azar de 32–35 vóx. (de 38) → 32, giro ±5°,\nintercambio izq./der. (p = 0,5)",
    ),
    ("noise", "noise · BYOL", "cubo central + ruido gaussiano (σ ≤ 0,22),\nintercambio izq./der."),
    (
        "elastic",
        "elastic · DINOv2",
        "deformación elástica (7³ puntos de control,\n≤ 2 mm), intercambio izq./der.",
    ),
)


def view_transform(recipe: str) -> ROIView3DTransform:
    """Return the training transform of a recipe, field by field as build_roi3d_transforms."""
    a = aug_spec(recipe, SIZE)
    return ROIView3DTransform(
        size=SIZE,
        side_range=tuple(a["side_range"]),
        lr_swap_p=a["lr_swap_p"],
        ap_flip_p=a["ap_flip_p"],
        degrees=a["affine_degrees"],
        blur_p=a["blur_p"],
        blur_sigma=tuple(a["blur_sigma"]),
        noise_std=a["noise_std"],
        intensity_scale=tuple(a["intensity_scale"]),
        torchio_transforms=a["torchio"] or None,
        rotation_padding=a["rotation_padding"],
        centered_crop=a["centered_crop"],
    )


def sagittal(cube: torch.Tensor) -> np.ndarray:
    """Central sagittal slice of channel 1, inferior -> superior upward."""
    return cube[0, cube.shape[1] // 2].numpy().T


def panel(ax, image: np.ndarray, title: str, colour: str) -> None:
    ax.imshow(image, cmap="gray", origin="lower", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(colour)
        spine.set_linewidth(2)
    ax.set_title(title, fontsize=8, color=base.INK2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--session", type=int, default=0, help="row of the cache")
    args = ap.parse_args()
    cubes = np.load(f"{CACHE}.npy", mmap_mode="r")
    idx = json.loads(CACHE.with_suffix(".json").read_text(encoding="utf-8"))["idx"][args.session]
    cube = torch.from_numpy(np.asarray(cubes[args.session], dtype=np.float32))
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    colours = {"geo": "#2a78d6", "noise": "#eb6834", "elastic": "#1baf7a", "rot": "#eda100"}
    fig, axes = plt.subplots(
        len(RECIPES) + 1,
        VIEWS + 2,
        figsize=(11.5, 8.6),
        gridspec_kw={"width_ratios": [1] * (VIEWS + 1) + [1.9]},
    )
    clean = ROIEval3D(SIZE)(cube)
    for row, (recipe, name, text) in enumerate(RECIPES):
        transform = view_transform(recipe)
        panel(axes[row, 0], sagittal(clean), "entrada de la sonda" if row == 0 else "", base.MUTED)
        for col in range(VIEWS):
            panel(
                axes[row, col + 1],
                sagittal(transform(cube)[0]),
                f"vista {col + 1}",
                colours[recipe],
            )
        axes[row, -1].axis("off")
        axes[row, -1].text(
            0.02,
            0.62,
            name,
            fontsize=10,
            color=base.INK,
            weight="bold",
            transform=axes[row, -1].transAxes,
        )
        axes[row, -1].text(
            0.02, 0.18, text, fontsize=8, color=base.INK2, transform=axes[row, -1].transAxes
        )
    view = view_transform("geo")(cube)[0].unsqueeze(0)
    ops = _rotation_ops(24)
    row = len(RECIPES)
    panel(axes[row, 0], sagittal(view[0]), "vista geo", colours["geo"])
    for col, k in enumerate((1, 5, 12, 20)):
        panel(
            axes[row, col + 1],
            sagittal(apply_rotation(view, ops[k])[0]),
            f"rotación, clase {k}",
            colours["rot"],
        )
    axes[row, -1].axis("off")
    axes[row, -1].text(
        0.02,
        0.62,
        "pretexto · rotación",
        fontsize=10,
        color=base.INK,
        weight="bold",
        transform=axes[row, -1].transAxes,
    )
    axes[row, -1].text(
        0.02,
        0.18,
        "la vista se gira con una de las 24\nrotaciones del cubo; "
        "la red predice\ncuál (24 clases, entropía cruzada)",
        fontsize=8,
        color=base.INK2,
        transform=axes[row, -1].transAxes,
    )
    fig.suptitle(
        f"Vistas de entrenamiento de cada receta final (sesión {idx}, corte sagital "
        "central del hipocampo izquierdo, 32³ vóxeles de 2 mm)",
        fontsize=10.5,
        color=base.INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    base.FIGURES.mkdir(parents=True, exist_ok=True)
    out = base.FIGURES / "vistas_recetas.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(out.relative_to(base.ROOT))


if __name__ == "__main__":
    main()
