#!/usr/bin/env python
"""Explainer figure: the hippocampal cube the network sees and the 2D -> 3D ConvNeXt inflation.

    python scripts/5_reports/plot_cube_inflation.py [--session 0]

Writes ``campaign_ssl3d_runpod/figures/cubo_e_inflado.png`` from real data and weights:

1. The input: two 32-voxel cubes (2 mm MNI grid, 64 mm per side) around the population-mean
   hippocampal centroids, on one cached session (``data/roi3d/hippo_s32``, its MRI and
   parcellation from the local LMDB); the right cube is mirrored left-right so both
   hippocampi share one orientation, and the pair is the 2-channel input.
2. I3D inflation (``t5_ssl.models.backbones.inflate3d``) of the ImageNet-1k ConvNeXt-T: a
   real depthwise 7x7 kernel repeated 7 times along depth and divided by 7; the RGB stem
   summed and shared by the 2 channels; and the identity it buys (a volume constant along
   depth gets the 2D response), computed on an MRI slice.
3. The 3D network: feature-map sizes from the 2x32^3 input to the 768-d embedding, and the
   ConvNeXt block with the inflated layer marked.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import lmdb
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import Affine2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from t5_ssl import reporting as base  # noqa: E402
from t5_ssl.data.normalization import normalize_volume  # noqa: E402
from t5_ssl.models.backbones.convnext3d import ConvNeXt3DBackbone  # noqa: E402

plt = base.plt
ROOT = base.ROOT
INK, INK2, MUTED = base.INK, base.INK2, base.MUTED
LEFT, RIGHT = "#2a78d6", "#eb6834"  # left / right hippocampus cube
HIPPO = "#eda100"  # hippocampus outline
INFLATED, COPIED = "#6250d6", "#9c9a92"  # inflated 2D->3D layers / weights copied as they are
DEPTH = np.array([np.cos(np.radians(38)), np.sin(np.radians(38))]) * 0.5  # oblique depth axis
KCMAP = "RdBu_r"  # signed weights: diverging, white at 0


# ---------------------------------------------------------------- data
def load(session: int) -> dict:
    meta = json.loads((ROOT / "data/roi3d/hippo_s32.json").read_text(encoding="utf-8"))
    cache = np.load(ROOT / "data/roi3d/hippo_s32.npy", mmap_mode="r")
    size, extract = meta["size"], meta["extract"]
    margin = (extract - size) // 2
    key = meta["idx"][session]
    env = lmdb.open(str(ROOT / "data/dementia/mni-dataset.lmdb"), readonly=True, lock=False)
    with env.begin() as txn:
        payload = pickle.loads(txn.get(key.encode("ascii")))  # the project's own LMDB
    vol = normalize_volume(np.asarray(payload["image"]))
    roi = np.asarray(payload["roi"])
    starts = {s: np.array(meta["cube_starts"][s]) + margin for s in ("left", "right")}
    cube = np.asarray(
        cache[session, :, margin : margin + size, margin : margin + size, margin : margin + size],
        dtype=np.float32,
    )
    sl = {s: tuple(slice(a, a + size) for a in starts[s]) for s in starts}
    mask = np.stack([roi[sl["left"]] == 17, np.flip(roi[sl["right"]] == 53, axis=0)])
    check = np.abs(cube[0] - vol[sl["left"]]).max()
    if check > 1e-2:
        raise ValueError(f"cache and LMDB disagree ({check:.3f})")
    return {
        "vol": vol,
        "roi": roi,
        "cube": cube,
        "mask": mask,
        "starts": starts,
        "size": size,
        "extract": extract,
        "margin": margin,
        "center": {
            s: np.round(meta["hippocampus_centers_voxel"][s]).astype(int)
            for s in ("left", "right")
        },
        "box": np.array(meta["shared_brain_box"]),
    }


def convnext_weights() -> dict:
    net = torchvision.models.convnext_tiny(weights="DEFAULT").eval()
    dw = net.features[1][0].block[0].weight.detach()[:, 0]  # (96, 7, 7), stage 1 block 1
    centred = dw - dw.mean(dim=(1, 2), keepdim=True)
    k = int(torch.linalg.vector_norm(centred, dim=(1, 2)).argmax())
    stem = net.features[0][0].weight.detach()  # (96, 3, 4, 4)
    s = int(torch.linalg.vector_norm(stem.sum(1), dim=(1, 2)).argmax())
    n2d = sum(p.numel() for p in net.features.parameters())
    n3d = sum(p.numel() for p in ConvNeXt3DBackbone("convnext_tiny", 2, True).parameters())
    return {
        "dw": dw[k].numpy(),
        "dw_index": k,
        "stem": stem[s].numpy(),
        "stem_index": s,
        "params_2d": n2d,
        "params_3d": n3d,
    }


def equivalence(slice2d: np.ndarray, kernel: np.ndarray, depth: int = 15) -> tuple:
    """2D response of a slice vs the inflated 3D response of the slice repeated in depth."""
    x = torch.from_numpy(slice2d).float()[None, None]
    w = torch.from_numpy(kernel).float()[None, None]
    out2d = F.conv2d(x, w, padding=3)[0, 0]
    k = w.shape[-1]
    w3 = w.unsqueeze(2).repeat(1, 1, k, 1, 1) / k  # exactly inflate3d.inflate_conv
    vol = x.unsqueeze(2).repeat(1, 1, depth, 1, 1)
    out3d = F.conv3d(vol, w3, padding=3)[0, 0, depth // 2]
    return out2d.numpy(), out3d.numpy(), float((out2d - out3d).abs().max())


# ---------------------------------------------------------------- drawing helpers
def canvas(fig, rect: tuple[float, float, float, float]):
    ax = fig.add_axes(rect)
    w, h = fig.get_size_inches()
    ax.set_xlim(0, rect[2] * w)
    ax.set_ylim(0, rect[3] * h)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def face_image(ax, img, a, b, origin, **kw) -> None:
    """Draw ``img`` on the parallelogram ``origin + u*a + v*b`` (u, v in [0, 1]).

    Image rows run along ``b`` and columns along ``a``.
    """
    tr = Affine2D.from_values(a[0], a[1], b[0], b[1], origin[0], origin[1]) + ax.transData
    ax.imshow(
        img, origin="lower", extent=(0, 1, 0, 1), transform=tr, interpolation="nearest", **kw
    )


def textured_cube(ax, front, top, side, x, y, s, d, edge) -> None:
    """Half cube: ``front`` (rows = height) at (x, y) of side s, depth d along DEPTH."""
    dv = DEPTH * d / 0.5 * 0.5
    kw = {"cmap": "gray", "vmin": 0, "vmax": 1}
    face_image(ax, front, (s, 0), (0, s), (x, y), **kw)
    face_image(ax, top, (s, 0), dv, (x, y + s), **kw)
    face_image(ax, side, dv, (0, s), (x + s, y), **kw)
    p = [
        (x, y),
        (x + s, y),
        (x + s + dv[0], y + dv[1]),
        (x + s + dv[0], y + s + dv[1]),
        (x + dv[0], y + s + dv[1]),
        (x, y + s),
    ]
    ax.add_patch(Polygon(p, closed=True, fill=False, edgecolor=edge, linewidth=2.2, zorder=5))
    ax.plot([x + s, x + s, x], [y, y + s, y + s], color=edge, linewidth=1.2, zorder=5)
    ax.plot([x + s, x + s + dv[0]], [y + s, y + s + dv[1]], color=edge, linewidth=1.2, zorder=5)


def card_stack(ax, img, x, y, s, n, step, vmax, cmap=KCMAP, edge=INK2) -> None:
    """``n`` copies of ``img`` (side s) one behind the other along the depth axis."""
    for i in reversed(range(n)):
        ox, oy = x + DEPTH[0] * step * i * 2, y + DEPTH[1] * step * i * 2
        ax.imshow(
            img,
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
            origin="lower",
            extent=(ox, ox + s, oy, oy + s),
            interpolation="nearest",
            zorder=2 + n - i,
        )
        ax.add_patch(
            Rectangle((ox, oy), s, s, fill=False, edgecolor=edge, linewidth=0.8, zorder=2 + n - i)
        )


def kernel(ax, img, x, y, s, vmax, edge=INK2, lw=1.0, cmap=KCMAP) -> None:
    ax.imshow(
        img,
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        origin="lower",
        extent=(x, x + s, y, y + s),
        interpolation="nearest",
        zorder=3,
    )
    ax.add_patch(Rectangle((x, y), s, s, fill=False, edgecolor=edge, linewidth=lw, zorder=4))


def arrow(
    ax, x0, y0, x1, y1, color=INK2, lw=1.6, text=None, dy=0.12, fs=9, tcolor=None, rad=0.0
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=14,
            color=color,
            linewidth=lw,
            zorder=6,
            connectionstyle=f"arc3,rad={rad}",
        )
    )
    if text:
        ax.text(
            (x0 + x1) / 2,
            max(y0, y1) + dy,
            text,
            ha="center",
            va="bottom",
            fontsize=fs,
            color=tcolor or INK2,
            linespacing=1.15,
        )


def box3d(ax, x, y, s, d, color, label=None, sub=None) -> None:
    """Plain oblique box (front square side s, depth d) with lighter top, darker side."""
    rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    top, side = rgb + (1 - rgb) * 0.45, rgb * 0.72
    dv = DEPTH * d / 0.5 * 0.5
    ax.add_patch(
        Polygon(
            [
                (x, y + s),
                (x + s, y + s),
                (x + s + dv[0], y + s + dv[1]),
                (x + dv[0], y + s + dv[1]),
            ],
            facecolor=top,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
    )
    ax.add_patch(
        Polygon(
            [
                (x + s, y),
                (x + s + dv[0], y + dv[1]),
                (x + s + dv[0], y + s + dv[1]),
                (x + s, y + s),
            ],
            facecolor=side,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
    )
    ax.add_patch(
        Rectangle((x, y), s, s, facecolor=color, edgecolor="white", linewidth=0.8, zorder=4)
    )
    if label:
        ax.text(
            x + (s + dv[0]) / 2,
            y - 0.12,
            label,
            ha="center",
            va="top",
            fontsize=10,
            color=INK,
            fontweight="bold",
        )
    if sub:
        ax.text(
            x + (s + dv[0]) / 2, y - 0.42, sub, ha="center", va="top", fontsize=8.5, color=INK2
        )


def chip(ax, x, y, w, h, text, color, fs=9, tcolor="white") -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=color,
            edgecolor="none",
            zorder=4,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=tcolor,
        zorder=5,
        linespacing=1.1,
    )


def section(fig, y, number, title) -> None:
    fig.text(0.012, y, number, fontsize=17, fontweight="bold", color=INFLATED, va="center")
    fig.text(0.034, y, title, fontsize=13, color=INK, va="center")


# ---------------------------------------------------------------- panels
def brain_slices(fig, d: dict) -> None:
    vol, roi, size = d["vol"], d["roi"], d["size"]
    cx, cy, cz = d["center"]["left"]
    (x0, y0, z0), (x1, y1, z1) = d["box"]
    views = [
        (
            "coronal",
            vol[:, cy, :].T,
            roi[:, cy, :].T,
            (0, 2),
            (x0, x1, z0, z1),
            ("izq.", "der."),
            ("left", "right"),
        ),
        (
            "axial",
            vol[:, :, cz].T,
            roi[:, :, cz].T,
            (0, 1),
            (x0, x1, y0, y1),
            ("izq.", "der."),
            ("left", "right"),
        ),
        (
            "sagital (izq.)",
            vol[cx, :, :].T,
            roi[cx, :, :].T,
            (1, 2),
            (y0, y1, z0, z1),
            ("post.", "ant."),
            ("left",),
        ),
    ]
    for i, (name, img, lab, axes_, lim, ends, sides) in enumerate(views):
        ax = fig.add_axes((0.012 + i * 0.137, 0.665, 0.13, 0.255))
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower")
        for label, color in ((17, HIPPO), (53, HIPPO)):
            ax.contour(lab == label, levels=[0.5], colors=[color], linewidths=1.1)
        for side in sides:
            color = LEFT if side == "left" else RIGHT
            st = d["starts"][side]
            a, b = st[axes_[0]], st[axes_[1]]
            m = d["margin"]
            ax.add_patch(
                Rectangle(
                    (a - m - 0.5, b - m - 0.5),
                    d["extract"],
                    d["extract"],
                    fill=False,
                    edgecolor=color,
                    linewidth=1.0,
                    linestyle=":",
                )
            )
            ax.add_patch(
                Rectangle(
                    (a - 0.5, b - 0.5), size, size, fill=False, edgecolor=color, linewidth=2.2
                )
            )
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.text(lim[0] + 1.5, lim[2] + 1.5, ends[0], color="white", fontsize=8, va="bottom")
        ax.text(
            lim[1] - 1.5, lim[2] + 1.5, ends[1], color="white", fontsize=8, va="bottom", ha="right"
        )
        ax.set_title(name, fontsize=10, color=INK, pad=3)
        ax.axis("off")
    fig.text(
        0.012 + 0.205,
        0.648,
        "cuadro = cubo de 32³ vóxeles (64 mm), punteado = margen de "
        "38³ para recortes y rotaciones;  línea amarilla = hipocampo",
        ha="center",
        fontsize=8.5,
        color=INK2,
    )


def input_cubes(fig, d: dict) -> None:
    ax = canvas(fig, (0.43, 0.638, 0.31, 0.31))
    cube, half = d["cube"], d["size"] // 2
    s, depth = 1.75, 0.95
    for i, (x, edge, title) in enumerate(
        (
            (0.55, LEFT, "canal 1 · hipocampo izquierdo"),
            (3.55, RIGHT, "canal 2 · hipocampo derecho"),
        )
    ):
        c = cube[i]
        front = c[half].T  # sagittal plane through the centre: (z rows, y columns)
        top = c[half:, :, -1]  # axial at the top: (x rows = depth, y columns)
        side = c[half:, -1, :].T  # coronal at the anterior end: (z rows, x columns = depth)
        textured_cube(ax, front, top, side, x, 0.75, s, depth, edge)
        ax.text(
            x + s / 2 + 0.2, 3.7, title, ha="center", fontsize=10, color=INK, fontweight="bold"
        )
        ax.text(
            x + s / 2, 0.55, "32 vóxeles = 64 mm", ha="center", va="top", fontsize=8.5, color=INK2
        )
        ax.annotate(
            "", (x + s, 0.6), (x, 0.6), arrowprops={"arrowstyle": "<->", "color": INK2, "lw": 0.9}
        )
        dv = DEPTH * depth
        ax.text(
            x + s + dv[0] + 0.05,
            0.75 + dv[1] / 2,
            "lateral\n→ medial",
            fontsize=8,
            color=INK2,
            va="center",
        )
        ax.text(
            x - 0.08,
            0.75 + s / 2,
            "inf. → sup.",
            rotation=90,
            fontsize=8,
            color=INK2,
            ha="right",
            va="center",
        )
        ax.text(x + s / 2, 0.75 + s + dv[1] + 0.05, "", fontsize=8)
    ax.text(
        3.55 + s / 2, 3.35, "espejado izquierda ↔ derecha", ha="center", fontsize=9, color=RIGHT
    )
    ax.text(0.55 + s / 2, 3.35, "tal cual", ha="center", fontsize=9, color=LEFT)
    ax.text(
        3.0,
        0.08,
        "entrada de la red:  2 canales × 32 × 32 × 32   ·   dibujada la mitad "
        "medial: frente = corte sagital central\n(el cubo entero y su lado de atrás: "
        "cubo_caras.png)",
        ha="center",
        fontsize=9,
        color=INK,
        linespacing=1.3,
    )


def channel_slices(fig, d: dict) -> None:
    cube, mask, h = d["cube"], d["mask"], d["size"] // 2
    names = ("sagital", "coronal", "axial")
    for r in range(2):
        planes = [
            (cube[r, h].T, mask[r, h].T),
            (cube[r, :, h, :].T, mask[r, :, h, :].T),
            (cube[r, :, :, h].T, mask[r, :, :, h].T),
        ]
        for c, (img, m) in enumerate(planes):
            ax = fig.add_axes((0.775 + c * 0.072, 0.795 - r * 0.135, 0.068, 0.125))
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower")
            ax.contour(m, levels=[0.5], colors=[HIPPO], linewidths=1.0)
            for spine in ax.spines.values():
                spine.set_edgecolor(LEFT if r == 0 else RIGHT)
                spine.set_linewidth(2)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(names[c], fontsize=9, color=INK, pad=3)
        fig.text(
            0.770,
            0.857 - r * 0.135,
            f"canal {r + 1}",
            rotation=90,
            fontsize=9,
            color=LEFT if r == 0 else RIGHT,
            ha="right",
            va="center",
            fontweight="bold",
        )
    fig.text(
        0.883,
        0.648,
        "con el espejo, ambos hipocampos quedan con la misma orientación",
        ha="center",
        fontsize=8.5,
        color=INK2,
    )


def inflation(fig, d: dict, w: dict) -> None:
    ax = canvas(fig, (0.01, 0.345, 0.98, 0.265))
    dw, stem = w["dw"], w["stem"]
    vmax = float(np.abs(dw).max())
    # (a) depthwise 7x7 -> 7x7x7
    y = 0.75
    ax.text(
        1.05,
        3.25,
        "filtro de profundidad (7×7)",
        ha="center",
        fontsize=10,
        color=INK,
        fontweight="bold",
    )
    kernel(ax, dw.T, 0.35, y, 1.4, vmax, edge=INK, lw=1.4)
    ax.text(1.05, y - 0.12, "2D de ImageNet:  W", ha="center", va="top", fontsize=9.5, color=INK)
    arrow(
        ax,
        1.95,
        y + 0.7,
        3.05,
        y + 0.7,
        color=INFLATED,
        lw=2.2,
        text="copiar 7 veces\nen profundidad\ny dividir por 7",
        tcolor=INFLATED,
    )
    card_stack(ax, dw.T / 7, 3.25, y, 1.4, 7, 0.11, vmax, edge=INFLATED)  # same colour scale
    ax.text(
        4.3,
        y - 0.12,
        "3D: 7 cortes iguales = W / 7\n(más pálidos: suman W)",
        ha="center",
        va="top",
        fontsize=9.5,
        color=INFLATED,
    )
    ax.text(5.3, y + 1.85, "7×7×7", fontsize=10, color=INFLATED, fontweight="bold")
    ax.text(
        0.35,
        0.02,
        "la profundidad es el eje lateral→medial del cubo: el filtro 2D recorre planos sagitales",
        fontsize=8,
        color=MUTED,
    )
    # (b) stem RGB 4x4 -> grey 2-channel 4x4x4
    x0, s = 6.25, 0.72
    smax = float(np.abs(stem).max())
    ssum = stem.sum(0)
    ax.text(
        8.75,
        3.25,
        "primera capa (4×4, entrada RGB)",
        ha="center",
        fontsize=10,
        color=INK,
        fontweight="bold",
    )
    for i, (ch, col) in enumerate(zip("RGB", ("#e34948", "#008300", "#2a78d6"), strict=True)):
        kernel(ax, stem[i].T, x0 + i * 0.95, y + 0.4, s, smax, edge=col, lw=2)
        ax.text(
            x0 + i * 0.95 + s / 2,
            y + 0.4 - 0.08,
            ch,
            ha="center",
            va="top",
            fontsize=10,
            color=col,
            fontweight="bold",
        )
        if i < 2:
            ax.text(
                x0 + i * 0.95 + s + 0.115,
                y + 0.4 + s / 2,
                "+",
                ha="center",
                va="center",
                fontsize=13,
                color=INK2,
            )
    arrow(ax, 9.05, y + 0.76, 9.55, y + 0.76, color=INK2, text="sumar")
    kernel(ax, ssum.T, 9.7, y + 0.4, s, float(np.abs(ssum).max()), edge=INK, lw=1.4)
    ax.text(9.7 + s / 2, y + 0.32, "gris", ha="center", va="top", fontsize=9, color=INK)
    arrow(ax, 10.55, y + 0.85, 11.25, y + 1.35, color=INFLATED, text=None)
    arrow(ax, 10.55, y + 0.65, 11.25, y + 0.2, color=INFLATED, text=None)
    ax.text(
        11.75,
        y - 0.72,
        "÷2 a cada canal, ×4 en profundidad y ÷4",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=INFLATED,
    )
    smax2 = float(np.abs(ssum).max())
    card_stack(ax, ssum.T / 8, 11.35, y + 1.05, 0.62, 4, 0.06, smax2, edge=LEFT)
    card_stack(ax, ssum.T / 8, 11.35, y - 0.25, 0.62, 4, 0.06, smax2, edge=RIGHT)
    ax.text(12.35, y + 1.35, "canal 1", fontsize=9, color=LEFT, va="center")
    ax.text(12.35, y + 0.05, "canal 2", fontsize=9, color=RIGHT, va="center")
    ax.text(12.6, y + 0.7, "4×4×4", fontsize=10, color=INFLATED, fontweight="bold", va="center")
    # (c) the identity: a volume constant along depth reproduces the 2D response
    sl = d["vol"][d["center"]["left"][0]]  # sagittal slice of the left hemisphere (y, z)
    (_, y0, z0), (_, y1, z1) = d["box"]
    sl = sl[y0:y1, z0:z1]
    out2d, out3d, diff = equivalence(sl, dw)
    omax = float(np.abs(out2d).max())
    xs, s2 = 14.0, 1.15
    ax.text(
        16.55, 3.25, "por qué funciona", ha="center", fontsize=10, color=INK, fontweight="bold"
    )
    ax.imshow(
        sl.T,
        cmap="gray",
        vmin=0,
        vmax=1,
        origin="lower",
        extent=(xs, xs + s2, 1.75, 1.75 + s2 * sl.shape[1] / sl.shape[0]),
    )
    arrow(ax, xs + 1.25, 2.25, xs + 2.05, 2.25, text="⊛ W", fs=10, tcolor=INK)
    for i in reversed(range(5)):
        ox, oy = xs + DEPTH[0] * 0.16 * i, 0.05 + DEPTH[1] * 0.16 * i
        ax.imshow(
            sl.T,
            cmap="gray",
            vmin=0,
            vmax=1,
            origin="lower",
            zorder=2 + 5 - i,
            extent=(ox, ox + s2, oy, oy + s2 * sl.shape[1] / sl.shape[0]),
        )
    arrow(ax, xs + 1.45, 0.55, xs + 2.05, 0.55, color=INFLATED)
    ax.text(xs + 1.75, 0.42, "⊛ W/7\n(7×7×7)", ha="center", va="top", fontsize=9, color=INFLATED)
    hh = s2 * sl.shape[1] / sl.shape[0]
    ax.imshow(
        out2d.T,
        cmap=KCMAP,
        vmin=-omax,
        vmax=omax,
        origin="lower",
        extent=(xs + 2.2, xs + 2.2 + s2, 1.75, 1.75 + hh),
    )
    ax.imshow(
        out3d.T,
        cmap=KCMAP,
        vmin=-omax,
        vmax=omax,
        origin="lower",
        extent=(xs + 2.2, xs + 2.2 + s2, 0.05, 0.05 + hh),
    )
    ax.text(
        xs + 2.2 + s2 / 2,
        1.42,
        "=",
        ha="center",
        va="center",
        fontsize=22,
        color=INK,
        fontweight="bold",
    )
    ax.text(
        xs + 3.55,
        1.45,
        "un volumen que no cambia\nen profundidad da la misma\n"
        "respuesta que el corte en 2D\n→ la red 3D parte de lo\naprendido en ImageNet",
        ha="left",
        va="center",
        fontsize=9,
        color=INK,
        linespacing=1.3,
    )
    ax.text(xs + 3.55, 0.25, f"máx. |2D − 3D| = {diff:.0e}", fontsize=8, color=MUTED)
    ax.text(xs + 0.55, 3.0 + 0.02, "", fontsize=8)
    ax.text(xs - 0.1, 2.3, "corte", ha="right", va="center", fontsize=8.5, color=INK2)
    ax.text(xs - 0.1, 0.6, "corte\nrepetido", ha="right", va="center", fontsize=8.5, color=INK2)


def network(fig, w: dict, d: dict) -> None:
    ax = canvas(fig, (0.01, 0.02, 0.98, 0.29))
    y = 2.4
    stages = [
        ("2 × 32³", "entrada", 32, 0.6, "#8f8e8a"),
        ("96 × 8³", "", 8, 0.5, "#8fb9ec"),
        ("192 × 4³", "", 4, 0.75, "#5d99e0"),
        ("384 × 2³", "", 2, 1.0, "#2a78d6"),
        ("768 × 1³", "", 1, 1.25, "#1c5aa6"),
    ]
    ops = [
        "stem 4³ paso 4\n+ 3 bloques",
        "↓ 2³ paso 2\n+ 3 bloques",
        "↓ 2³ paso 2\n+ 9 bloques",
        "↓ 2³ paso 2\n+ 3 bloques",
    ]
    x = 0.45
    centers = []
    for i, (label, sub, side, depth, color) in enumerate(stages):
        s = 0.42 + 1.1 * np.log2(side) / 5
        if i == 0:  # the real input cube (channel 1), as in section 1
            c, h = d["cube"][0], d["size"] // 2
            textured_cube(ax, c[h].T, c[h:, :, -1], c[h:, -1, :].T, x, y - s / 2, s, depth, LEFT)
            mid = x + (s + DEPTH[0] * depth) / 2
            ax.text(
                mid,
                y - s / 2 - 0.12,
                label,
                ha="center",
                va="top",
                fontsize=10,
                color=INK,
                fontweight="bold",
            )
            ax.text(mid, y - s / 2 - 0.42, sub, ha="center", va="top", fontsize=8.5, color=INK2)
        else:
            box3d(ax, x, y - s / 2, s, depth, color, label, sub or None)
        dv = DEPTH * depth
        centers.append((x, x + s + dv[0], s))
        if i < len(ops):
            x_next = x + s + dv[0] + 1.45
            arrow(
                ax,
                x + s + dv[0] + 0.12,
                y,
                x_next - 0.12,
                y,
                color=INFLATED,
                lw=2,
                text=ops[i],
                dy=0.18,
                fs=8.5,
                tcolor=INK2,
            )
            x = x_next
    xe = x + 0.42 + DEPTH[0] * 1.25 + 0.15
    arrow(ax, xe, y, xe + 1.05, y, color=COPIED, lw=2, text="promedio\nglobal", dy=0.18, fs=8.5)
    vx = xe + 1.2
    for j in range(12):
        ax.add_patch(
            Rectangle(
                (vx, y - 0.9 + j * 0.15),
                0.22,
                0.14,
                facecolor="#1c5aa6" if j % 2 else "#5d99e0",
                edgecolor="white",
                linewidth=0.5,
            )
        )
    ax.text(
        vx + 0.11,
        y + 0.98,
        "vector de 768",
        ha="center",
        va="bottom",
        fontsize=10,
        color=INK,
        fontweight="bold",
    )
    arrow(ax, vx + 0.35, y, vx + 1.05, y, color=COPIED, lw=2)
    ax.text(vx + 1.15, y + 0.3, "entrenamiento: cabezas SSL", fontsize=9, color=INK2, va="center")
    ax.text(
        vx + 1.15,
        y - 0.3,
        "evaluación: regresión logística\n(sonda, red congelada)",
        fontsize=9,
        color=INK2,
        va="center",
    )
    ax.text(0.45, 3.75, "ConvNeXt-T 3D", fontsize=11, color=INK, fontweight="bold")
    ax.text(
        2.4,
        3.75,
        f"{w['params_2d'] / 1e6:.1f} M parámetros en 2D → "
        f"{w['params_3d'] / 1e6:.1f} M en 3D (los filtros ganan una dimensión)",
        fontsize=9,
        color=INK2,
    )
    # block inset
    bx, by, bh = 7.6, 0.12, 0.42
    ax.text(
        bx,
        by + bh + 0.85,
        "un bloque ConvNeXt (×18 en total)",
        fontsize=10,
        color=INK,
        fontweight="bold",
    )
    chain = [
        ("conv profunda\n7×7×7", INFLATED, 1.15),
        ("LayerNorm", COPIED, 0.85),
        ("lineal\nC → 4C", COPIED, 0.75),
        ("GELU", "#c3c2b7", 0.55),
        ("lineal\n4C → C", COPIED, 0.75),
        ("× γ", COPIED, 0.45),
    ]
    xx = bx
    ys = by + 0.35
    for i, (text, color, ww) in enumerate(chain):
        chip(
            ax, xx, ys, ww, bh, text, color, fs=8.2, tcolor="white" if color != "#c3c2b7" else INK
        )
        if i < len(chain) - 1:
            arrow(ax, xx + ww + 0.02, ys + bh / 2, xx + ww + 0.16, ys + bh / 2, lw=1.1)
        xx += ww + 0.18
    plus = (xx + 0.22, ys + bh / 2)
    arrow(ax, xx - 0.16, ys + bh / 2, plus[0] - 0.16, ys + bh / 2, lw=1.1)
    ax.add_patch(Circle(plus, 0.15, facecolor="white", edgecolor=INK2, linewidth=1.2, zorder=5))
    ax.text(*plus, "+", ha="center", va="center", fontsize=12, color=INK2, zorder=6)
    ax.add_patch(
        FancyArrowPatch(
            (bx - 0.1, ys + bh / 2),
            (plus[0], plus[1] - 0.15),
            arrowstyle="-|>",
            mutation_scale=10,
            color=MUTED,
            lw=1.0,
            connectionstyle="angle,angleA=-90,angleB=180,rad=8",
            zorder=3,
        )
    )
    ax.text(
        (bx + plus[0]) / 2,
        by - 0.07,
        "atajo residual",
        ha="center",
        va="top",
        fontsize=8,
        color=MUTED,
    )
    # legend
    lx, ly = 0.45, 0.35
    chip(ax, lx, ly, 0.42, 0.24, "", INFLATED)
    ax.text(
        lx + 0.55,
        ly + 0.12,
        "inflado 2D → 3D (copiado en profundidad y ÷ k): stem 4³, "
        "conv. profundas 7³, reducciones 2³",
        va="center",
        fontsize=9,
        color=INK,
    )
    chip(ax, lx, ly - 0.34, 0.42, 0.24, "", COPIED)
    ax.text(
        lx + 0.55,
        ly - 0.22,
        "copiado tal cual de ImageNet: LayerNorm, capas lineales, γ (sólo se re-forma)",
        va="center",
        fontsize=9,
        color=INK,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--session", type=int, default=0, help="row of data/roi3d/hippo_s32 to draw"
    )
    args = parser.parse_args()
    d = load(args.session)
    w = convnext_weights()
    fig = plt.figure(figsize=(20, 13.5))
    section(
        fig,
        0.972,
        "1",
        "Lo que ve la red: dos cubos de hipocampo de 32³ vóxeles (MRI en MNI, 2 mm por vóxel)",
    )
    brain_slices(fig, d)
    input_cubes(fig, d)
    channel_slices(fig, d)
    section(
        fig,
        0.622,
        "2",
        "Inflado de pesos ConvNeXt 2D → 3D (I3D): cada filtro de "
        "ImageNet se repite en profundidad y se divide por su tamaño",
    )
    inflation(fig, d, w)
    section(fig, 0.322, "3", "La red 3D completa: de 2 × 32³ vóxeles a un vector de 768")
    network(fig, w, d)
    out = base.FIGURES / "cubo_e_inflado.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(
        f"written {out}; dw kernel #{w['dw_index']}, stem #{w['stem_index']}, "
        f"params 2D {w['params_2d']:,} -> 3D {w['params_3d']:,}"
    )


if __name__ == "__main__":
    main()
