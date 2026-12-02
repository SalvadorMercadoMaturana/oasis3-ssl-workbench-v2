#!/usr/bin/env python
"""Companion of cubo_e_inflado.png: the whole input cube, including the faces drawn there as hidden.

    python scripts/5_reports/plot_cube_faces.py [--session 0]

Writes ``campaign_ssl3d_runpod/figures/cubo_caras.png`` for the same cached session:

1. Each channel's 32^3 cube three ways: whole and seen from the lateral side, cut at the
   central sagittal plane (the view of cubo_e_inflado.png, which shows only the medial
   half), and whole after a half turn, seen from the medial side (its back).
2. The cube unfolded: its six faces laid flat, adjacent edges touching.
3. The 32 sagittal slices of each channel, lateral face to medial face: what the volume
   holds between the faces. The cube axes are the same in both channels after the
   mirroring: x lateral -> medial, y posterior -> anterior, z inferior -> superior.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_cube_inflation as ci  # noqa: E402

plt = ci.plt
INK, INK2, MUTED = ci.INK, ci.INK2, ci.MUTED
CHANNELS = (
    (ci.LEFT, "canal 1 · hipocampo izquierdo"),
    (ci.RIGHT, "canal 2 · hipocampo derecho (espejado)"),
)
# the three sagittal planes the views put in front, and their colour everywhere
LATERAL, CENTRE, MEDIAL = "#6250d6", "#1baf7a", "#e34948"


def front_frame(ax, x, y, s, color) -> None:
    ax.add_patch(Rectangle((x, y), s, s, fill=False, edgecolor=color, linewidth=3, zorder=7))


def views(ax, c: np.ndarray, edge: str, y: float) -> None:
    """Whole cube from the lateral side, cut at the centre, whole from the medial side."""
    n = c.shape[0]
    h = n // 2
    s = 1.6
    xs = (0.75, 4.0, 7.25)
    # 1. whole, lateral face in front: front x=0 (z rows, y columns), top z=n-1, side y=n-1
    ci.textured_cube(ax, c[0].T, c[:, :, -1], c[:, -1, :].T, xs[0], y, s, s, edge)
    front_frame(ax, xs[0], y, s, LATERAL)
    # 2. cut at the central sagittal plane: only the medial half (as in cubo_e_inflado)
    ci.textured_cube(ax, c[h].T, c[h:, :, -1], c[h:, -1, :].T, xs[1], y, s, s / 2, edge)
    ghost = ci.DEPTH * s / 2  # the lateral half that the cut removes, in outline
    ax.add_patch(
        Rectangle(
            (xs[1] - ghost[0], y - ghost[1]),
            s,
            s,
            fill=False,
            edgecolor=MUTED,
            linewidth=1,
            linestyle="--",
            zorder=8,
        )
    )
    for px, py in ((0, 0), (s, 0), (0, s), (s, s)):
        ax.plot(
            [xs[1] + px - ghost[0], xs[1] + px],
            [y + py - ghost[1], y + py],
            "--",
            color=MUTED,
            linewidth=1,
            zorder=8,
        )
    front_frame(ax, xs[1], y, s, CENTRE)
    # 3. whole after a half turn about the vertical: front x=n-1 seen from the medial side
    #    (anterior now on the left), top z=n-1, side y=0 (posterior)
    ci.textured_cube(
        ax, c[-1, ::-1, :].T, c[::-1, ::-1, -1], c[::-1, 0, :].T, xs[2], y, s, s, edge
    )
    front_frame(ax, xs[2], y, s, MEDIAL)
    under = [
        ("desde afuera:\ncara lateral", LATERAL),
        ("cortado al medio:\nla vista de la figura principal", CENTRE),
        ("girado 180°: el lado de atrás,\ncara medial", MEDIAL),
    ]
    for x, (text, color) in zip(xs, under, strict=True):
        ax.text(
            x + s / 2,
            y - 0.33,
            text,
            ha="center",
            va="top",
            fontsize=9.5,
            color=color,
            fontweight="bold",
            linespacing=1.2,
        )
    ax.text(
        xs[1] - ghost[0] - 0.05,
        y - ghost[1] + s / 2,
        "mitad\nlateral\nquitada",
        ha="right",
        va="center",
        fontsize=8,
        color=MUTED,
    )
    top = ci.DEPTH * s
    start = (xs[0] + s + top[0], y + s + top[1] + 0.05)
    end = (xs[2] + 0.3, y + s + top[1] + 0.05)
    ax.annotate(
        "",
        end,
        start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": INK2,
            "lw": 1.3,
            "connectionstyle": "arc3,rad=-0.12",
        },
    )
    ax.text(
        (start[0] + end[0]) / 2,
        start[1] + 0.42,
        "el mismo cubo, media vuelta: se ve el lado de atrás",
        ha="center",
        fontsize=9,
        color=INK2,
    )


def unfolded(ax, c: np.ndarray, x0: float, y0: float, f: float, edge: str) -> None:
    """Lay the six faces flat around the lateral face (each seen from outside the cube)."""
    faces = {  # name: (image with rows = vertical, columns = horizontal, column, row, colour)
        "lateral": (c[0].T, 1, 1, LATERAL),
        "anterior": (c[:, -1, :].T, 2, 1, edge),
        "medial": (c[-1, ::-1, :].T, 3, 1, MEDIAL),
        "posterior": (c[::-1, 0, :].T, 0, 1, edge),
        "superior": (c[:, :, -1], 1, 2, edge),
        "inferior": (c[::-1, :, 0], 1, 0, edge),
    }
    for name, (img, col, row, color) in faces.items():
        x, y = x0 + col * f, y0 + row * f
        ax.imshow(
            img,
            cmap="gray",
            vmin=0,
            vmax=1,
            origin="lower",
            interpolation="nearest",
            extent=(x, x + f, y, y + f),
            zorder=2,
        )
        ax.add_patch(
            Rectangle(
                (x, y),
                f,
                f,
                fill=False,
                edgecolor=color,
                linewidth=3 if color != edge else 1.4,
                zorder=3,
            )
        )
        ax.text(
            x + 0.05,
            y + f - 0.05,
            name,
            ha="left",
            va="top",
            fontsize=8.5,
            color="white",
            zorder=4,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "#000000",
                "alpha": 0.55,
                "edgecolor": "none",
            },
        )
    ax.text(
        x0 + 2 * f,
        y0 - 0.12,
        "el cubo desplegado: las 6 caras, cada una tocando a sus vecinas",
        ha="center",
        va="top",
        fontsize=9.5,
        color=INK,
        fontweight="bold",
    )


def filmstrip(fig, d: dict) -> None:
    cube, mask = d["cube"], d["mask"]
    n = cube.shape[1]
    left, width, top = 0.045, 0.94, 0.245
    w = width / n
    hgt = w * 20 / 12.5  # square tiles on the 20 x 12.5 in figure
    for r, (edge, _) in enumerate(CHANNELS):
        y = top - r * (hgt + 0.03)
        for i in range(n):
            ax = fig.add_axes((left + i * w, y, w * 0.94, hgt))
            ax.imshow(
                cube[r, i].T, cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest"
            )
            if mask[r, i].any():
                ax.contour(mask[r, i].T, levels=[0.5], colors=[ci.HIPPO], linewidths=0.7)
            color = {0: LATERAL, n // 2: CENTRE, n - 1: MEDIAL}.get(i, edge)
            for spine in ax.spines.values():
                spine.set_edgecolor(color)
                spine.set_linewidth(2.6 if color != edge else 0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0 and (i % 4 == 0 or i == n - 1):
                ax.set_title(str(i), fontsize=7.5, color=INK2, pad=2)
        fig.text(
            left - 0.004,
            y + hgt / 2,
            f"canal {r + 1}",
            rotation=90,
            ha="right",
            va="center",
            fontsize=9,
            color=edge,
            fontweight="bold",
        )
    y_low = top - (hgt + 0.03) - 0.012
    fig.text(left, y_low, "← lateral", fontsize=9, color=LATERAL, va="top", fontweight="bold")
    fig.text(
        left + (n // 2 + 0.5) * w,
        y_low,
        "corte central (frente de la figura principal)",
        fontsize=9,
        color=CENTRE,
        va="top",
        ha="center",
        fontweight="bold",
    )
    fig.text(
        left + width,
        y_low,
        "medial →",
        fontsize=9,
        color=MEDIAL,
        va="top",
        ha="right",
        fontweight="bold",
    )
    fig.text(
        left + width / 2,
        y_low - 0.03,
        "cada corte: posterior → anterior en horizontal, "
        "inferior → superior en vertical;  línea amarilla = hipocampo",
        fontsize=8.5,
        color=INK2,
        va="top",
        ha="center",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--session", type=int, default=0)
    args = parser.parse_args()
    d = ci.load(args.session)
    fig = plt.figure(figsize=(20, 12.5))
    ci.section(
        fig,
        0.975,
        "1",
        "El cubo completo, por todos sus lados (los ejes son iguales en "
        "ambos canales gracias al espejo)",
    )
    for r, (edge, name) in enumerate(CHANNELS):
        ax = ci.canvas(fig, (0.01, 0.62 - r * 0.29, 0.98, 0.29))
        ax.text(
            0.2,
            1.75,
            name.replace(" · ", "\n"),
            fontsize=10,
            color=edge,
            fontweight="bold",
            rotation=90,
            ha="center",
            va="center",
            linespacing=1.2,
        )
        views(ax, d["cube"][r], edge, 0.95)
        unfolded(ax, d["cube"][r], 11.1, 0.42, 0.88, edge)
        if r == 0:
            ax.text(
                15.0,
                2.55,
                "frente = cara lateral (x = 0)\nderecha = anterior, "
                "izquierda = posterior\narriba = superior, abajo = inferior\n"
                "extremo derecho = cara medial (x = 31),\n  vista desde afuera",
                fontsize=8.5,
                color=INK2,
                va="top",
                linespacing=1.35,
            )
    ci.section(
        fig,
        0.33,
        "2",
        "Lo que hay entre las caras: los 32 cortes sagitales de cada "
        "canal, de la cara lateral a la medial",
    )
    filmstrip(fig, d)
    out = ci.base.FIGURES / "cubo_caras.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"written {out}")


if __name__ == "__main__":
    main()
