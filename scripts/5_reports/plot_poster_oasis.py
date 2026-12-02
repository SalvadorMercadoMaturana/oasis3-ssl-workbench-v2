"""Figures of the OASIS-3 poster (``docs/poster_oasis.tex``), drawn at print size (CPU).

    python scripts/5_reports/plot_poster_oasis.py [--only NAME ...]   ->  docs/figures_poster/

The poster covers the hippocampal SSL training on OASIS-3 (``split_simple40``: Rotación,
BYOL, VICReg and DINOv2 = ``P_rot``, ``P_byol``, ``P_vicreg``, ``A_geoph``, ConvNeXt-T 3D
ImageNet-1k, ``geo_photo``, 100 epochs, 3 seeds) and the same frozen probe applied to ADNI
and BrainLat. Each figure is 7 in wide, printed on one A0 column (~37 cm) at about 2.1x: 10 pt
here prints at ~21 pt. Outputs (``docs/figures_*`` is gitignored: they contain MRI slices):

- ``cubos.pdf``: one session's MNI slices with the two hippocampal cubes, and the cubes;
- ``vista_*.png``: the probe input, three ``geo_photo`` training views and one rotated view
  (central sagittal slice), used inside the TikZ method diagrams;
- ``metricas.pdf``: AD vs HC, CV and test AUROC / AUPR / F1-macro (ensemble of 3 seeds);
- ``externos.pdf``: AUROC on ADNI and BrainLat with the OASIS-3 probe, not retrained;
- ``tsne.pdf``: t-SNE of the frozen embeddings by diagnosis and by cohort;
- ``oclusion.pdf``: where the probe reads AD (occlusion), next to the AD-HC effect size.

Numbers come from ``split_simple40/t4_eval.json`` and ``T4_RESULTADOS.md`` (stars), the
embeddings from ``split_simple40/emb_all``, the occlusion maps from ``t4_occlusion.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S40 = ROOT / "campaign_ssl3d_runpod/split_simple40"
for p in (ROOT / "src", Path(__file__).resolve().parent, S40, ROOT / "scripts/4_evaluate"):
    sys.path.insert(0, str(p))
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from t5_ssl import reporting as base  # noqa: E402

plt = base.plt
INK, INK2, MUTED, GRID = base.INK, base.INK2, base.MUTED, base.GRID
OUT = ROOT / "docs/figures_poster"
AD_C, HC_C, OTHER_C = "#e34948", "#6250d6", "#c3c2b7"
IN_C, MN_C, SUP_C = "#898781", "#0b0b0b", "#5f6b73"
# (label, color, t4_eval label, seed-1 embedding, marker); top to bottom on the dot plots
ROWS = [
    ("Rotación", "#eda100", "Rotación (pretexto)", "P_rot_s1", "o"),
    ("BYOL", "#eb6834", "BYOL", "P_byol_s1", "o"),
    ("VICReg", "#2a78d6", "VICReg", "P_vicreg_s1", "o"),
    ("DINOv2", "#1baf7a", "DINOv2", "A_geoph_s1", "o"),
    ("ImageNet sin SSL", IN_C, "sin SSL ImageNet", "in1k_init", "D"),
    ("MedicalNet sin SSL", MN_C, "sin SSL MedicalNet", "mn_init", "D"),
    ("Supervisado", SUP_C, "Supervisado", "P_sup_s1", "s"),
]
YPOS = [0, 1, 2, 3, 4.5, 5.5, 6.5]  # a gap between the SSL rows and the references


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("wrote", OUT / name, flush=True)


def t4() -> dict:
    return json.loads((S40 / "t4_eval.json").read_text(encoding="utf-8"))


def better(ci: dict | None, i: int) -> bool:
    """95 % CI of (model − ImageNet sin SSL) above 0 for measure ``i``."""
    return bool(ci) and "IN1k" in ci and ci["IN1k"][0][i] > 0


# ---------------------------------------------------------------- cubes and views
def fig_cubes() -> None:
    import plot_cube_inflation as pci

    d = pci.load(0)
    vol, roi, size, m = d["vol"], d["roi"], d["size"], d["margin"]
    cx, cy, cz = d["center"]["left"]
    (x0, y0, z0), (x1, y1, z1) = d["box"]
    views = [
        ("coronal", vol[:, cy, :].T, roi[:, cy, :].T, (0, 2), (x0, x1, z0, z1), ("left", "right")),
        ("axial", vol[:, :, cz].T, roi[:, :, cz].T, (0, 1), (x0, x1, y0, y1), ("left", "right")),
        ("sagital", vol[cx, :, :].T, roi[cx, :, :].T, (1, 2), (y0, y1, z0, z1), ("left",)),
    ]
    fig = plt.figure(figsize=(7.0, 1.95))
    w = 0.158
    for i, (name, img, lab, axes_, lim, sides) in enumerate(views):
        ax = fig.add_axes((0.005 + i * (w + 0.008), 0.04, w, 0.8))
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower")
        for label in (17, 53):
            ax.contour(lab == label, levels=[0.5], colors=[pci.HIPPO], linewidths=0.9)
        for side in sides:
            color = pci.LEFT if side == "left" else pci.RIGHT
            a, b = d["starts"][side][axes_[0]], d["starts"][side][axes_[1]]
            ax.add_patch(
                Rectangle(
                    (a - m - 0.5, b - m - 0.5),
                    d["extract"],
                    d["extract"],
                    fill=False,
                    edgecolor=color,
                    linewidth=0.8,
                    linestyle=":",
                )
            )
            ax.add_patch(
                Rectangle(
                    (a - 0.5, b - 0.5), size, size, fill=False, edgecolor=color, linewidth=1.8
                )
            )
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.set_title(name, fontsize=10, color=INK, pad=2)
        ax.axis("off")
    cv = pci.canvas(fig, (0.52, 0.0, 0.48, 0.98))
    cube, half = d["cube"], size // 2
    s, depth = 1.12, 0.62
    for i, (x, edge, title) in enumerate(
        (
            (0.38, pci.LEFT, "canal 1: hipocampo izq."),
            (2.36, pci.RIGHT, "canal 2: hipocampo der.\n(espejado)"),
        )
    ):
        c = cube[i]
        pci.textured_cube(
            cv, c[half].T, c[half:, :, -1], c[half:, -1, :].T, x, 0.42, s, depth, edge
        )
        cv.text(
            x + s / 2 + 0.12,
            2.02,
            title,
            ha="center",
            va="bottom",
            fontsize=9.5,
            color=edge,
            fontweight="bold",
            linespacing=1.1,
        )
        cv.annotate(
            "", (x + s, 0.3), (x, 0.3), arrowprops={"arrowstyle": "<->", "color": INK2, "lw": 0.8}
        )
        cv.text(
            x + s / 2, 0.24, "32 vóx. = 64 mm", ha="center", va="top", fontsize=8.5, color=INK2
        )
    save(fig, "cubos.pdf")


def fig_views() -> None:
    """Central sagittal slice of the probe input, three geo_photo views and one rotation."""
    import plot_views as pv
    import torch

    from t5_ssl.data.views3d import ROIEval3D
    from t5_ssl.models.pretext_module import _rotation_ops, apply_rotation

    cubes = np.load(ROOT / "data/roi3d/hippo_s32.npy", mmap_mode="r")
    cube = torch.from_numpy(np.asarray(cubes[0], dtype=np.float32))
    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)
    transform = pv.view_transform("geo_photo")
    images = {"vista_entrada": ROIEval3D(32)(cube)}
    for k in (1, 2, 3):
        images[f"vista_{k}"] = transform(cube)[0]
    images["vista_rotada"] = apply_rotation(images["vista_1"].unsqueeze(0), _rotation_ops(24)[5])[
        0
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, v in images.items():
        img = np.flipud(pv.sagittal(v)).clip(0, 1)
        plt.imsave(OUT / f"{name}.png", np.kron(img, np.ones((8, 8))), cmap="gray", vmin=0, vmax=1)
        print("wrote", OUT / f"{name}.png")


# ---------------------------------------------------------------- metrics
def dot_rows(
    ax, values: list[tuple[float | None, float, bool]], ref: float | None, xlim: tuple
) -> None:
    """``values`` per ROWS: (hollow CV value or None, filled test value, star)."""
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    if ref is not None:
        ax.axvline(ref, color=IN_C, ls=(0, (3, 2)), lw=0.9, zorder=1)
    for y, (label, color, _, _, marker), (cv, te, star) in zip(YPOS, ROWS, values, strict=True):
        if cv is not None:
            ax.plot(
                [cv, te], [y, y], color=color, lw=1.6, alpha=0.35, zorder=2, solid_capstyle="round"
            )
            ax.plot(cv, y, marker, ms=6.5, mfc="white", mec=color, mew=1.5, zorder=3)
        ax.plot(te, y, marker, ms=7.5, color=color, mec="white", mew=0.7, zorder=4)
        left = cv is not None and cv > te  # the number sits beside the filled (test) dot
        gap = (xlim[1] - xlim[0]) * 0.035
        ax.text(
            te - gap if left else max(te, cv or te) + gap,
            y,
            f"{te:.3f}" + ("*" if star else ""),
            va="center",
            ha="right" if left else "left",
            fontsize=8.6,
            color=INK,
            fontweight="bold" if star else "normal",
        )
    ax.set_xlim(*xlim)
    ax.set_ylim(YPOS[-1] + 0.6, -0.6)
    ax.set_yticks(YPOS, [r[0] for r in ROWS], fontsize=9.2)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8)


def fig_metrics() -> None:
    q1 = t4()["q1"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.85), sharey=True)
    for k, (ax, name) in enumerate(zip(axes, ("AUROC", "AUPR", "F1-macro"), strict=True)):
        vals = [
            (q1[key]["v"][k], q1[key]["v"][3 + k], better(q1[key].get("ci"), 3 + k))
            for _, _, key, _, _ in ROWS
        ]
        allv = [v for row in vals for v in row[:2]]
        lo, hi = min(allv), max(allv)
        span = hi - lo
        dot_rows(
            ax, vals, q1["sin SSL ImageNet"]["v"][3 + k], (lo - 0.42 * span, hi + 0.36 * span)
        )
        ax.set_title(name, fontsize=10.5, fontweight="bold", color=INK)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            ms=7.5,
            color=INK2,
            mec="white",
            label="test (80 AD + 270 HC)",
        ),
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            ms=6.5,
            mfc="white",
            mec=INK2,
            mew=1.5,
            label="validación (CV, 120 AD + 404 HC)",
        ),
        Line2D([], [], color=IN_C, ls=(0, (3, 2)), label="ImageNet sin SSL (test)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.8,
        bbox_to_anchor=(0.5, -0.07),
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.6)
    save(fig, "metricas.pdf")


def md_better(cohort: str, q: dict) -> dict[str, bool]:
    """Stars of T4_RESULTADOS.md (CI of Δ vs ImageNet excludes 0), kept only when above it."""
    import plot_final_project as fp

    stars = fp.md_auroc_stars(cohort)
    ref = q["sin SSL ImageNet"][0]
    return {k: stars.get(k, False) and q[k][0] > ref for k in q}


def fig_external() -> None:
    """ADNI and BrainLat only (OASIS-3 test is on ``metricas``); ~2/3 of a column wide."""
    q4 = t4()["q4"]
    panels = []
    for cohort, title, n in (
        ("ADNI AD vs HC", "ADNI", "73 AD + 248 HC"),
        ("BrainLat AD vs HC", "BrainLat", "189 AD + 109 HC"),
    ):
        q = q4[cohort]
        st = md_better(cohort, q)
        panels.append(
            (
                title,
                n,
                [(None, q[key][0], st[key]) for _, _, key, _, _ in ROWS],
                q["sin SSL ImageNet"][0],
            )
        )
    allv = [v[1] for p in panels for v in p[2]]
    xlim = (min(allv) - 0.01, max(allv) + 0.05)
    fig, axes = plt.subplots(1, 2, figsize=(4.75, 2.55), sharey=True)
    for ax, (title, n, vals, ref) in zip(axes, panels, strict=True):
        dot_rows(ax, vals, ref, xlim)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, pad=15)
        ax.text(
            0.5,
            1.025,
            n,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=INK2,
        )
        ax.set_xlabel("AUROC", fontsize=8.6, color=INK2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "externos.pdf")


# ---------------------------------------------------------------- latent space and occlusion
def fig_tsne() -> None:
    import t4_tsne as tt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    names = [
        ("in1k_init", "ImageNet\nsin SSL"),
        ("P_rot_s1", "Rotación"),
        ("P_byol_s1", "BYOL"),
        ("P_vicreg_s1", "VICReg"),
        ("A_geoph_s1", "DINOv2"),
        ("P_sup_s1", "Supervisado"),
    ]
    idx, group, cohort = tt.points()
    fig, axes = plt.subplots(2, len(names), figsize=(7.0, 2.75))
    for col, (name, title) in enumerate(names):
        emb = tt.te.Emb(name)
        x = np.clip(StandardScaler().fit_transform(emb.x[emb.rows(idx)]), -5, 5)
        xy = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(
            PCA(50, random_state=0).fit_transform(x)
        )
        for g, c, z in (("otro", OTHER_C, 1), ("HC", HC_C, 2), ("AD", AD_C, 3)):
            sel = group == g
            axes[0, col].scatter(
                *xy[sel].T, s=1.1, c=c, lw=0, alpha=0.8, zorder=z, rasterized=True
            )
        for c, color in tt.COHORT_C.items():
            sel = cohort == c
            axes[1, col].scatter(*xy[sel].T, s=1.1, c=color, lw=0, alpha=0.8, rasterized=True)
        axes[0, col].set_title(title, fontsize=9.5, color=INK, linespacing=1.0)
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color(GRID)
        print(name, "t-SNE done", flush=True)
    axes[0, 0].set_ylabel("diagnóstico", fontsize=9, color=INK2)
    axes[1, 0].set_ylabel("cohorte", fontsize=9, color=INK2)
    dot = {"marker": "o", "ls": "none", "ms": 5}
    h1 = [
        Line2D([], [], color=AD_C, label="AD", **dot),
        Line2D([], [], color=HC_C, label="HC", **dot),
        Line2D([], [], color=OTHER_C, label="otro dx", **dot),
    ]
    h2 = [
        Line2D(
            [],
            [],
            color=tt.COHORT_C[c],
            label=f"{tt.COHORT_NAME[c]} ({(cohort == c).sum()})",
            **dot,
        )
        for c in tt.COHORT_C
    ]
    fig.legend(
        handles=h1 + h2,
        loc="lower center",
        ncol=7,
        frameon=False,
        fontsize=8.4,
        bbox_to_anchor=(0.5, -0.06),
        handletextpad=0.2,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.3, w_pad=0.3)
    save(fig, "tsne.pdf")


def fig_occlusion() -> None:
    import t4_occlusion as to

    names = [
        ("in1k_init", "ImageNet"),
        ("P_rot_s1", "Rotación"),
        ("P_byol_s1", "BYOL"),
        ("P_vicreg_s1", "VICReg"),
        ("A_geoph_s1", "DINOv2"),
        ("P_sup_s1", "Supervisado"),
    ]
    missing = [n for n, _ in names if not (S40 / f"t4_occlusion_{n}.npy").is_file()]
    if missing:
        raise SystemExit(f"occlusion maps missing: {missing} (run t4_occlusion.py first)")
    stats = json.loads((S40 / "t4_occlusion.json").read_text(encoding="utf-8"))["maps"]
    d = np.load(S40 / "t4_effect_d.npy")
    primary = to.te.oasis_primary()
    z = np.load(to.te.exp_dir("s40_init") / "embeddings.npz", allow_pickle=True)
    cv_s, cv_y = [str(s) for s in z["cv_subjects"]], z["cv_y"].astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        template = to.clean_cubes([primary[s] for s in cv_s])[cv_y == 0].mean(0)
    y0 = int(np.unravel_index(np.abs(d[0]).argmax(), d[0].shape)[1])
    cut = lambda v: v[:, y0, :].T  # noqa: E731  coronal plane through the largest |d| (left cube)
    cols = [("HC promedio", None, ""), ("AD − HC\n(d de Cohen)", d, "")] + [
        (
            title,
            np.load(S40 / f"t4_occlusion_{n}.npy"),
            f"r = {stats[n]['pearson_r_vs_abs_d']:.2f}",
        )
        for n, title in names
    ]
    fig, axes = plt.subplots(1, len(cols), figsize=(7.0, 1.38))
    for ax, (title, data, note) in zip(axes, cols, strict=True):
        ax.imshow(cut(template[0]), cmap="gray", origin="lower")
        if data is not None:  # opacity follows the value: faint where nothing happens
            m = cut(data[0])
            signed = data is d
            lim = np.abs(m).max() if signed else np.percentile(data[0], 99.5)
            level = np.clip(np.abs(m) / lim, 0, 1)
            rgba = (
                plt.get_cmap("RdBu_r")((m / lim + 1) / 2)
                if signed
                else plt.get_cmap("YlOrRd")(0.35 + 0.65 * level)
            )
            rgba[..., 3] = 0.92 * level**0.9
            ax.imshow(rgba, origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=8.6, color=INK, linespacing=1.0, pad=2)
        ax.set_xlabel(note, fontsize=8.4, color=INK2, labelpad=2)
    fig.tight_layout(w_pad=0.25)
    save(fig, "oclusion.pdf")


FIGURES = {
    "cubos": fig_cubes,
    "vistas": fig_views,
    "metricas": fig_metrics,
    "externos": fig_external,
    "tsne": fig_tsne,
    "oclusion": fig_occlusion,
}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--only", nargs="*", choices=sorted(FIGURES), help="figures to draw (default: all)"
    )
    args = ap.parse_args()
    for name in args.only or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main()
