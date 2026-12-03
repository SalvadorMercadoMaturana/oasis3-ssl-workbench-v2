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
- ``curvas.pdf``: training curves of the four SSL methods, training and validation loss per
  epoch (mean of the 3 seeds, band = their range), from each run's ``metrics.csv``;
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
    """95 % CI of (model - ImageNet sin SSL) above 0 for measure ``i``."""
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
    for y, (_label, color, _, _, marker), (cv, te, star) in zip(YPOS, ROWS, values, strict=True):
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


def loss_curves(tag: str) -> dict[str, np.ndarray]:
    """Per-epoch loss of the 3 seeds of ``tag``: (3, epochs) arrays from each ``metrics.csv``.

    ``train`` is the epoch mean of the training loss (train mode, random views); ``val`` and
    ``trainval`` are the same objective in eval mode on fixed views, on the validation
    subjects and on 120 training subjects (``recipes.AUGMENTED_VALIDATION``).
    """
    import csv

    out: dict[str, list[np.ndarray]] = {"train": [], "val": [], "trainval": []}
    for seed in (1, 2, 3):
        (path,) = (S40 / f"runs/{tag}_s{seed}").glob("*/metrics.csv")
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for key, col in (
            ("train", "train/loss_epoch"),
            ("val", "val/loss"),
            ("trainval", "trainval/loss"),
        ):
            per_epoch = {int(r["epoch"]): float(r[col]) for r in rows if r.get(col)}
            out[key].append(np.array([per_epoch[e] for e in range(len(per_epoch))]))
    return {k: np.array(v) for k, v in out.items()}


def fig_curves() -> None:
    """Training curves of the four SSL methods (one panel each: their losses differ in scale).

    Each loss is the one drawn in its method card of the poster, so the panels carry only the
    method name; the legend (line styles, seed band, warm-up shading) is set in the poster.
    """
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.14))
    for ax, (label, color, _, emb, _) in zip(axes, ROWS[:4], strict=True):
        c = loss_curves(emb.removesuffix("_s1"))
        epochs = np.arange(1, c["train"].shape[1] + 1)
        ax.axvspan(0, 20, color="#efeee8", lw=0, zorder=0)
        for key, ls in (("train", "-"), ("val", (0, (3, 1.6)))):
            v = c[key]
            ax.fill_between(epochs, v.min(0), v.max(0), color=color, alpha=0.22, lw=0, zorder=1)
            ax.plot(epochs, v.mean(0), color=color, lw=1.5, ls=ls, zorder=2)
        if label == "Rotación":
            ax.set_yscale("log")
            ax.axhline(np.log(24), color=MUTED, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
            ax.text(
                99, np.log(24) / 1.6, "azar (ln 24)", ha="right", va="top", fontsize=7, color=MUTED
            )
            ax.set_ylim(3e-4, 6)
        ax.set_title(label, fontsize=9.5, fontweight="bold", color=INK, pad=3)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 50, 100])
        ax.set_xlabel("época", fontsize=7.5, labelpad=1)
        ax.tick_params(labelsize=7, length=2.5, pad=1.5)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.tight_layout(w_pad=0.9)
    save(fig, "curvas.pdf")


def fig_metrics() -> None:
    q1 = t4()["q1"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.22), sharey=True)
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
    fig, axes = plt.subplots(1, len(cols), figsize=(7.0, 1.14))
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


# ---------------------------------------------------------------- page 2: ingestion per cohort
COHORTS = [
    ("OASIS3", "OASIS-3"),
    ("ADNI", "ADNI"),
    ("BRAINLAT", "BrainLat"),
    ("LIFESPAN", "Lifespan"),
]
COHORT_C = {"OASIS3": "#257de0", "ADNI": "#f47230", "BRAINLAT": "#00b894", "LIFESPAN": "#f2a600"}
SATURATED = (-32768, 32767)  # int16 limits: voxels clipped when the file was written


def cohort_intensity() -> dict[str, dict]:
    """Per session of ``data/roi3d/hippo_s32``: cohort, group, raw brain intensity and QC value.

    Raw = the int16 MNI volume as the course delivered it (nonzero voxels = brain): median,
    1st and 99th percentiles and the fraction of voxels stuck at the int16 limits. QC = the
    deployed input check (``t5_ssl.evaluation.input_qc``: mean of the normalized left cube,
    accepted inside OASIS-3's range +-0.05). Cached in ``split_simple40/cohort_intensity.json``
    (one pass over the LMDB, ~2 min).
    """
    import csv

    from t5_ssl.evaluation import input_qc as qc

    path = S40 / "cohort_intensity.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    from t5_ssl.data.lmdb_store import open_lmdb, read_payload

    with (ROOT / "data/dementia/mni-dataset.csv").open(encoding="utf-8") as stream:
        rows = {r["idx"]: r for r in csv.DictReader(stream)}
    keys = json.loads((ROOT / "data/roi3d/hippo_s32.json").read_text(encoding="utf-8"))["idx"]
    accepted = qc.qc_range("hippo_s32")
    values = qc.cache_intensity("hippo_s32", keys)
    out = {"_qc": accepted}
    with open_lmdb(ROOT / "data/dementia/mni-dataset.lmdb").begin() as txn:
        for key, value in zip(keys, values, strict=True):
            payload = read_payload(txn, key)
            img = np.asarray(payload["image"])
            fg = img[img != 0]
            p1, p50, p99 = np.percentile(fg, [1, 50, 99])
            out[key] = {
                "study": rows[key]["study_name"],
                "group": rows[key]["group"],
                "age": float(rows[key]["age"] or "nan"),
                "has_roi": payload.get("roi") is not None,
                "p1": float(p1),
                "p50": float(p50),
                "p99": float(p99),
                "saturated": float(np.isin(img, SATURATED).mean()),
                "qc": float(value),
                "ok": bool(accepted["lo"] <= value <= accepted["hi"]),
            }
    path.write_text(json.dumps(out) + "\n", encoding="utf-8")
    return out


def ingest_examples(info: dict) -> list[tuple[str, str, str]]:
    """(key, row title, note) per row: one typical HC per cohort, then one QC-rejected scan.

    Typical = passes the QC, no saturated voxel, QC value closest to the cohort's median
    among its HC aged 65-80 (deterministic: no hand picking).
    """
    rows = []
    for study, name in COHORTS:
        cand = {
            k: d
            for k, d in info.items()
            if not k.startswith("_") and d["study"] == study and d["ok"] and d["saturated"] == 0
        }
        med = np.median([d["qc"] for d in cand.values()])
        hc = {k: d for k, d in cand.items() if d["group"] == "HC" and 65 <= d["age"] <= 80}
        key = min(hc, key=lambda k: (abs(hc[k]["qc"] - med), k))
        rows.append((key, name, f"HC, {hc[key]['age']:.0f} años"))
    bad = sorted(
        (
            k
            for k, d in info.items()
            if not k.startswith("_") and d["study"] == "ADNI" and not d["ok"]
        ),
        key=lambda k: (info[k]["qc"], k),
    )
    key = bad[len(bad) // 2]
    rows.append((key, "ADNI\nrechazada", f"AD, {info[key]['age']:.0f} años"))
    return rows


def fig_ingest() -> None:
    """One row per cohort: the MRI as delivered, its intensities, the normalized MRI, the cubes.

    Every cohort goes through the same steps (``t5_ssl.data.cubes``): p1-p99 of the brain
    voxels -> [0, 1] (``normalize_volume``), the same two fixed cube corners (centroid of the
    OASIS-3 training hippocampi), cache of 2 x 38^3, network input = central 2 x 32^3 with the
    right cube mirrored. The raw slices share one gray scale so the cohorts' scales show.
    """
    import pickle

    import lmdb

    from t5_ssl.data.normalization import normalize_volume

    info = cohort_intensity()
    meta = json.loads((ROOT / "data/roi3d/hippo_s32.json").read_text(encoding="utf-8"))
    cache = np.load(ROOT / "data/roi3d/hippo_s32.npy", mmap_mode="r")
    row_of = {k: i for i, k in enumerate(meta["idx"])}
    size, margin = meta["size"], (meta["extract"] - meta["size"]) // 2
    starts = {s: np.array(meta["cube_starts"][s]) + margin for s in ("left", "right")}
    y0 = int(starts["left"][1] + size // 2)  # coronal plane through the cube centers
    examples = ingest_examples(info)
    env = lmdb.open(str(ROOT / "data/dementia/mni-dataset.lmdb"), readonly=True, lock=False)
    fig, axes = plt.subplots(
        len(examples),
        5,
        figsize=(7.0, 1.22 * len(examples)),
        gridspec_kw={"width_ratios": [1.0, 1.35, 1.0, 0.72, 0.72]},
    )
    lim_x, lim_z = (6, 91), (2, 88)
    for r, (key, title, note) in enumerate(examples):
        with env.begin() as txn:
            img = np.asarray(pickle.loads(txn.get(key.encode("ascii")))["image"])
        d = info[key]
        raw = img[:, y0, :].T.astype(np.float32)
        ax = axes[r, 0]
        ax.imshow(raw, cmap="gray", vmin=0, vmax=1000, origin="lower")
        ax.set_xlim(*lim_x)
        ax.set_ylim(*lim_z)
        sat = np.isin(img[:, y0, :].T, SATURATED)
        if sat.any():  # saturated voxels in red over the slice
            rgba = np.zeros((*sat.shape, 4))
            rgba[sat] = (0.89, 0.29, 0.28, 0.75)
            ax.imshow(rgba, origin="lower", interpolation="nearest")
        # histogram of the brain voxels as delivered (shared axis)
        ax = axes[r, 1]
        fg = img[img != 0].astype(np.float32)
        bins = np.linspace(-150, 1500, 90)
        ax.hist(
            np.clip(fg, bins[0], bins[-1]), bins=bins, color=COHORT_C.get(d["study"], INK2), lw=0
        )
        for p in (d["p1"], d["p99"]):
            if p < bins[-1]:
                ax.axvline(p, color=INK, lw=0.9, ls=(0, (3, 1.5)))
        ax.set_yticks([])
        ax.set_xlim(bins[0], bins[-1])
        ax.tick_params(axis="x", labelsize=7, length=2, pad=1)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        text = f"mediana {d['p50']:.0f}\np99 {d['p99']:.0f}"
        if d["saturated"] > 0:
            share = d["saturated"] / max(float((img != 0).mean()), 1e-6)
            text = f"{100 * share:.0f} % del cerebro\nen 32767 (int16 saturado):\nsin anatomía"
        ax.text(
            0.98,
            0.95,
            text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.2,
            color=AD_C if d["saturated"] > 0 else INK2,
            linespacing=1.05,
        )
        # normalized slice and the two cubes
        vol = normalize_volume(img)
        ax = axes[r, 2]
        ax.imshow(vol[:, y0, :].T, cmap="gray", vmin=0, vmax=1, origin="lower")
        for side, color in (("left", "#2a78d6"), ("right", "#eb6834")):
            a, b = starts[side][0], starts[side][2]
            ax.add_patch(
                Rectangle((a - 0.5, b - 0.5), size, size, fill=False, edgecolor=color, lw=1.1)
            )
        ax.set_xlim(*lim_x)
        ax.set_ylim(*lim_z)
        cube = np.asarray(
            cache[
                row_of[key],
                :,
                margin : margin + size,
                margin : margin + size,
                margin : margin + size,
            ],
            dtype=np.float32,
        )
        for c, color in ((0, "#2a78d6"), (1, "#eb6834")):
            ax = axes[r, 3 + c]
            ax.imshow(cube[c][:, size // 2, :].T, cmap="gray", vmin=0, vmax=1, origin="lower")
            for side in ax.spines.values():
                side.set_color(color)
                side.set_linewidth(1.4)
        qc_color = INK2 if d["ok"] else AD_C
        axes[r, 4].text(
            1.06,
            0.5,
            f"QC {d['qc']:.2f}\n{'acepta' if d['ok'] else 'rechaza'}",
            transform=axes[r, 4].transAxes,
            ha="left",
            va="center",
            fontsize=7.4,
            color=qc_color,
            fontweight="bold",
            linespacing=1.1,
        )
        for c in (0, 2, 3, 4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(
            f"{title}\n{note}", fontsize=8.4, color=INK, linespacing=1.05, fontweight="bold"
        )
    for c, t in enumerate(
        (
            "tal como llega\n(int16, misma escala)",
            "intensidades del cerebro\n(-- p1 y p99)",
            "normalizada p1–p99\n→ [0, 1]",
            "cubo izq.\n32³",
            "cubo der.\n(espejado)",
        )
    ):
        axes[0, c].set_title(t, fontsize=8.2, color=INK, linespacing=1.05, pad=3)
    axes[-1, 1].set_xlabel("intensidad cruda", fontsize=7.5, labelpad=1)
    fig.tight_layout(h_pad=0.35, w_pad=0.25)
    fig.subplots_adjust(right=0.9)
    save(fig, "ingesta_cohortes.pdf")


def fig_qc() -> None:
    """Before / after normalization: raw brain median and QC value of every session, per cohort."""
    info = cohort_intensity()
    accepted = info["_qc"]
    data = [d for k, d in info.items() if not k.startswith("_")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.75), sharey=True)
    rng = np.random.default_rng(0)
    for i, (study, _name) in enumerate(COHORTS):
        ds = [d for d in data if d["study"] == study]
        y = i + rng.uniform(-0.28, 0.28, len(ds))
        ok = np.array([d["ok"] for d in ds])
        raw = np.array([d["p50"] for d in ds])
        q = np.array([d["qc"] for d in ds])
        for ax, v in ((axes[0], raw), (axes[1], q)):
            ax.scatter(v[ok], y[ok], s=1.6, c=COHORT_C[study], lw=0, alpha=0.6, rasterized=True)
            ax.scatter(v[~ok], y[~ok], s=3.5, c=AD_C, lw=0, marker="x", rasterized=True)
        n_bad = int((~ok).sum())
        axes[1].text(
            1.0,
            i,
            f"{len(ds)} ses." + (f"\n{n_bad} fuera" if n_bad else ""),
            transform=axes[1].get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=7.4,
            color=AD_C if n_bad else INK2,
            linespacing=1.05,
        )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("mediana del cerebro, intensidad cruda (log)", fontsize=8)
    axes[0].set_title("antes: cada cohorte en su escala", fontsize=9, color=INK)
    axes[1].axvspan(accepted["lo"], accepted["hi"], color="#e6efe0", lw=0, zorder=0)
    axes[1].set_xlabel("media del cubo normalizado (estadístico del QC)", fontsize=8)
    axes[1].set_title("después de p1–p99: misma escala", fontsize=9, color=INK)
    axes[1].text(
        accepted["lo"] + 0.01,
        3.55,
        "rango aceptado (OASIS-3 ± 0.05)",
        fontsize=7,
        color="#4f7a3a",
        va="bottom",
    )
    axes[0].set_yticks(range(len(COHORTS)), [n for _, n in COHORTS], fontsize=8.6)
    axes[0].set_ylim(3.75, -0.6)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=7.2, length=2, pad=1)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=1.2)
    fig.subplots_adjust(right=0.92)
    save(fig, "qc_cohortes.pdf")


# ---------------------------------------------------------------- page 2: latent space per cohort
TSNE_NAMES = [
    ("in1k_init", "ImageNet\nsin SSL"),
    ("P_rot_s1", "Rotación"),
    ("P_byol_s1", "BYOL"),
    ("P_vicreg_s1", "VICReg"),
    ("A_geoph_s1", "DINOv2"),
    ("P_sup_s1", "Supervisado"),
]


def tsne_xy(name: str, idx: list[str]) -> np.ndarray:
    """t-SNE of one frozen encoder over ``idx`` (as fig_tsne), cached in split_simple40/tsne/."""
    import hashlib

    import t4_tsne as tt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    tag = hashlib.sha1("".join(idx).encode()).hexdigest()[:10]
    path = S40 / "tsne" / f"{name}_{tag}.npy"
    if path.is_file():
        return np.load(path)
    emb = tt.te.Emb(name)
    x = np.clip(StandardScaler().fit_transform(emb.x[emb.rows(idx)]), -5, 5)
    xy = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(
        PCA(50, random_state=0).fit_transform(x)
    )
    path.parent.mkdir(exist_ok=True)
    np.save(path, xy)
    return xy


def fig_tsne_cohorts(
    names: list[tuple[str, str]] | None = None, out: str = "tsne_cohortes.pdf"
) -> None:
    """One t-SNE per encoder over all cohorts; row 1 colors the cohort, then one row per cohort.

    In the cohort rows the other cohorts stay as a gray background and the cohort's own
    subjects are colored by diagnosis, so no cohort hides another. Points: one session per
    subject (OASIS-3 of split_simple40L, ADNI / BrainLat / Lifespan after the input QC).
    The corner number is the AD vs HC AUROC of that cohort (test for OASIS-3, the OASIS-3
    probe without retraining for ADNI and BrainLat).
    """
    import t4_tsne as tt

    names = names or TSNE_NAMES
    idx, group, cohort = tt.points()
    q = t4()
    label_of = {r[3]: r[2] for r in ROWS}
    auc_of = {}
    for name, _ in names:
        key = label_of.get(name)
        if key is None:
            continue
        auc_of[(name, "OASIS3")] = q["q1"][key]["v"][3]
        auc_of[(name, "ADNI")] = q["q4"]["ADNI AD vs HC"][key][0]
        auc_of[(name, "BRAINLAT")] = q["q4"]["BrainLat AD vs HC"][key][0]
    rows = [("all", "todas\n(color = cohorte)")] + [(c, n) for c, n in COHORTS]
    fig, axes = plt.subplots(len(rows), len(names), figsize=(7.0, 1.0 * len(rows) + 0.35))
    bg = "#e2e1da"
    for col, (name, title) in enumerate(names):
        xy = tsne_xy(name, idx)
        for r, (c, _) in enumerate(rows):
            ax = axes[r, col]
            if c == "all":
                order = np.random.default_rng(0).permutation(
                    len(xy)
                )  # no cohort drawn last on top
                ax.scatter(
                    *xy[order].T,
                    s=0.9,
                    c=[COHORT_C[k] for k in cohort[order]],
                    lw=0,
                    alpha=0.8,
                    rasterized=True,
                )
            else:
                sel = cohort == c
                ax.scatter(*xy[~sel].T, s=0.6, c=bg, lw=0, rasterized=True)
                for g, color, z in (("otro", "#8d8b83", 2), ("HC", HC_C, 3), ("AD", AD_C, 4)):
                    m = sel & (group == g)
                    ax.scatter(
                        *xy[m].T, s=1.6, c=color, lw=0, alpha=0.9, zorder=z, rasterized=True
                    )
                if (name, c) in auc_of:
                    ax.text(
                        0.03,
                        0.04,
                        f"{auc_of[(name, c)]:.2f}",
                        transform=ax.transAxes,
                        fontsize=7.2,
                        color=INK,
                        ha="left",
                        va="bottom",
                        fontweight="bold",
                    )
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color(GRID)
        axes[0, col].set_title(title, fontsize=8.8, color=INK, linespacing=1.0, pad=3)
        print(name, "t-SNE done", flush=True)
    for r, (c, label) in enumerate(rows):
        n = int((cohort == c).sum()) if c != "all" else len(idx)
        axes[r, 0].set_ylabel(
            f"{label}\n{n} sujetos" if c != "all" else label,
            fontsize=8,
            color=COHORT_C.get(c, INK),
            fontweight="bold",
            linespacing=1.05,
        )
    dot = {"marker": "o", "ls": "none", "ms": 4.5}
    handles = [Line2D([], [], color=COHORT_C[c], label=n, **dot) for c, n in COHORTS] + [
        Line2D([], [], color=AD_C, label="AD", **dot),
        Line2D([], [], color=HC_C, label="HC", **dot),
        Line2D([], [], color="#8d8b83", label="FTD / SCC", **dot),
        Line2D([], [], color=bg, label="otras cohortes", **dot),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=8,
        frameon=False,
        fontsize=7.6,
        bbox_to_anchor=(0.5, -0.005),
        handletextpad=0.15,
        columnspacing=0.8,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.25, w_pad=0.25)
    save(fig, out)


def fig_tsne_compact(names: list[tuple[str, str]] | None = None, out: str = "tsne.pdf") -> None:
    """Page-1 version of ``fig_tsne_cohorts``: rows = encoders, columns = all + each cohort."""
    import t4_tsne as tt

    names = names or [("in1k_init", "ImageNet\nsin SSL"), ("P_byol_s1", "BYOL")]
    idx, group, cohort = tt.points()
    q = t4()
    label_of = {r[3]: r[2] for r in ROWS}
    cols = [("all", "todas las cohortes")] + [(c, n) for c, n in COHORTS]
    fig, axes = plt.subplots(len(names), len(cols), figsize=(7.0, 1.22 * len(names) + 0.38))
    bg = "#e2e1da"
    for r, (name, title) in enumerate(names):
        xy = tsne_xy(name, idx)
        key = label_of.get(name)
        auc = {}
        if key:
            auc = {
                "OASIS3": q["q1"][key]["v"][3],
                "ADNI": q["q4"]["ADNI AD vs HC"][key][0],
                "BRAINLAT": q["q4"]["BrainLat AD vs HC"][key][0],
            }
        for c, (coh, _) in enumerate(cols):
            ax = axes[r, c]
            if coh == "all":
                order = np.random.default_rng(0).permutation(len(xy))
                ax.scatter(
                    *xy[order].T,
                    s=0.8,
                    c=[COHORT_C[k] for k in cohort[order]],
                    lw=0,
                    alpha=0.8,
                    rasterized=True,
                )
            else:
                sel = cohort == coh
                ax.scatter(*xy[~sel].T, s=0.5, c=bg, lw=0, rasterized=True)
                for g, color, z in (("otro", "#8d8b83", 2), ("HC", HC_C, 3), ("AD", AD_C, 4)):
                    m = sel & (group == g)
                    ax.scatter(
                        *xy[m].T, s=1.4, c=color, lw=0, alpha=0.9, zorder=z, rasterized=True
                    )
                if coh in auc:
                    ax.text(
                        0.03,
                        0.04,
                        f"AUROC {auc[coh]:.2f}",
                        transform=ax.transAxes,
                        fontsize=7,
                        color=INK,
                        fontweight="bold",
                    )
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color(GRID)
            if r == 0:
                ax.set_title(
                    cols[c][1],
                    fontsize=8.8,
                    color=COHORT_C.get(coh, INK),
                    pad=3,
                    fontweight="bold",
                )
        axes[r, 0].set_ylabel(title, fontsize=9, color=INK, linespacing=1.0, fontweight="bold")
    dot = {"marker": "o", "ls": "none", "ms": 4.5}
    handles = [Line2D([], [], color=COHORT_C[c], label=n, **dot) for c, n in COHORTS] + [
        Line2D([], [], color=AD_C, label="AD", **dot),
        Line2D([], [], color=HC_C, label="HC", **dot),
        Line2D([], [], color="#8d8b83", label="FTD / SCC", **dot),
        Line2D([], [], color=bg, label="otras cohortes", **dot),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=8,
        frameon=False,
        fontsize=7.6,
        bbox_to_anchor=(0.5, -0.01),
        handletextpad=0.15,
        columnspacing=0.8,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.25, w_pad=0.25)
    save(fig, out)


# ---------------------------------------------------------------- page 2: fine-tuning, no ImageNet
SSL4 = [
    ("rot", "Rotación", "#eda100"),
    ("byol", "BYOL", "#eb6834"),
    ("vicreg", "VICReg", "#2a78d6"),
    ("dino", "DINOv2", "#1baf7a"),
]
# (panel title, sin SSL label, supervised label, frozen SSL label, fine-tuning label) of t4_eval
STARTS = [
    (
        "Inicio ImageNet",
        "sin SSL ImageNet",
        "Supervisado",
        {"rot": "Rotación (pretexto)", "byol": "BYOL", "vicreg": "VICReg", "dino": "DINOv2"},
        {k: f"Fine-tuning {n}" for k, n, _ in SSL4},
    ),
    (
        "Inicio aleatorio (sin ImageNet)",
        "Pesos aleatorios (control)",
        "Supervisado desde cero",
        {k: f"{n} desde cero" for k, n, _ in SSL4},
        {k: f"Fine-tuning {n} desde cero" for k, n, _ in SSL4},
    ),
]
BASE_KEY = {
    "sin SSL ImageNet": "IN1k",
    "Pesos aleatorios (control)": "Aleatorio",
    "Supervisado": "Supervisado",
    "Supervisado desde cero": "Supervisado cero",
}


def ft_rows(start: tuple) -> list[tuple[str, str, str, str, str | None]]:
    """(t4 label, row text, color, marker, comparison base label) top to bottom."""
    _, nossl, sup, frozen, ft = start
    rows = [(nossl, "sin SSL (sonda)", IN_C, "D", None)]
    for key, name, color in SSL4:
        rows.append((frozen[key], f"{name}: sonda", color, "o", nossl))
        rows.append((ft[key], f"{name}: fine-tuning", color, "^", sup))
    rows.append((sup, "supervisado", SUP_C, "s", None))
    return rows


def fig_finetune(metric: int = 0, out: str = "finetune.pdf") -> None:
    """AUROC (``metric`` 0: AUROC, 1: AUPR, 2: F1) of the four ways to use each start.

    Per start (ImageNet, random): the frozen start + probe (sin SSL), each SSL encoder frozen
    + probe, each SSL encoder fine-tuned end to end with the supervised recipe, and the
    supervised recipe itself. Hollow = representative CV, filled = test; ensembles of 3
    seeds. * = 95 % CI of the paired bootstrap of (row - comparison) excludes 0 on test:
    frozen SSL vs its sin SSL, fine-tuning vs the supervised model of the same start.
    """
    q1 = t4()["q1"]
    name = ("AUROC", "AUPR", "F1-macro")[metric]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    allv = [
        q1[r[0]]["v"][k]
        for s in STARTS
        for r in ft_rows(s)
        if r[0] in q1
        for k in (metric, 3 + metric)
    ]
    lo, hi = min(allv), max(allv)
    xlim = (lo - 0.05 * (hi - lo) - 0.01, hi + 0.22 * (hi - lo) + 0.01)
    for ax, start in zip(axes, STARTS, strict=True):
        rows = ft_rows(start)
        ys = []
        y = 0.0
        for row in rows:
            ys.append(y)
            y += 1.0 if row[3] != "o" else 0.72  # frozen and fine-tuning of one method close
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        for yy, (label, _, color, marker, cmp) in zip(ys, rows, strict=True):
            if label not in q1:
                ax.text(xlim[0], yy, "  (pendiente)", va="center", fontsize=7, color=MUTED)
                continue
            cv, te = q1[label]["v"][metric], q1[label]["v"][3 + metric]
            ci = q1[label].get("ci", {}).get(BASE_KEY.get(cmp, ""), None)
            star = bool(ci) and (ci[0][3 + metric] > 0 or ci[1][3 + metric] < 0)
            ax.plot([cv, te], [yy, yy], color=color, lw=1.5, alpha=0.35, zorder=2)
            ax.plot(cv, yy, marker, ms=5.8, mfc="white", mec=color, mew=1.4, zorder=3)
            ax.plot(te, yy, marker, ms=6.8, color=color, mec="white", mew=0.6, zorder=4)
            ax.text(
                max(cv, te) + 0.03 * (xlim[1] - xlim[0]),
                yy,
                f"{te:.3f}" + ("*" if star else ""),
                va="center",
                fontsize=7.8,
                color=INK,
                fontweight="bold" if star else "normal",
            )
        ref = q1.get(start[1], {}).get("v")
        if ref:
            ax.axvline(ref[3 + metric], color=IN_C, ls=(0, (3, 2)), lw=0.9, zorder=1)
        sup = q1.get(start[2], {}).get("v")
        if sup:
            ax.axvline(sup[3 + metric], color=SUP_C, ls=(0, (1, 1.5)), lw=0.9, zorder=1)
        ax.set_yticks(ys, [r[1] for r in rows], fontsize=8.2)
        ax.set_ylim(ys[-1] + 0.6, -0.6)
        ax.set_xlim(*xlim)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_xlabel(name, fontsize=8.5, color=INK2, labelpad=1)
        ax.set_title(start[0], fontsize=9.8, fontweight="bold", color=INK, pad=4)
    handles = [
        Line2D([], [], marker="o", ls="none", ms=6.5, color=INK2, mec="white", label="test"),
        Line2D([], [], marker="o", ls="none", ms=5.5, mfc="white", mec=INK2, mew=1.3, label="CV"),
        Line2D([], [], marker="o", ls="none", ms=6, color=INK2, label="sonda congelada"),
        Line2D([], [], marker="^", ls="none", ms=6, color=INK2, label="fine-tuning"),
        Line2D([], [], color=IN_C, ls=(0, (3, 2)), label="sin SSL (test)"),
        Line2D([], [], color=SUP_C, ls=(0, (1, 1.5)), label="supervisado (test)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=7.6,
        bbox_to_anchor=(0.5, -0.02),
        handletextpad=0.3,
        columnspacing=1.0,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.8)
    save(fig, out)


# ---------------------------------------------------------------- page 2: label budgets
def budget_runs() -> dict[str, dict[str, list[float]]]:
    """Test AUROC per label fraction: frozen probes (CPU) and fine-tuning runs (B_*), by name.

    Frozen: ``label_budget_probes.json`` (scripts/4_evaluate/label_budget_probes.py), names of
    emb_all; fine-tuning: ``runs/B_<init>_s<k>/*/result.json`` (train_supervised.py
    --label-fractions). Keys ``"0.1"`` ... ``"1"``; each value lists the draws (seeds).
    """
    out: dict[str, dict[str, list[float]]] = {}
    probes = json.loads((S40 / "label_budget_probes.json").read_text(encoding="utf-8"))
    for name, per in probes.items():
        base = name.rsplit("_s", 1)[0] if name[-3:-1] == "_s" else name
        for f, draws in per.items():
            out.setdefault(f"probe:{base}", {}).setdefault(f, []).extend(d["auc"] for d in draws)
    for path in sorted((S40 / "runs").glob("B_*_s*/*/result.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        init = path.parts[-3].rsplit("_s", 1)[0].removeprefix("B_")
        for b in doc["budgets"]:
            out.setdefault(f"ft:{init}", {}).setdefault(f"{b['fraction']:g}", []).append(
                b["test_auc"]
            )
    return out


def fig_budget(out: str = "etiquetas.pdf") -> None:
    """Test AUROC vs % of the labels: rows = start (ImageNet, random), columns = probe / fine-tuning.

    Mean over the draws (frozen probes: 10 label draws x 3 seeds; fine-tuning: 3 draws, one per
    seed, the labeled subjects of the first 3 probe draws); bars = interquartile range of the draws.
    10 % = 12 AD + 12 HC of the 240 labeled CV subjects.
    """
    runs = budget_runs()
    fr = ["0.1", "0.2", "0.3", "0.5", "1"]
    x = np.array([10, 20, 30, 50, 100])
    panels = [
        [
            (
                "probe",
                "sonda congelada",
                [
                    ("in1k_init", "sin SSL ImageNet", IN_C, "--"),
                    ("mn_init", "MedicalNet sin SSL", MN_C, ":"),
                ],
                {"rot": "P_rot", "byol": "P_byol", "vicreg": "P_vicreg", "dino": "A_geoph"},
            ),
            (
                "ft",
                "fine-tuning",
                [("sup", "supervisado ImageNet", SUP_C, "--")],
                {k: f"f{k}" for k, _, _ in SSL4},
            ),
        ],
        [
            (
                "probe",
                "sonda congelada",
                [("in1k_random", "pesos aleatorios", IN_C, "--")],
                {k: f"S_{k}" for k, _, _ in SSL4},
            ),
            (
                "ft",
                "fine-tuning",
                [("rsup", "supervisado desde cero", SUP_C, "--")],
                {k: f"g{k}" for k, _, _ in SSL4},
            ),
        ],
    ]
    # one y scale for the four panels: the starts and the two uses compare at a glance
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.95), sharex=True, sharey=True)
    vals = []
    for r, row in enumerate(panels):
        for c, (kind, title, refs, keys) in enumerate(row):
            ax = axes[r, c]
            series = [(f"{kind}:{n}", lab, col, ls, "o") for n, lab, col, ls in refs]
            series += [(f"{kind}:{keys[k]}", n, col, "-", "o") for k, n, col in SSL4]
            for i, (key, lab, col, ls, mk) in enumerate(series):
                if key not in runs:
                    continue
                d = runs[key]
                m = np.array([np.mean(d[f]) if f in d else np.nan for f in fr])
                lo_ = np.array([np.percentile(d[f], 25) if f in d else np.nan for f in fr])
                hi_ = np.array([np.percentile(d[f], 75) if f in d else np.nan for f in fr])
                xx = x * (1 + 0.025 * (i - len(series) / 2))  # dodge
                ax.vlines(xx, lo_, hi_, color=col, lw=0.9, alpha=0.55)
                ax.plot(
                    xx,
                    m,
                    ls=ls,
                    marker=mk,
                    ms=3.6,
                    color=col,
                    lw=1.4 if ls == "-" else 1.2,
                    label=lab,
                    mec="white",
                    mew=0.4,
                )
                vals += list(lo_[np.isfinite(lo_)]) + list(hi_[np.isfinite(hi_)])
            ax.set_title(
                f"{('Inicio ImageNet', 'Inicio aleatorio')[r]} · {title}",
                fontsize=9.2,
                color=INK,
                fontweight="bold",
                pad=3,
            )
            ax.set_xscale("log")
            ax.set_xticks(x, [f"{v} %" for v in x])
            ax.minorticks_off()
            ax.tick_params(labelsize=7.5, length=2.5, pad=1.5)
            ax.grid(color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
        axes[r, 0].set_ylabel("AUROC test", fontsize=8.5, color=INK2)
    if vals:
        span = max(vals) - min(vals)
        axes[0, 0].set_ylim(min(vals) - 0.04 * span, max(vals) + 0.04 * span)
    for c in range(2):
        axes[1, c].set_xlabel("etiquetas usadas (de 120 AD + 120 HC)", fontsize=8, color=INK2)
    # one legend for the four panels: the SSL colors and the references of each start
    handles = [
        Line2D([], [], color=col, marker="o", ms=3.6, lw=1.4, mec="white", mew=0.4, label=n)
        for _, n, col in SSL4
    ]
    handles += [
        Line2D(
            [],
            [],
            color=IN_C,
            ls="--",
            lw=1.2,
            marker="o",
            ms=3.6,
            mec="white",
            mew=0.4,
            label="sin SSL (el inicio + sonda)",
        ),
        Line2D(
            [],
            [],
            color=MN_C,
            ls=":",
            lw=1.2,
            marker="o",
            ms=3.6,
            mec="white",
            mew=0.4,
            label="MedicalNet sin SSL",
        ),
        Line2D(
            [],
            [],
            color=SUP_C,
            ls="--",
            lw=1.2,
            marker="o",
            ms=3.6,
            mec="white",
            mew=0.4,
            label="supervisado (mismo inicio)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=7,
        frameon=False,
        fontsize=7.2,
        bbox_to_anchor=(0.5, -0.01),
        handlelength=1.9,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=0.8, w_pad=0.8)
    save(fig, out)


FIGURES = {
    "cubos": fig_cubes,
    "vistas": fig_views,
    "curvas": fig_curves,
    "metricas": fig_metrics,
    "externos": fig_external,
    "tsne": fig_tsne_compact,  # by cohort since 2026-12-03 (fig_tsne: the old diagnosis/cohort rows)
    "oclusion": fig_occlusion,
    "ingesta": fig_ingest,
    "qc": fig_qc,
    "tsne_cohortes": fig_tsne_cohorts,
    "finetune": fig_finetune,
    "etiquetas": fig_budget,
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
