#!/usr/bin/env python
"""t-SNE of the latent space of each method's frozen encoder, AD vs HC (fold 0 = split_deploy).

    python scripts/5_reports/plot_tsne_methods.py [--seed 1]

The encoders of docs/figures_final/metricas.png on fold 0 (50 epochs; report_outer5 sources):
rotation pretext, VICReg, DINOv2 and BYOL (ConvNeXt-T 3D, hippocampal pair 2x32^3) and the
frozen ImageNet start (sin SSL). The 200-epoch runs saved no weights or embeddings, and the
fully supervised runs no embeddings, so neither can be drawn.

Points: the 472 AD/HC subjects with saved embeddings (``embeddings.npz``): the 294
labeled, age-matched subjects the probe trains on (147 AD + 147 HC) and the 178 test
subjects (41 AD + 137 HC). Embeddings are standardized with the labeled subjects'
statistics as the probe does, reduced to 50 PCA components, then t-SNE (perplexity 30).
No label is used to build the map; colours are drawn on top. Under each panel: the frozen
probe's test AUROC (protocol v2, same seed) and a label-free-map check, the AUROC of the
AD fraction among each subject's 15 nearest neighbours in the 768-d space (leave one out).
Writes ``campaign_ssl3d_runpod/figures/tsne_metodos.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_outer5 as r5  # noqa: E402

from t5_ssl import reporting as base  # noqa: E402
from t5_ssl.evaluation import protocol_v2 as pp  # noqa: E402

plt = base.plt
INK, INK2, MUTED = base.INK, base.INK2, base.MUTED
AD_C, HC_C = "#e34948", "#6250d6"  # the validated AD/HC pair of present_final.py
PRETEXT = ("pretext_tune", "pretext_rot24_h2048__geo__bbconvnext_tiny__roi32")
METHODS = [
    ("pretext", "Rotación", "24 clases", "#e87ba4"),
    ("vicreg", "VICReg", "geo", "#2a78d6"),
    ("dino_cnx", "DINOv2", "elastic", "#1baf7a"),
    ("byol", "BYOL", "noise", "#eb6834"),
    ("init_cnx", "Sin SSL", "ImageNet congelado", "#9c9a92"),
]


def load(key: str, seed: int) -> tuple[dict, dict]:
    root, tag, name = r5.fold_source(key, 0, PRETEXT if key == "pretext" else None)
    run = root / tag / f"{name}_s{seed}"
    z = np.load(run / "embeddings.npz", allow_pickle=False)
    docs = [d for d in pp.load_runs(root, tag, name) if d.get("seed") == seed]
    return {k: z[k] for k in z.files}, (docs[0] if docs else {})


def knn_auroc(x: np.ndarray, y: np.ndarray, k: int = 15) -> float:
    """AUROC of the AD fraction among each point's k nearest neighbours (itself excluded)."""
    idx = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)
    return pp.auc(y, y[idx[:, 1:]].mean(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    fig, axes = plt.subplots(1, len(METHODS), figsize=(23, 5.9))
    reference = None
    for ax, (key, name, sub, color) in zip(axes, METHODS, strict=True):
        z, doc = load(key, args.seed)
        subjects = list(z["cv_subjects"]) + list(z["test_subjects"])
        if reference is None:
            reference = subjects
        elif subjects != reference:
            raise ValueError(f"{key}: different subjects than {METHODS[0][0]}")
        lab, test = z["cv_x"].astype(np.float64), z["test_x"].astype(np.float64)
        mu, sd = lab.mean(0), lab.std(0) + 1e-6
        x = (np.concatenate([lab, test]) - mu) / sd
        y = np.concatenate([z["cv_y"], z["test_y"]]).astype(int)
        is_test = np.r_[np.zeros(len(lab), bool), np.ones(len(test), bool)]
        emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(
            PCA(n_components=50, random_state=0).fit_transform(x)
        )
        for mask, size, alpha, edge in (
            (~is_test, 16, 0.45, "none"),
            (is_test, 30, 0.95, "white"),
        ):
            for cls, c in ((0, HC_C), (1, AD_C)):
                sel = mask & (y == cls)
                ax.scatter(
                    emb[sel, 0],
                    emb[sel, 1],
                    s=size,
                    color=c,
                    alpha=alpha,
                    edgecolors=edge,
                    linewidths=0.5,
                    zorder=3 if cls else 2,
                )
        auc = doc.get("test", {}).get("auc")
        ax.set_title(
            f"{name} · {sub}",
            fontsize=12,
            fontweight="bold",
            color=base.INK if key == "init_cnx" else color,
        )
        ax.text(
            0.5,
            -0.06,
            (f"sonda, AUROC test {auc:.3f}" if auc is not None else "")
            + f"   ·   15 vecinos, AUROC {knn_auroc(x, y):.3f}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.5,
            color=INK2,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(base.BASE)
        print(f"{name:8s} test AUROC {auc}  kNN AUROC {knn_auroc(x, y):.3f}")
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=8,
            color=c,
            markeredgecolor="white",
            label=f"{lab_} · test",
        )
        for c, lab_ in ((AD_C, "AD"), (HC_C, "HC"))
    ]
    handles += [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=6,
            color=c,
            alpha=0.45,
            label=f"{lab_} · etiquetados (entrenan la sonda)",
        )
        for c, lab_ in ((AD_C, "AD"), (HC_C, "HC"))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10.5)
    fig.suptitle(
        "Espacio latente de cada encoder congelado (t-SNE, sin usar etiquetas) · pliegue "
        f"0, semilla {args.seed}, 50 épocas · 472 sujetos: 294 etiquetados (147 AD + 147 "
        "HC, emparejados por edad) + 178 de test (41 AD + 137 HC)",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.93), w_pad=1.5)
    out = base.FIGURES / "tsne_metodos.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
