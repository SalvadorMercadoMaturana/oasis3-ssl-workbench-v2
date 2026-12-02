#!/usr/bin/env python
"""The 200-epoch runs next to the EL7006 course report: t-SNE and SSL training curves.

    python scripts/5_reports/plot_el7006_compare.py --pdf "C:/.../Informe_EL7006 (2).-2025.pdf"

EL7006 (U. de Chile, spring 2025) asked the same OASIS-3 HC vs AD question with 2D slices
(3 planes x 3 heights) and ResNet-18 / ViT-S from ImageNet: BYOL, DINOv2 and pseudo-label
pretext tasks (RotNet, FlipNet, LocNet). Its figures are cropped from the PDF (pdftoppm) into
``epochs200/final/el7006/ref`` and drawn as images next to ours; nothing is re-plotted from
them. Both outputs are local (campaign_*/ is gitignored), so the report's figures are never
committed.

* ``metricas_vs_el7006.png``: test F1-macro (the report's only metric) on the 880 pooled
  outer5 test subjects, bars as in ep200_vs_supervisado.png (dots = the 5 test folds), next
  to the report's linear-probing results (frozen encoder + linear layer, as our probe): its
  best SSL model and its ImageNet baseline (mean ± sd of its 5 runs).
* ``tsne_vs_el7006.png``: top, the four frozen encoders after 200 epochs (fold 0 =
  split_deploy, runs ``ep200_f0w``, seed 1), t-SNE of the 472 AD/HC subjects as in
  plot_tsne_methods.py (labeled stats standardization, 50 PCA components, perplexity 30),
  coloured by diagnosis after the map is built. Bottom, the report's t-SNE of its BYOL
  embeddings at epochs 111 (the checkpoint it used), 125, 150 and 256 (every point a 2D
  slice, no diagnosis drawn).
* ``curvas_vs_el7006.png``: per method, our SSL loss over the 200 epochs (train epoch mean,
  the 120-subject train monitor and the 60 validation subjects, both in eval mode with fixed
  views) next to the report's closest curve: BYOL 300 epochs (its Fig. 9B), the DINO loss
  for three teacher temperatures (Fig. 11) and the pseudo-label pretext tasks (Fig. 10).
  The report trained no VICReg.

The 200-epoch runs saved their evaluated encoder (``encoder.pt``; the teacher for DINOv2)
but no embeddings, so the embeddings are computed here once and cached in
``el7006/embeddings_ep200_f0w.npz``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import report_epochs200_splits as r2  # noqa: E402

TAG = "ep200_f0w"
RUNS = r2.RUNS / TAG
OUT = r2.OUT / "el7006"
REF = OUT / "ref"
INK, MUTED, GRID, SURFACE = r2.INK, r2.MUTED, r2.GRID, r2.SURFACE
AD_C, HC_C = "#e34948", "#6250d6"  # the validated AD/HC pair of present_final.py
WARMUP = 40
# EL7006, Group task (HC vs AD), test, F1-macro per subject = mean probability over the
# subject's slices (its "Sujetos, Promedio" column), mean and sd of its 5 runs. Linear probing
# only (frozen encoder + linear layer), the protocol closest to ours: its best SSL model that
# way (RotNet; its BYOL gets 0.329, one class for every subject) and its ImageNet baseline.
EL7006_COLOUR, EL7006_LIGHT = "#e87ba4", "#f4bdd1"  # categorical slot 5 and a tint of it
EL7006_F1 = (
    ("RotNet 2D\n+ linear probing", 0.3424, 0.0266, EL7006_COLOUR),
    ("ImageNet 2D\n+ linear probing", 0.5883, 0.0264, EL7006_LIGHT),
)
# name: (page, x0, y0, x1, y1 in PDF points) = the image blocks of each figure in the report
CROPS = {
    "fig09b_byol300": (10, 306, 149, 519, 249),
    "fig10_pseudo": (10, 85, 506, 527, 636),
    "fig11_dino": (11, 216, 555, 396, 692),
    "tsne_e111": (27, 172, 71, 440, 241),
    "tsne_e125": (27, 172, 250, 440, 420),
    "tsne_e150": (27, 172, 429, 440, 599),
    "tsne_e256": (26, 172, 403, 440, 573),
}


def crop_report(pdf: Path, dpi: int = 300) -> None:
    """Render each figure region of the report to ``REF/<name>.png`` (once)."""
    exe = shutil.which("pdftoppm")
    if exe is None:
        raise SystemExit("pdftoppm (poppler / MiKTeX) is needed to crop the EL7006 figures")
    REF.mkdir(parents=True, exist_ok=True)
    k = dpi / 72
    for name, (page, x0, y0, x1, y1) in CROPS.items():
        if (REF / f"{name}.png").is_file():
            continue
        subprocess.run(
            [
                exe,
                "-png",
                "-r",
                str(dpi),
                "-f",
                str(page),
                "-l",
                str(page),
                "-x",
                str(round(x0 * k)),
                "-y",
                str(round(y0 * k)),
                "-W",
                str(round((x1 - x0) * k)),
                "-H",
                str(round((y1 - y0) * k)),
                "-singlefile",
                str(pdf),
                str(REF / name),
            ],
            check=True,
        )


def run_dir(method: str) -> Path:
    return RUNS / f"{r2.METHODS[method][0]}{r2.SUF}_s1"


def embed(method: str) -> dict[str, np.ndarray]:
    """Labeled (train + val) and test embeddings of one run's evaluated encoder."""
    import torch
    import train as entry

    from t5_ssl.data.views3d import probe_transform
    from t5_ssl.evaluation.embeddings import split_embeddings, train_val_embeddings
    from t5_ssl.train import build_backbone, build_datamodule

    saved = torch.load(run_dir(method) / "encoder.pt", map_location="cpu", weights_only=True)
    cfg = entry.compose(
        [o for o in saved["overrides"] if not o.startswith(("++log_root", "++run_name"))]
    )
    clean = probe_transform(cfg)
    dm = build_datamodule(cfg, clean, clean)
    dm.setup()
    encoder = build_backbone(cfg)
    encoder.load_state_dict(
        {k: v.float() if v.is_floating_point() else v for k, v in saved["state"].items()}
    )
    with torch.inference_mode():
        cv = train_val_embeddings(encoder.float().eval(), dm, clean)
        test = split_embeddings(encoder, dm, clean, "test")
    return {
        "cv_x": cv[0],
        "cv_y": np.asarray(cv[1]),
        "cv_subjects": np.array(cv[2]),
        "test_x": test[0],
        "test_y": np.asarray(test[1]),
        "test_subjects": np.array(test[2]),
    }


def embeddings() -> dict[str, dict[str, np.ndarray]]:
    cache = OUT / f"embeddings_{TAG}.npz"
    if cache.is_file():
        z = np.load(cache, allow_pickle=False)
        return {
            m: {k.split("|", 1)[1]: z[k] for k in z.files if k.startswith(m + "|")}
            for m in r2.METHODS
        }
    os.environ.setdefault("OASIS3_CSV", str(ROOT / "data/dementia/mni-dataset.csv"))
    os.chdir(ROOT)  # relative data / manifest paths in the configs
    out = {m: embed(m) for m in r2.METHODS}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"{m}|{k}": v for m, d in out.items() for k, v in d.items()})
    return out


def tsne_map(z: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """2-d map (labels unused), labels, test mask and the 15-neighbour AUROC in the full space."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.neighbors import NearestNeighbors

    from t5_ssl.evaluation import protocol_v2 as pp

    lab, test = z["cv_x"].astype(np.float64), z["test_x"].astype(np.float64)
    x = (np.concatenate([lab, test]) - lab.mean(0)) / (lab.std(0) + 1e-6)
    y = np.concatenate([z["cv_y"], z["test_y"]]).astype(int)
    is_test = np.r_[np.zeros(len(lab), bool), np.ones(len(test), bool)]
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(
        PCA(n_components=50, random_state=0).fit_transform(x)
    )
    idx = NearestNeighbors(n_neighbors=16).fit(x).kneighbors(x, return_distance=False)
    return emb, y, is_test, pp.auc(y, y[idx[:, 1:]].mean(1))


def probe_test(method: str) -> dict:
    import json

    doc = json.loads((run_dir(method) / "result.json").read_text(encoding="utf-8").splitlines()[0])
    return doc["protocol_v2"]["test"]


def image_panel(ax, name: str, title: str) -> None:
    import matplotlib.image as mpimg

    ax.imshow(mpimg.imread(REF / f"{name}.png"))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.set_title(title, fontsize=10, color=INK, loc="left")


def plot_tsne(emb_all: dict[str, dict[str, np.ndarray]], plt) -> None:
    fig, axes = plt.subplots(
        2, 4, figsize=(21, 10.6), facecolor=SURFACE, gridspec_kw={"height_ratios": [1.12, 1]}
    )
    for ax, method in zip(axes[0], r2.METHODS, strict=True):
        emb, y, is_test, knn = tsne_map(emb_all[method])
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
        t = probe_test(method)
        ax.set_title(
            f"Este trabajo · {method}, 200 épocas",
            fontsize=12,
            fontweight="bold",
            color=INK,
            loc="left",
        )
        ax.text(
            0.5,
            -0.04,
            f"sonda: AUROC test {t['auc']:.3f} · F1-macro {t['f1_macro']:.3f}"
            f"   ·   15 vecinos: AUROC {knn:.3f}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9.5,
            color=MUTED,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(SURFACE)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)
        print(f"{method:9s} test AUROC {t['auc']:.3f} F1 {t['f1_macro']:.3f} kNN AUROC {knn:.3f}")
    for ax, (name, title) in zip(
        axes[1],
        (
            ("tsne_e111", "EL7006 · BYOL ResNet-18 2D, época 111 (la que usaron)"),
            ("tsne_e125", "EL7006 · BYOL, época 125"),
            ("tsne_e150", "EL7006 · BYOL, época 150"),
            ("tsne_e256", "EL7006 · BYOL, época 256 (colapso)"),
        ),
        strict=True,
    ):
        image_panel(ax, name, title)
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=8,
            color=c,
            markeredgecolor="white",
            label=f"{lab} · test",
        )
        for c, lab in ((AD_C, "AD"), (HC_C, "HC"))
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
            label=f"{lab} · etiquetados (entrenan la sonda)",
        )
        for c, lab in ((AD_C, "AD"), (HC_C, "HC"))
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.005, 0.955),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.01,
        0.008,
        "Arriba: cada punto es un sujeto (472: 294 etiquetados emparejados por edad + 178 de test), "
        "encoder ConvNeXt-T 3D congelado sobre los dos hipocampos (2 × 32³), split_deploy, semilla 1; "
        "el mapa no usa etiquetas, el color se pinta encima.\nAbajo: figuras del informe EL7006 "
        "(Fig. 18 y Anexo F): cada punto es un corte 2D (miles por modelo), sólo BYOL, sin color por "
        "diagnóstico, a distintas épocas de un mismo entrenamiento de 300.",
        fontsize=9,
        color=MUTED,
        va="bottom",
    )
    fig.suptitle(
        "Espacio latente (t-SNE): los 4 modelos a 200 épocas frente al BYOL del informe EL7006",
        fontsize=13.5,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.92), h_pad=4.5)
    fig.savefig(OUT / "tsne_vs_el7006.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


STAGES = (
    ("train", "train (media de la época)", ":", 1.2),
    ("trainval", "train, 120 sujetos (modo eval)", "-", 1.8),
    ("val", "validación, 60 sujetos (modo eval)", "--", 1.8),
)
CURVE_ROWS = (
    (
        "BYOL",
        "fig09b_byol300",
        "EL7006 · BYOL ResNet-18 2D, 300 épocas (Fig. 9B); usaron la "
        "época 111 por colapso después de ~175",
    ),
    (
        "DINOv2",
        "fig11_dino",
        "EL7006 · DINOv2 ViT-S 2D, pérdida DINO con 3 temperaturas del "
        "maestro (Fig. 11; eje x = lotes)",
    ),
    (
        "Rotación",
        "fig10_pseudo",
        "EL7006 · pseudo-etiquetas ResNet-18 2D: FlipNet, RotNet, "
        "LocNet (Fig. 10; train y validación)",
    ),
    ("VICReg", None, "EL7006 no entrenó VICReg"),
)


def plot_curves(plt) -> None:
    from t5_ssl.evaluation import protocol_v2 as pp

    fig, axes = plt.subplots(
        len(CURVE_ROWS),
        2,
        figsize=(17, 4.0 * len(CURVE_ROWS)),
        facecolor=SURFACE,
        gridspec_kw={"width_ratios": [1, 1.25]},
    )
    for (method, ref, ref_title), (ax, ax_ref) in zip(CURVE_ROWS, axes, strict=True):
        doc = pp.load_runs(r2.RUNS, TAG, f"{r2.METHODS[method][0]}{r2.SUF}")[0]
        metrics = doc["training_metrics"]
        colour = r2.METHODS[method][1]
        r2.style(ax)
        ax.axvspan(0, WARMUP, color="#efeee9", lw=0, zorder=0)
        for stage, label, ls, lw in STAGES:
            s = metrics.get("train/loss_epoch" if stage == "train" else f"{stage}/loss")
            if s:
                ax.plot(
                    range(1, len(s) + 1),
                    s,
                    ls,
                    color=MUTED if stage == "train" else colour,
                    lw=lw,
                    label=label,
                )
        ax.set_xlim(0, 200)
        ax.set_xlabel("época", fontsize=9, color=MUTED)
        ax.set_ylabel("pérdida SSL", fontsize=9, color=MUTED)
        ax.set_title(
            f"Este trabajo · {method}, ConvNeXt-T 3D, 200 épocas",
            fontsize=10.5,
            color=INK,
            loc="left",
            fontweight="bold",
        )
        ax.legend(frameon=False, fontsize=8)
        if ref is None:
            ax_ref.axis("off")
            ax_ref.text(
                0.02,
                0.5,
                ref_title,
                fontsize=11,
                color=MUTED,
                va="center",
                transform=ax_ref.transAxes,
            )
        else:
            image_panel(ax_ref, ref, ref_title)
    fig.text(
        0.01,
        0.005,
        "Izquierda: pérdida de cada método (gris = calentamiento del lr, épocas 0-40); "
        "las escalas no se comparan entre métodos ni con el informe (otra pérdida, otra red, cortes 2D "
        "frente a volúmenes 3D). Derecha: figuras del informe EL7006 tal cual.",
        fontsize=9,
        color=MUTED,
        va="bottom",
    )
    fig.suptitle(
        "Curvas de entrenamiento SSL: este trabajo (200 épocas) frente al informe EL7006",
        fontsize=13.5,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.97), h_pad=2.5)
    fig.savefig(OUT / "curvas_vs_el7006.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def outer5_f1() -> list[tuple[str, str, bool, float, list[float]]]:
    """Test F1-macro on the 880 pooled outer5 test subjects (as REPORT.md) and per fold.

    Rows: (label, colour, hatched, pooled F1, F1 of each of the 5 folds). The supervised
    reference is the mean over its seeds, as in report_epochs200_splits.py.
    """
    from t5_ssl.evaluation import protocol_v2 as pp

    folds = r2.splits(TAG)["outer5"]["folds"]
    ages = [pp.session_ages(r2.manifest(f["k"])) for f in folds]

    def f1(docs: list[dict]) -> tuple[float, list[float]]:
        per = [r2.Scored([d], [a]).m["test_f1"] for d, a in zip(docs, ages, strict=True)]
        return r2.Scored(docs, ages).m["test_f1"], per

    sup = [r2.seed_docs(*f["sup"], r2.SUP) for f in folds]
    seeds = [f1([d[i] for d in sup]) for i in range(min(len(d) for d in sup))]
    rows = [
        (
            "Supervisado\n3D",
            "#5f6b73",
            True,
            float(np.mean([s[0] for s in seeds])),
            list(np.mean([s[1] for s in seeds], axis=0)),
        )
    ]
    for method, (_, colour) in r2.METHODS.items():
        rows.append(
            (method, colour, False, *f1([r2.ssl_doc(f["ssl"], method, 200) for f in folds]))
        )
    rows.append(("Sin SSL", "#c3c2b7", False, *f1([r2.seed1(*f["init"], r2.INIT) for f in folds])))
    return rows


def plot_metrics(plt) -> None:
    """metricas_vs_el7006.png: test F1-macro, ours (bars + fold dots) next to EL7006's two best."""
    ours = outer5_f1()
    fig, ax = plt.subplots(figsize=(11.5, 5.8), facecolor=SURFACE)
    r2.style(ax)
    xs_ours = [0.0, 1.2, 2.2, 3.2, 4.2, 5.4]
    xs_el = [7.0, 8.0]
    for x, (label, colour, hatched, value, per) in zip(xs_ours, ours, strict=True):
        if hatched:
            ax.bar(
                x,
                value,
                width=0.8,
                facecolor="white",
                edgecolor=colour,
                hatch="///",
                lw=1.4,
                zorder=2,
            )
        else:
            ax.bar(x, value, width=0.8, color=colour, edgecolor="white", lw=1.5, zorder=2)
        ax.scatter(
            x + np.linspace(-0.24, 0.24, len(per)), per, s=16, color=INK, zorder=4, linewidths=0
        )
        ax.text(
            x,
            max(value, *per) + 0.006,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=INK,
        )
        print(
            f"{label.replace(chr(10), ' '):18s} F1 test {value:.3f}  folds "
            + " ".join(f"{p:.3f}" for p in per)
        )
    for x, (label, value, sd, colour) in zip(xs_el, EL7006_F1, strict=True):
        ax.bar(x, value, width=0.8, color=colour, edgecolor="white", lw=1.5, zorder=2)
        ax.plot([x, x], [value - sd, value + sd], color=INK, lw=1.2, zorder=4)
        ax.text(
            x,
            value + sd + 0.01,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=INK,
        )
    ax.axvline(6.2, color=GRID, lw=1.2, ls=(0, (4, 3)))
    top = 0.95
    ax.set_ylim(0, top)
    ax.set_xlim(-0.6, 8.6)
    for xs, text in (
        (xs_ours, "Este trabajo · 3D, 200 épocas\ntest 880 sujetos (23 % AD)"),
        (xs_el, "Informe EL7006 · cortes 2D\ntest ~50 % AD"),
    ):
        ax.text(np.mean(xs), top - 0.008, text, ha="center", va="top", fontsize=10, color=INK)
    ax.set_xticks(
        xs_ours + xs_el, [r[0] for r in ours] + [r[0] for r in EL7006_F1], fontsize=9.5, color=INK
    )
    ax.set_ylabel("F1-macro en test (AD vs HC)", fontsize=10, color=MUTED)
    ax.set_title(
        "F1-macro en test con el encoder congelado + capa lineal: este trabajo frente al "
        "informe EL7006",
        fontsize=13,
        color=INK,
        loc="left",
        pad=12,
    )
    fig.text(
        0.01,
        0.01,
        "Puntos = cada uno de los 5 pliegues de test · línea = ± 1 desviación "
        "estándar de las 5 corridas del informe · rayado = encoder ajustado con etiquetas (sólo "
        "nuestro supervisado, de referencia)\nInforme: linear probing, como lo nuestro; su mejor "
        "SSL así es RotNet (su BYOL da 0,329: predice la misma clase para todos) · metodologías "
        "distintas: comparación gruesa",
        fontsize=8.5,
        color=MUTED,
        va="bottom",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "metricas_vs_el7006.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pdf", type=Path, help="the EL7006 report (needed until the crops exist)")
    args = ap.parse_args()
    if args.pdf is not None:
        crop_report(args.pdf)
    missing = [n for n in CROPS if not (REF / f"{n}.png").is_file()]
    if missing:
        raise SystemExit(f"missing EL7006 crops {missing}: pass --pdf")
    emb = embeddings()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"]})
    plot_metrics(plt)
    plot_tsne(emb, plt)
    plot_curves(plt)
    print("written:", *(OUT / f"{n}_vs_el7006.png" for n in ("metricas", "tsne", "curvas")))


if __name__ == "__main__":
    main()
