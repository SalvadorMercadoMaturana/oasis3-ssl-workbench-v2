"""Final figures of the project: the two SSL trainings on split_simple40 (CPU, from saved results).

    python scripts/5_reports/plot_final_project.py      ->  docs/figures_final/final_*.png
                                                        + split_simple40/CHECKPOINTS.md

The project trains the same four SSL methods twice with the same hyperparameters
(ConvNeXt-T 3D ImageNet-1k, ``geo_photo``, 100 epochs, 3 seeds):

- **training 1 (original)**: the hippocampal cube pair of each SSL session
  (``runs/P_rot``, ``P_byol``, ``P_vicreg``, ``A_geoph`` = DINOv2), 281 items per epoch;
- **training 2 (expanded base)**: each item draws its hippocampal pair or one of 19
  whole-brain sub-cube pairs of the same session, plus the T1 of 125 BraTS 2020 validation
  subjects (``runs/W_*``, ``++data.ssl_extra_cache``), 406 items per epoch.

Figures (only aggregate counts; numbers from ``t4_eval.json``, ``t4_brats.json``, each run's
``metrics.csv`` / ``protocol_v2_rep.json`` / ``probe_epoch050.json``):

- ``final_split.png``: subjects of split_simple40 and what each training, the probe, the CV
  and the test use;
- ``final_metricas_ad.png``: AD vs HC, CV and test AUROC / AUPR / F1-macro, ensemble of 3 seeds,
  both trainings, against the sin SSL baselines and the supervised model;
- ``final_metricas_externas.png``: ADNI and BrainLat with the OASIS-3 probe, and BraTS
  (tumor detection and grade);
- ``final_curvas_ssl.png``: SSL loss per epoch (train and validation subjects) and the probe's
  representative-CV AUROC at epochs 0, 50 and 100;
- ``final_checkpoints.png`` + ``CHECKPOINTS.md``: the exported encoders (``encoder.pt``) with
  their per-seed CV / test AUROC, size and SHA-256.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from t5_ssl import reporting as base  # noqa: E402
from t5_ssl.evaluation import protocol_v2 as pp  # noqa: E402

plt = base.plt
INK, INK2, MUTED, GRID = base.INK, base.INK2, base.MUTED, base.GRID
AD_C, HC_C, OTHER_C, BRATS_C = "#e34948", "#6250d6", "#c3c2b7", "#b08a3e"
STEP_C, GUIDE_C = "#5f6b73", "#e1e0d9"
REF_IN1K, REF_MN, REF_SUP = "#898781", "#0b0b0b", "#5f6b73"
CAMPAIGN = ROOT / "campaign_ssl3d_runpod"
S40 = CAMPAIGN / "split_simple40"
RUNS = S40 / "runs"
OUT = ROOT / "docs" / "figures_final"
# (key, label, color, training-1 prefix, training-2 prefix, t4 label original, t4 label expanded)
METHODS = [
    (
        "rot",
        "Rotación",
        "#eda100",
        "P_rot",
        "W_rot",
        "Rotación (pretexto)",
        "Rotación, base expandida",
    ),
    ("byol", "BYOL", "#eb6834", "P_byol", "W_byol", "BYOL", "BYOL, base expandida"),
    ("vicreg", "VICReg", "#2a78d6", "P_vicreg", "W_vicreg", "VICReg", "VICReg, base expandida"),
    ("dino", "DINOv2", "#1baf7a", "A_geoph", "W_dino", "DINOv2", "DINOv2, base expandida"),
]
T1_NAME, T2_NAME = "Entrenamiento 1 · original", "Entrenamiento 2 · base expandida"
SEEDS = (1, 2, 3)


def run_dir(tag: str) -> Path | None:
    found = sorted((RUNS / tag).glob("*/result.json"))
    return found[0].parent if found else None


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- split
def split_counts() -> dict:
    rows = list(csv.DictReader(open(S40 / "manifest.csv", encoding="utf-8")))
    age = {
        r["idx"]: float(r["age"])
        for r in csv.DictReader(open(ROOT / "data/dementia/mni-dataset.csv", encoding="utf-8"))
        if r["age"] not in ("", "nan")
    }
    pool = pp.pool_records(CAMPAIGN / "split_simple40L/manifest.csv")

    def subjects(pred) -> set[str]:
        return {r["subject"] for r in rows if pred(r)}

    def labeled(split: str, group: str) -> set[str]:
        return subjects(
            lambda r: r["split"] == split and r["labeled"] == "1" and r["group"] == group
        )

    only = subjects(lambda r: r["split"] == "train" and r["labeled"] == "0")
    blocks = {
        "test": (len(labeled("test", "AD")), len(labeled("test", "HC")), 0),
        "pool": (0, len({r["subject"] for r in pool}), 0),
        "val": (len(labeled("val", "AD")), len(labeled("val", "HC")), 0),
        "lab": (len(labeled("train", "AD")), len(labeled("train", "HC")), 0),
        "only": (0, 0, len(only)),
        "brats": (0, 0, 125),
    }
    ssl_rows = [r for r in rows if r["split"] == "train"]
    ages = {
        g: [
            age[r["idx"]]
            for r in rows
            if r["primary"] == "1" and r["labeled"] == "1" and r["group"] == g and r["idx"] in age
        ]
        for g in ("AD", "HC")
    }
    return {
        "n": blocks,
        "ssl_subjects": len({r["subject"] for r in ssl_rows}),
        "ssl_sessions": len(ssl_rows),
        "age": {g: (st.mean(v), st.stdev(v)) for g, v in ages.items()},
    }


def fig_split() -> None:
    d = split_counts()
    n = d["n"]
    order = ["test", "pool", "val", "lab", "only", "brats"]
    fig = plt.figure(figsize=(13.4, 7.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 80)
    ax.axis("off")
    test_ad, test_hc, _ = n["test"]
    cv_ad, cv_hc = n["val"][0] + n["lab"][0], n["val"][1] + n["lab"][1]
    ax.text(
        2,
        77.0,
        "Split simple 40 (OASIS-3) y los dos entrenamientos SSL",
        fontsize=16,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        2,
        72.4,
        f"Un solo split por sujeto. Test representativo: {test_ad} AD + {test_hc} HC "
        f"({test_ad / (test_ad + test_hc):.0%} AD), sorteado por tercil de edad × tercil de volumen "
        f"hipocampal dentro de cada clase.\nCV de la sonda 1:1 ({cv_ad} AD + {cv_hc} HC), leída a la "
        f"prevalencia real sumando {n['pool'][1]} HC sobrantes.\nLos dos entrenamientos usan los mismos "
        "sujetos de OASIS-3 y los mismos hiperparámetros; el segundo agrega subcubos de todo el cerebro y "
        "T1 de BraTS.",
        fontsize=9.4,
        color=INK2,
        va="center",
        linespacing=1.45,
    )
    x0, x1, bgap = 24.0, 98.0, 1.0
    total = sum(sum(n[k]) for k in order)
    scale = (x1 - x0 - bgap * (len(order) - 1)) / total
    edges, x = {}, x0
    for key in order:
        edges[key] = (x, x + sum(n[key]) * scale)
        x = edges[key][1] + bgap
    ybar = 62.0
    heads = [
        (("test", "test"), f"Test\n{test_ad + test_hc} sujetos", True),
        (("pool", "pool"), f"HC sobrantes del sorteo 1:1\n{n['pool'][1]} (pool de la CV)", False),
        (
            ("val", "lab"),
            f"Etiquetados (CV 1:1)\n{cv_ad + cv_hc} = {sum(n['lab'])} train + {sum(n['val'])} val",
            False,
        ),
        (("only", "only"), f"Solo SSL\n{n['only'][2]}", False),
        (("brats", "brats"), "BraTS 2020\nvalidación · 125", False),
    ]
    for (a, b), text, bold in heads:
        xa, xb = edges[a][0], edges[b][1]
        ax.text(
            (xa + xb) / 2,
            ybar + 4.6,
            text,
            fontsize=8.6,
            ha="center",
            va="center",
            color=INK,
            linespacing=1.35,
            fontweight="bold" if bold else "normal",
        )
    ax.text(2, ybar + 0.7, "Sujetos", fontsize=10.5, fontweight="bold", color=INK, va="center")
    ax.text(
        2, ybar - 1.3, f"{total - 125} OASIS-3 + 125 BraTS", fontsize=8.2, color=INK2, va="center"
    )
    for key in order:
        x = edges[key][0]
        colors = (AD_C, HC_C, BRATS_C if key == "brats" else OTHER_C)
        for count, color in zip(n[key], colors, strict=True):
            if not count:
                continue
            w = count * scale
            ax.add_patch(
                FancyBboxPatch(
                    (x, ybar - 1.9),
                    w,
                    3.8,
                    boxstyle="round,pad=0,rounding_size=0.3",
                    fc=color,
                    ec="white",
                    lw=1.0,
                )
            )
            if w >= 2.0:
                ax.text(
                    x + w / 2,
                    ybar,
                    str(count),
                    fontsize=8.4,
                    ha="center",
                    va="center",
                    fontweight="bold",
                    color="white" if color in (AD_C, HC_C, BRATS_C) else INK,
                )
            x += w
    small = {
        "val": ("val", sum(edges["val"]) / 2),
        "lab": ("train", sum(edges["lab"]) / 2),
        "only": ("otros dx, UNK\no mixtos", sum(edges["only"]) / 2),
        "brats": ("T1 sin etiqueta\nni segmentación", sum(edges["brats"]) / 2),
    }
    for text, xt in small.values():
        ax.text(
            xt, ybar - 2.5, text, fontsize=7.0, color=INK2, ha="center", va="top", linespacing=1.2
        )
    steps = [
        (
            "SSL · entrenamiento 1",
            "original · 281 ítems/época",
            [
                (
                    ("lab", "only"),
                    "fill",
                    f"cubo hipocampal 2 × 32³\n{d['ssl_subjects']} sujetos, {d['ssl_sessions']} sesiones",
                ),
                (("brats", "brats"), "out", "no entran"),
            ],
        ),
        (
            "SSL · entrenamiento 2",
            "base expandida · 406 ítems/época",
            [
                (
                    ("lab", "only"),
                    "fill",
                    "cubo hipocampal o 1 de 19 subcubos\ndel cerebro (hipocampo 1/20)",
                ),
                (("brats", "brats"), "fill", "18 subcubos\npor sujeto"),
            ],
        ),
        (
            "Sonda final",
            "regresión logística, encoder congelado",
            [(("val", "lab"), "fill", f"entrena la sonda · {cv_ad + cv_hc}")],
        ),
        (
            "Validación (CV)",
            "elegir modelos · 5 particiones × 5 rep.",
            [
                (
                    ("pool", "pool"),
                    "eval",
                    "solo se predicen\n(llevan la CV a la prevalencia real)",
                ),
                (("val", "lab"), "turns", "por turnos: 4/5 entrenan,\n1/5 se predice"),
            ],
        ),
        (
            "Test",
            "nota final, se mira una vez",
            [(("test", "test"), "eval", "la sonda final los predice")],
        ),
    ]
    y = ybar - 3.0
    for head, sub, spans in steps:
        y -= 7.4
        ax.text(2, y + 0.8, head, fontsize=10.5, fontweight="bold", color=INK, va="center")
        ax.text(2, y - 1.3, sub, fontsize=8.2, color=INK2, va="center")
        for (a, b), kind, text in spans:
            xa, xb = edges[a][0], edges[b][1]
            kw = {
                "fill": dict(fc=STEP_C, ec=STEP_C, lw=1.2),
                "turns": dict(fc="white", ec=STEP_C, lw=1.2, hatch="////"),
                "eval": dict(fc="white", ec=STEP_C, lw=1.4),
                "out": dict(fc="white", ec="#9c9a92", lw=1.1, ls=(0, (3, 2))),
            }[kind]
            ax.add_patch(
                FancyBboxPatch(
                    (xa, y - 2.4), xb - xa, 4.8, boxstyle="round,pad=0,rounding_size=0.5", **kw
                )
            )
            ax.text(
                (xa + xb) / 2,
                y,
                text,
                fontsize=7.4 if kind in ("out", "fill") else 8.2,
                ha="center",
                va="center",
                linespacing=1.25,
                zorder=5,
                color="white" if kind == "fill" else (INK2 if kind == "out" else INK),
                bbox=None
                if kind != "turns"
                else {"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none"},
            )
    for key in order:
        for xe in edges[key]:
            ax.plot(
                [xe, xe], [ybar - 2.0, y - 2.5], color=GUIDE_C, lw=0.8, ls=(0, (2, 2)), zorder=0
            )
    y -= 6.2
    items = [
        ("swatch", AD_C, "AD"),
        ("swatch", HC_C, "HC"),
        ("swatch", OTHER_C, "sin etiqueta usable"),
        ("swatch", BRATS_C, "BraTS (glioma, otro dataset)"),
        ("fill", STEP_C, "entrena con ellos"),
        ("turns", STEP_C, "por turnos"),
        ("eval", STEP_C, "solo se predicen"),
    ]
    lx = 2.0
    for kind, color, text in items:
        patch = (
            dict(fc=color, ec="none")
            if kind == "swatch"
            else {
                "fill": dict(fc=color, ec=color),
                "turns": dict(fc="white", ec=color, hatch="////"),
                "eval": dict(fc="white", ec=color, lw=1.3),
            }[kind]
        )
        ax.add_patch(
            FancyBboxPatch(
                (lx, y - 0.9),
                2.6 if kind != "swatch" else 1.8,
                1.8,
                boxstyle="round,pad=0,rounding_size=0.3",
                **patch,
            )
        )
        t = ax.text(
            lx + (3.3 if kind != "swatch" else 2.5), y, text, fontsize=8.6, color=INK, va="center"
        )
        fig.canvas.draw()
        box = t.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
        lx = box.x1 + 2.0
    (ad_m, ad_s), (hc_m, hc_s) = d["age"]["AD"], d["age"]["HC"]
    ax.text(
        2,
        y - 4.4,
        f"Edad (sesión primaria): AD {ad_m:.1f} ± {ad_s:.1f} años, HC {hc_m:.1f} ± {hc_s:.1f}. La sonda usa la "
        "sesión primaria; el SSL, todas las sesiones de sus sujetos (una por sujeto y época).\n"
        "Ningún sujeto de test ni del pool de la CV entra al SSL o a la sonda. Los 125 de BraTS son la partición de "
        "validación (sin segmentación); la evaluación de BraTS usa los 369 de training.",
        fontsize=8.0,
        color=INK2,
        va="center",
        style="italic",
        linespacing=1.5,
    )
    bottom = y - 7.0  # crop the unused canvas keeping the data-to-inch scale
    ax.set_ylim(bottom, 80)
    fig.set_size_inches(13.4, 7.6 * (80 - bottom) / 80)
    save(fig, "final_split.png")


# ---------------------------------------------------------------- metrics
def sig(ci: dict | None, ref: str, i: int) -> bool:
    if not ci or ref not in ci:
        return False
    lo, hi = ci[ref][0][i], ci[ref][1][i]
    return lo > 0 or hi < 0


def sig_rows(ci: list | None, i: int) -> bool:
    """``ci`` = [[lo...], [hi...]] (expanded − original): the interval excludes 0."""
    return bool(ci) and (ci[0][i] > 0 or ci[1][i] < 0)


def dot_panel(ax, rows: list[tuple], sup: tuple[str, float, bool], refs: dict, title: str) -> None:
    """One line per method: training 1 (filled dot) -> training 2 (hollow dot); the value axis
    does not start at 0, so dots instead of bars. ``rows`` = (label, color, v1, v2, star1, star2, dagger).
    """
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)

    def fmt(v: float, star: bool) -> str:
        return f"{v:.3f}" + ("*" if star else "")

    name, v, s = sup
    ax.plot(v, 0, marker="s", ms=7.5, color=REF_SUP, mec="white", mew=1.2, ls="none", zorder=4)
    ax.text(v, -0.3, fmt(v, s), ha="center", va="bottom", fontsize=7.2, color=INK)
    labels = [name]
    for y, (label, color, v1, v2, s1, s2, dag) in enumerate(rows, start=1):
        ax.plot(
            [v1, v2], [y, y], color=color, lw=2.2, alpha=0.45, solid_capstyle="round", zorder=2
        )
        ax.plot(v1, y, "o", ms=8.5, color=color, mec="white", mew=1.2, zorder=4)
        ax.plot(v2, y, "o", ms=8.5, mfc="white", mec=color, mew=2.0, zorder=4)
        ax.text(v1, y - 0.3, fmt(v1, s1), ha="center", va="bottom", fontsize=7.2, color=INK)
        ax.text(
            v2,
            y + 0.3,
            fmt(v2, s2) + ("†" if dag else ""),
            ha="center",
            va="top",
            fontsize=7.2,
            color=INK2,
        )
        labels.append(label)
    n = len(labels)
    allv = [v] + [r[2] for r in rows] + [r[3] for r in rows] + [r[0] for r in refs.values()]
    lo, hi = min(allv), max(allv)
    pad = max(0.01, 0.1 * (hi - lo))
    for k, (ref, (rv, color, ls)) in enumerate(refs.items()):
        ax.axvline(rv, color=color, ls=ls, lw=1.1, zorder=1)
        ax.text(
            rv,
            -0.62 - 0.3 * k,
            f"{ref} {rv:.3f}",
            ha="center",
            va="center",
            fontsize=6.8,
            color=color,
            zorder=5,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"},
        )
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(n - 0.45, -1.0)
    ax.set_yticks(range(n), labels, fontsize=8.8)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=7.6)
    ax.set_title(title, fontsize=9.8, fontweight="bold")


def legend_handles(dagger: bool = True) -> list:
    gray = "#7a7a7a"
    h = [
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            ms=8,
            color=gray,
            mec="white",
            label=T1_NAME + " (relleno)",
        ),
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            ms=8,
            mfc="white",
            mec=gray,
            mew=2,
            label=T2_NAME + " (hueco)",
        ),
        Line2D(
            [],
            [],
            marker="s",
            ls="none",
            ms=7.5,
            color=REF_SUP,
            mec="white",
            label="Supervisado (etiquetas AD/HC)",
        ),
        Line2D(
            [], [], color=REF_IN1K, ls="--", label="sin SSL: ImageNet congelado (punto de partida)"
        ),
        Line2D([], [], color=REF_MN, ls=":", label="sin SSL: MedicalNet congelado"),
    ]
    return h


def fig_metrics_ad() -> None:
    ev = json.loads((S40 / "t4_eval.json").read_text(encoding="utf-8"))
    q1, change = ev["q1"], ev["q1_expanded"]
    names = ["AUROC", "AUPR", "F1-macro"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4), sharey=True)
    for row, split in enumerate(("validación (CV representativa)", "test")):
        for col, metric in enumerate(names):
            i = row * 3 + col
            rows = [
                (
                    label,
                    color,
                    q1[o]["v"][i],
                    q1[e]["v"][i],
                    sig(q1[o].get("ci"), "IN1k", i),
                    sig(q1[e].get("ci"), "IN1k", i),
                    sig_rows(change[o]["ci"], i),
                )
                for _, label, color, _, _, o, e in METHODS
            ]
            refs = {
                "ImageNet": (q1["sin SSL ImageNet"]["v"][i], REF_IN1K, "--"),
                "MedicalNet": (q1["sin SSL MedicalNet"]["v"][i], REF_MN, ":"),
            }
            sup = (
                "Supervisado",
                q1["Supervisado"]["v"][i],
                sig(q1["Supervisado"].get("ci"), "IN1k", i),
            )
            dot_panel(axes[row, col], rows, sup, refs, f"{metric} · {split}")
    fig.suptitle(
        "AD vs HC con sonda congelada · ensamble de 3 semillas · CV 120 AD + 404 HC, test 80 AD + 270 HC\n"
        "* = IC 95 % del bootstrap pareado (2000) frente a ImageNet sin SSL excluye 0 · "
        "† = entrenamiento 2 distinto del 1 (IC 95 % de la diferencia excluye 0)",
        fontsize=10.5,
        color=INK,
        y=0.995,
    )
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8.6)
    fig.tight_layout(rect=(0, 0.045, 1, 0.94))
    save(fig, "final_metricas_ad.png")


def md_auroc_stars(cohort: str) -> dict[str, bool]:
    """``*`` on the AUROC cell of the ``**<cohort>**`` table in T4_RESULTADOS.md (Δ vs ImageNet CI)."""
    lines = (S40 / "T4_RESULTADOS.md").read_text(encoding="utf-8").splitlines()
    start = next(k for k, line in enumerate(lines) if line.startswith(f"**{cohort}**"))
    out = {}
    for line in lines[start + 1 :]:
        if line.startswith("**"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and not cells[0].startswith(("método", "---")):
            out[cells[0]] = cells[1].endswith("*")
    return out


def fig_metrics_external() -> None:
    ev = json.loads((S40 / "t4_eval.json").read_text(encoding="utf-8"))
    br = json.loads((S40 / "t4_brats.json").read_text(encoding="utf-8"))
    cols = br["_columns"]
    panels = []
    for cohort, title in (
        ("ADNI AD vs HC", "ADNI · AD vs HC"),
        ("BrainLat AD vs HC", "BrainLat · AD vs HC"),
    ):
        q, st_ = ev["q4"][cohort], md_auroc_stars(cohort)
        rows = [
            (label, color, q[o][0], q[e][0], st_[o], st_[e], False)
            for _, label, color, _, _, o, e in METHODS
        ]
        panels.append(
            (
                title,
                rows,
                ("Supervisado", q["Supervisado"][0], st_["Supervisado"]),
                {
                    "ImageNet": (q["sin SSL ImageNet"][0], REF_IN1K, "--"),
                    "MedicalNet": (q["sin SSL MedicalNet"][0], REF_MN, ":"),
                },
            )
        )
    for col, title in (
        ("det_auc_within", "BraTS · tumor con sonda\n(pares en la misma posición)"),
        ("anom_auc_within", "BraTS · tumor sin clasificador\n(kNN normativo)"),
        ("grade_auc", "BraTS · grado LGG vs HGG"),
    ):
        j = cols.index(col)

        def s(label: str) -> bool:
            ci = br[label].get("delta_ci")  # [lo, median, hi] of (label − ImageNet)
            return bool(ci) and (ci[0][j] > 0 or ci[2][j] < 0)

        rows = [
            (
                label,
                color,
                br[o]["point"][j],
                br[e]["point"][j],
                s(o),
                s(e),
                sig_rows(br["_expanded_vs_original"][o]["ci"], j),
            )
            for _, label, color, _, _, o, e in METHODS
        ]
        panels.append(
            (
                title,
                rows,
                (
                    "Supervisado",
                    br["Supervisado (AD vs HC)"]["point"][j],
                    s("Supervisado (AD vs HC)"),
                ),
                {
                    "ImageNet": (br["sin SSL ImageNet"]["point"][j], REF_IN1K, "--"),
                    "MedicalNet": (br["sin SSL MedicalNet"]["point"][j], REF_MN, ":"),
                },
            )
        )
    fig, axes = plt.subplots(1, 5, figsize=(19, 5.0), sharey=True)
    for ax, (title, rows, sup, refs) in zip(axes, panels, strict=True):
        dot_panel(ax, rows, sup, refs, title)
        ax.set_xlabel("AUROC", fontsize=8)
    fig.suptitle(
        "Fuera de OASIS-3 · ADNI (73 AD + 248 HC) y BrainLat (189 AD + 109 HC): sonda AD vs HC de OASIS-3 "
        "sin reentrenar · BraTS 2020: 369 gliomas, T1, pares de cubos en 18 posiciones\n"
        "* = IC 95 % del bootstrap pareado frente a ImageNet sin SSL excluye 0 · † = entrenamiento 2 distinto "
        "del 1 (calculado solo en BraTS)",
        fontsize=9.8,
        color=INK,
        y=0.995,
    )
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8.4)
    fig.tight_layout(rect=(0, 0.075, 1, 0.9))
    save(fig, "final_metricas_externas.png")


# ---------------------------------------------------------------- SSL curves
def losses(tag: str) -> tuple[np.ndarray, np.ndarray] | None:
    d = run_dir(tag)
    if d is None or not (d / "metrics.csv").is_file():
        return None
    rows = list(csv.DictReader(open(d / "metrics.csv", encoding="utf-8")))
    tr, va = {}, {}
    for r in rows:
        e = int(r["epoch"])
        if r.get("train/loss_epoch"):
            tr[e] = float(r["train/loss_epoch"])
        if r.get("val/loss"):
            va[e] = float(r["val/loss"])
    epochs = sorted(set(tr) & set(va))
    return np.array([tr[e] for e in epochs]), np.array([va[e] for e in epochs])


def probe_curve(tag: str) -> list[float] | None:
    d = run_dir(tag)
    if d is None:
        return None
    e50 = json.loads((d / "probe_epoch050.json").read_text(encoding="utf-8"))["protocol_v2"][
        "cv_rep"
    ]["auc"]
    e100 = json.loads((d / "protocol_v2_rep.json").read_text(encoding="utf-8"))["cv_rep"]["auc"]
    return [e50, e100]


def fig_curves() -> None:
    init = json.loads(
        next((RUNS / "s40_init").glob("*/protocol_v2_rep.json")).read_text(encoding="utf-8")
    )["cv_rep"]["auc"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), gridspec_kw={"height_ratios": [1.5, 1]})
    loss_name = {
        "rot": "entropía cruzada (24 rotaciones)",
        "byol": "2 − 2·cos (predictor vs objetivo)",
        "vicreg": "invarianza + varianza + covarianza",
        "dino": "DINO + iBOT + KoLeo",
    }
    for col, (key, label, color, p1, p2, *_) in enumerate(METHODS):
        ax = axes[0, col]
        base.style(ax)
        for prefix, kind in ((p1, "t1"), (p2, "t2")):
            curves = [losses(f"{prefix}_s{s}") for s in SEEDS]
            curves = [c for c in curves if c is not None]
            if not curves:
                continue
            n = min(len(c[0]) for c in curves)
            ep = np.arange(1, n + 1)
            for k, (ls, part) in enumerate((("-", "entrenamiento"), ("--", "validación"))):
                arr = np.array([c[k][:n] for c in curves])
                c_ = color if kind == "t1" else "#7a7a7a"
                ax.plot(ep, arr.mean(0), color=c_, ls=ls, lw=1.6 if kind == "t1" else 1.3)
                ax.fill_between(ep, arr.min(0), arr.max(0), color=c_, alpha=0.15, lw=0)
        if key == "rot":
            ax.set_yscale("log")
        ax.set_title(f"{label}\n{loss_name[key]}", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("época")
        if col == 0:
            ax.set_ylabel("pérdida SSL (media de 3 semillas, banda = mín–máx)")
        ax2 = axes[1, col]
        base.style(ax2)
        for prefix, kind in ((p1, "t1"), (p2, "t2")):
            pts = [probe_curve(f"{prefix}_s{s}") for s in SEEDS]
            pts = np.array([p for p in pts if p is not None])
            if not len(pts):
                continue
            c_ = color if kind == "t1" else "#7a7a7a"
            y = np.concatenate([[init], pts.mean(0)])
            ax2.plot(
                [0, 50, 100],
                y,
                color=c_,
                marker="o",
                ms=5,
                lw=1.6,
                ls="-" if kind == "t1" else "--",
            )
            for e, vals in zip((50, 100), pts.T, strict=True):
                ax2.scatter([e] * len(vals), vals, s=8, color=c_, alpha=0.6, zorder=3)
            ax2.text(103, y[-1], f"{y[-1]:.3f}", color=c_, fontsize=7.2, va="center")
        ax2.set_xticks([0, 50, 100])
        ax2.set_xlim(-6, 118)
        ax2.set_xlabel("época (0 = ImageNet, antes del SSL)")
        if col == 0:
            ax2.set_ylabel("AUROC CV representativa\n(sonda AD vs HC, por semilla)")
    handles = [
        Line2D([], [], color=INK, lw=1.6, label="color del método: " + T1_NAME),
        Line2D([], [], color="#7a7a7a", lw=1.3, label="gris: " + T2_NAME),
        Line2D([], [], color=INK2, ls="-", label="pérdida en los sujetos de entrenamiento"),
        Line2D(
            [],
            [],
            color=INK2,
            ls="--",
            label="pérdida en los 60 sujetos de validación (siempre el cubo hipocampal)",
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8.6)
    fig.suptitle(
        "Curvas SSL de los dos entrenamientos (100 épocas, 3 semillas por método)",
        fontsize=12,
        color=INK,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    save(fig, "final_curvas_ssl.png")


# ---------------------------------------------------------------- checkpoints
def checkpoint_rows() -> list[dict]:
    out = []
    groups = [(T1_NAME, label, f"{p1}_s{s}") for _, label, _, p1, _, *_ in METHODS for s in SEEDS]
    groups += [(T2_NAME, label, f"{p2}_s{s}") for _, label, _, _, p2, *_ in METHODS for s in SEEDS]
    groups += [("Supervisado (referencia)", "Supervisado", f"P_sup_s{s}") for s in SEEDS]
    for training, method, tag in groups:
        d = run_dir(tag)
        enc = d / "encoder.pt" if d else None
        if enc is None or not enc.is_file():
            continue
        result = json.loads((d / "result.json").read_text(encoding="utf-8"))
        proto = d / "protocol_v2_rep.json"
        doc = (
            json.loads(proto.read_text(encoding="utf-8"))
            if proto.is_file()
            else result.get("protocol_v2", {})
        )
        sha = hashlib.sha256(enc.read_bytes()).hexdigest()
        loss = losses(tag)
        history = result.get("history") or []
        final = (
            float(loss[0][-1])
            if loss is not None
            else float(history[-1]["train_loss"])
            if history and "train_loss" in history[-1]
            else None
        )
        out.append(
            {
                "training": training,
                "method": method,
                "tag": tag,
                "seed": int(tag[-1]),
                "path": enc.relative_to(ROOT).as_posix(),
                "mb": enc.stat().st_size / 2**20,
                "sha256": sha,
                "epochs": result.get("epochs"),
                "cv_auc": doc.get("cv_rep", {}).get("auc"),
                "test_auc": doc.get("test", {}).get("auc"),
                "final_loss": final,
            }
        )
    return out


def fig_checkpoints(rows: list[dict]) -> None:
    trainings = [T1_NAME, T2_NAME]
    methods = [m[1] for m in METHODS]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    vals = [r["cv_auc"] for r in rows if r["cv_auc"] is not None]
    vmin, vmax = min(vals), max(vals)
    cmap = plt.get_cmap("Blues")
    for ax, training in zip(axes, trainings, strict=True):
        ax.set_xlim(0, 3)
        ax.set_ylim(0, len(methods))
        ax.invert_yaxis()
        for i, m in enumerate(methods):
            for j, s in enumerate(SEEDS):
                r = next(
                    (
                        r
                        for r in rows
                        if r["training"] == training and r["method"] == m and r["seed"] == s
                    ),
                    None,
                )
                if r is None:
                    continue
                t = (r["cv_auc"] - vmin) / max(vmax - vmin, 1e-9)
                fc = cmap(0.15 + 0.6 * t)
                ax.add_patch(
                    FancyBboxPatch(
                        (j + 0.04, i + 0.06),
                        0.92,
                        0.88,
                        boxstyle="round,pad=0,rounding_size=0.05",
                        fc=fc,
                        ec="white",
                        lw=1.5,
                    )
                )
                ink = "white" if t > 0.6 else INK
                ax.text(
                    j + 0.5,
                    i + 0.36,
                    r["tag"],
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=ink,
                )
                ax.text(
                    j + 0.5,
                    i + 0.66,
                    f"CV {r['cv_auc']:.3f} · test {r['test_auc']:.3f}\n"
                    f"{r['mb']:.0f} MB · sha {r['sha256'][:8]}",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    color=ink,
                    linespacing=1.3,
                )
        ax.set_yticks([i + 0.5 for i in range(len(methods))], methods, fontsize=9)
        ax.set_xticks([j + 0.5 for j in range(3)], [f"semilla {s}" for s in SEEDS], fontsize=8.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(training, fontsize=10.5, fontweight="bold")
    sup = [r for r in rows if r["method"] == "Supervisado"]
    sup_txt = " · ".join(
        f"{r['tag']}: test {r['test_auc']:.3f}" for r in sup if r["test_auc"] is not None
    )
    fig.suptitle(
        f"Checkpoints obtenidos: {sum(r['method'] != 'Supervisado' for r in rows)} encoders SSL "
        "(encoder.pt, época 100) · color = AUROC de CV representativa de la propia corrida "
        "(más oscuro = mayor)",
        fontsize=10.5,
        color=INK,
        y=0.995,
    )
    fig.text(
        0.5,
        0.02,
        f"Más 3 supervisados de referencia ({sup_txt}). Rutas, tamaños y SHA-256 completos en "
        "campaign_ssl3d_runpod/split_simple40/CHECKPOINTS.md.",
        ha="center",
        fontsize=8.2,
        color=INK2,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    save(fig, "final_checkpoints.png")


def write_index(rows: list[dict]) -> None:
    lines = [
        "# Checkpoints de los dos entrenamientos (split_simple40)",
        "",
        "Generado por `scripts/5_reports/plot_final_project.py`. Cada `encoder.pt` es el encoder evaluado al "
        "final del entrenamiento (época 100), exportado por `train.py --export-encoder` en fp16 con las claves "
        "`overrides` (configuración Hydra para reconstruirlo), `role` y `state` (pesos); DINOv2 exporta el "
        "teacher EMA. Los supervisados vienen de `scripts/3_train/train_supervised.py --export-encoder` (mismo "
        "formato más la cabeza y la calibración). Se cargan con `scripts/4_evaluate/reeval_deploy.py:load_encoder` "
        "y se embeben con `scripts/4_evaluate/embed_all.py`. No hay checkpoints intermedios (`.ckpt`): solo se "
        "guardó el encoder final. CV y test: AUROC del protocolo v2 de la propia corrida (sonda congelada AD vs "
        "HC, CV representativa 120 AD + 404 HC, test 80 AD + 270 HC); el ensamble de 3 semillas está en "
        "`T4_RESULTADOS.md`. No se versionan (`campaign_*/` está en .gitignore).",
        "",
        "| Entrenamiento | Método | Corrida | Semilla | Épocas | Pérdida final | CV AUROC | Test AUROC | MB | SHA-256 | Ruta |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        loss = "—" if r["final_loss"] is None else f"{r['final_loss']:.4g}"
        cv = "—" if r["cv_auc"] is None else f"{r['cv_auc']:.3f}"
        te = "—" if r["test_auc"] is None else f"{r['test_auc']:.3f}"
        lines.append(
            f"| {r['training']} | {r['method']} | `{r['tag']}` | {r['seed']} | {r['epochs']} | {loss} | {cv} | "
            f"{te} | {r['mb']:.1f} | `{r['sha256'][:16]}` | `{r['path']}` |"
        )
    (S40 / "CHECKPOINTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (S40 / "checkpoints.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("wrote", S40 / "CHECKPOINTS.md")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    fig_split()
    fig_metrics_ad()
    fig_metrics_external()
    fig_curves()
    rows = checkpoint_rows()
    write_index(rows)
    fig_checkpoints(rows)


if __name__ == "__main__":
    main()
