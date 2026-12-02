#!/usr/bin/env python
"""Figures of the 200-epoch runs (2026-11-23), in the style of the earlier campaign figures.

    python scripts/5_reports/plot_epochs200.py

Reads the runs of report_epochs.py (``epochs200/runs/ep200_f0``: probes at epochs 50, 100,
150 and the end) and the 50-epoch reference runs (``ingest/runs/ing_f0``), and writes to
``campaign_ssl3d_runpod/figures``:

* ``ep200_metricas.png``: AUROC, AUPR, F1-macro and the composite per method, CV and test.
  Bars as in ``top3_metricas.png``. CV: bar = mean over the 5 repeats of the repeated CV,
  points = the repeats. Test (one run, no seeds): bar = value, line = bootstrap 95 % CI.
* ``ep200_curvas_<method>.png``: SSL loss terms over the 200 epochs (train, train monitor
  and validation subjects, as ``v2_curvas_*``), with the 50-epoch run faded behind, and a last
  panel with the frozen-probe composite at each checkpoint against the 50-epoch reference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_epochs as rep  # noqa: E402
import report_ingest as ri  # noqa: E402
import report_outer5 as r5  # noqa: E402

from t5_ssl import reporting as base  # noqa: E402
from t5_ssl.evaluation import protocol_v2 as pp  # noqa: E402

plt = base.plt
INK, INK2, MUTED = base.INK, base.INK2, base.MUTED
COLOR = {"vicreg": "#2a78d6", "byol": "#eb6834", "dino": "#1baf7a", "pretext": "#e87ba4"}
METRICS = (("auc", "AUROC"), ("aupr", "AUPR"), ("f1_macro", "F1-macro"), ("mean3", "Compuesto"))
ROWS = (
    ("cv_rep", "CV representativa (702 sujetos, 23 % AD)"),
    ("test", "Test representativo (178 sujetos, 23 % AD)"),
)
EPOCHS = (50, 100, 150, 200)
WARMUP = 40  # epochs / 5 for the 200-epoch schedule
CURVE_TERMS = {
    "vicreg": [
        ("loss", "Pérdida total"),
        ("invariance", "Invarianza"),
        ("variance", "Varianza"),
        ("covariance", "Covarianza"),
    ],
    "byol": [("loss", "Pérdida total (2 − 2·cos, media de direcciones)")],
    # iBOT is 0 throughout with the ConvNeXt backbone (no patch tokens): not plotted
    "dino": [
        ("loss", "Pérdida total"),
        ("dino", "DINO (CLS)"),
        ("koleo", "KoLeo"),
        ("teacher_entropy_frac", "Entropía del maestro (fracción del máximo)"),
    ],
    "pretext": [
        ("rot_loss", "Pérdida de rotación (24 clases)"),
        ("rot_acc", "Exactitud de rotación"),
    ],
}
STAGES = (
    ("train", "train (promedio de la época, modo entrenamiento)", ":", 1.1),
    ("trainval", "train, 120 sujetos (modo eval, vistas fijas)", "-", 1.8),
    ("val", "validación, 60 sujetos (modo eval, vistas fijas)", "--", 1.8),
)


def shade(color: str, t: float) -> str:
    """Blend ``color`` toward white (t = 0) or toward a darker tone (t = 1)."""
    rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    light, dark = rgb + (1 - rgb) * 0.62, rgb * 0.62
    mixed = light + (dark - light) * t
    return "#" + "".join(f"{round(c * 255):02x}" for c in mixed)


def per_repeat(doc: dict) -> dict[str, list[float]]:
    """CV metrics of each repeat of the repeated CV (protocol v2), representative pool."""
    sc = doc["scores"]
    oof, plan = np.asarray(sc["cv_oof"]), np.asarray(sc["plan"])
    y = np.asarray(sc["cv_y"])
    mask = np.ones(len(y), bool)
    reps = [pp.oof_metrics(y, oof[r : r + 1], plan[r : r + 1], mask) for r in range(len(oof))]
    return {k: [m[k] for m in reps] for k, _ in METRICS}


def test_ci(ens: dict, draws: int = 1000, seed: int = 0) -> dict[str, tuple[float, float]]:
    """Bootstrap 95 % CI of the test metrics (subjects resampled, threshold fixed)."""
    y, p = ens["_test"]
    t = ens["threshold_rep"]
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {k: [] for k, _ in METRICS}
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        m = {
            "auc": pp.auc(y[i], p[i]),
            "aupr": pp.aupr(y[i], p[i]),
            "f1_macro": pp.at_threshold(y[i], p[i], t)["f1_macro"],
        }
        m["mean3"] = (m["auc"] + m["aupr"] + m["f1_macro"]) / 3
        for k in out:
            out[k].append(m[k])
    return {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()
    }


def collect() -> dict[str, list[dict]]:
    """Per method: [reference, epoch 50, 100, 150, 200], each with its scores."""
    bars: dict[str, list[dict]] = {}
    for key, (_, base_name, _) in ri.METHODS.items():
        name = ri.run_name(base_name, rep.BACKBONE)
        ref_docs = pp.load_runs(ri.RUNS, "ing_f0", name)
        runs = sorted(rep.RUNS.glob(f"{name}_s*"))
        if not ref_docs or not runs:
            continue
        docs = raw_by_epoch(runs[0])
        entries = [("ref", ref_docs[0])] + [(e, docs[e]) for e in EPOCHS if e in docs]
        bars[key] = [{"label": label, **scored(doc)} for label, doc in entries]
    return bars


def raw_by_epoch(run: Path) -> dict[int, dict]:
    """Protocol-v2 documents (with scores) of one 200-epoch run by epoch."""
    docs = {}
    for path in sorted(run.glob("probe_epoch*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        docs[int(doc["epoch"])] = doc["protocol_v2"]
    result = json.loads((run / "result.json").read_text(encoding="utf-8").splitlines()[0])
    docs[int(result["epochs"])] = result["protocol_v2"]
    return docs


def metrics_figure(bars: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(len(ROWS), len(METRICS), figsize=(19, 9.6), sharey=True)
    methods = list(bars)
    width, gap = 1.0, 1.2
    xs = {
        m: [i * (5 * width + gap) + j * width for j in range(len(bars[m]))]
        for i, m in enumerate(methods)
    }
    chance = {
        "cv_rep": float(np.mean(bars[methods[0]][0]["ens"]["_cv"][0])),
        "test": float(np.mean(bars[methods[0]][0]["ens"]["_test"][0])),
    }
    for r, (where, row_title) in enumerate(ROWS):
        for c, (key, name) in enumerate(METRICS):
            ax = axes[r, c]
            for m in methods:
                for j, (x, b) in enumerate(zip(xs[m], bars[m], strict=True)):
                    value = b["ens"][where][key]
                    if b["label"] == "ref":
                        ax.bar(
                            x,
                            value,
                            width=0.86,
                            color="white",
                            edgecolor=COLOR[m],
                            linewidth=1.2,
                            hatch="////",
                        )
                    else:
                        ax.bar(
                            x,
                            value,
                            width=0.86,
                            color=shade(COLOR[m], (j - 1) / 3),
                            edgecolor="white",
                            linewidth=0.8,
                        )
                    if where == "cv_rep":
                        pts = b["reps"][key]
                        ax.scatter([x] * len(pts), pts, s=7, color=INK, zorder=3, linewidths=0)
                        top = max([value, *pts])
                    else:
                        lo, hi = b["ci"][key]
                        ax.plot([x, x], [lo, hi], color=INK, linewidth=0.9, zorder=3)
                        top = hi
                    ax.text(
                        x,
                        top + 0.012,
                        f"{value:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.3,
                        rotation=90,
                        color=INK,
                    )
            if key == "aupr":
                ax.axhline(chance[where], color=INK2, linewidth=1, linestyle=":")
            ax.set_xticks(
                [np.mean(xs[m]) for m in methods], [ri.METHODS[m][0] for m in methods], fontsize=9
            )
            ax.set_ylim(0.3, 1.13)
            ax.set_title(name, fontsize=10)
            if c == 0:
                ax.set_ylabel(row_title.replace(" (", "\n("), fontsize=9)
            base.style(ax)
    gray = "#7d7c78"
    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor="white",
            edgecolor=gray,
            hatch="////",
            label="corrida de 50 épocas (referencia)",
        )
    ]
    handles += [
        plt.Rectangle(
            (0, 0), 1, 1, color=shade(gray, j / 3), label=f"corrida de 200 épocas, época {e}"
        )
        for j, e in enumerate(EPOCHS)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle(
        "200 vs 50 épocas (pliegue 0, semilla 1; color = método, tono = época). CV: "
        "barra = media de las 5 repeticiones, puntos = repeticiones. Test: barra = valor, "
        "línea = IC 95 % bootstrap. Punteada = AUPR al azar",
        fontsize=10.5,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(base.FIGURES / "ep200_metricas.png", dpi=150)
    plt.close(fig)


def series(doc: dict, stage: str, term: str) -> list[float] | None:
    metrics = doc.get("training_metrics") or {}
    key = "train/loss_epoch" if (stage, term) == ("train", "loss") else f"{stage}/{term}"
    return metrics.get(key)


def curves_figure(key: str, bars: list[dict]) -> None:
    name = ri.METHODS[key][0]
    run_name = ri.run_name(ri.METHODS[key][1], rep.BACKBONE)
    long = pp.load_runs(rep.RUNS.parent, rep.RUNS.name, run_name)[0]
    short = pp.load_runs(ri.RUNS, "ing_f0", run_name)[0]
    terms = CURVE_TERMS[key]
    n = len(terms) + 1
    fig, axes = plt.subplots(1, n, figsize=(max(9.0, 3.9 * n), 3.7), squeeze=False)
    axes = axes[0]
    color = COLOR[key]
    for ax, (term, title) in zip(axes, terms, strict=False):
        ax.axvspan(0, WARMUP, color="#efeee9", linewidth=0, zorder=0)
        for stage, label, ls, lw in STAGES:
            s = series(long, stage, term)
            if s:
                ax.plot(
                    s, ls, color=color if stage != "train" else INK2, linewidth=lw, label=label
                )
            ref = series(short, stage, term)
            if ref and stage == "val":
                ax.plot(
                    ref,
                    ls,
                    color=MUTED,
                    linewidth=1.0,
                    alpha=0.8,
                    label="validación, corrida de 50 épocas",
                )
        for e in EPOCHS[:-1]:
            ax.axvline(e, color=base.BASE, linewidth=0.8, zorder=0)
        ax.set_title(f"{name}: {title}", fontsize=9)
        ax.set_xlabel("época")
        base.style(ax)
    axes[0].legend(frameon=False, fontsize=7)
    ax = axes[-1]
    ref = bars[0]["ens"]
    epochs = [b["label"] for b in bars[1:]]
    cv = [b["ens"]["cv_rep"]["mean3"] for b in bars[1:]]
    te = [b["ens"]["test"]["mean3"] for b in bars[1:]]
    lo = [b["ci"]["mean3"][0] for b in bars[1:]]
    hi = [b["ci"]["mean3"][1] for b in bars[1:]]
    shifted = [e + 3 for e in epochs]
    ax.vlines(shifted, lo, hi, color=MUTED, linewidth=1.0)
    ax.plot(epochs, cv, "-o", color=color, linewidth=2, markersize=6, label="CV (702)")
    ax.plot(
        shifted,
        te,
        "--o",
        color=INK2,
        linewidth=1.6,
        markersize=6,
        markerfacecolor="white",
        label="test (178), línea = IC 95 %",
    )
    ax.axhline(
        ref["cv_rep"]["mean3"],
        color=color,
        linewidth=1,
        linestyle=":",
        label=f"50 épocas: CV {ref['cv_rep']['mean3']:.3f}",
    )
    ax.axhline(
        ref["test"]["mean3"],
        color=INK2,
        linewidth=1,
        linestyle=":",
        label=f"50 épocas: test {ref['test']['mean3']:.3f}",
    )
    for x, xt, a, b in zip(epochs, shifted, cv, te, strict=True):
        up = 1 if a >= b else -1  # each label on the side away from the other series
        ax.annotate(
            f"{a:.3f}",
            (x, a),
            textcoords="offset points",
            xytext=(-9, 6 * up),
            ha="right",
            va="center",
            fontsize=7,
            color=INK,
        )
        ax.annotate(
            f"{b:.3f}",
            (xt, b),
            textcoords="offset points",
            xytext=(9, -6 * up),
            ha="left",
            va="center",
            fontsize=7,
            color=INK2,
        )
    ax.set_xticks(list(EPOCHS))
    ax.set_xlim(25, 230)
    ax.set_title(f"{name}: sonda congelada, compuesto", fontsize=9)
    ax.set_xlabel("época de la corrida de 200")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    base.style(ax)
    fig.suptitle(
        f"{name}, 200 épocas (gris = calentamiento de lr, épocas 0-40; líneas "
        "verticales = sondas en las épocas 50, 100 y 150)",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(base.FIGURES / f"ep200_curvas_{key}.png", dpi=150)
    plt.close(fig)


def fold0_runs(key: str) -> list[dict]:
    """Fold-0 runs (one per seed) of a report_outer5 baseline (``sup_cnx``, ``init_cnx``)."""
    root, tag, name = r5.fold_source(key, 0)
    docs = sorted(pp.load_runs(root, tag, name), key=lambda d: d.get("seed") or 0)
    if not docs:
        raise FileNotFoundError(f"no run of {key} under {root / tag}")
    return docs


def scored(doc: dict) -> dict:
    ens = pp.ensemble([doc], r5.AGES[0])
    return {"ens": ens, "reps": per_repeat(doc), "ci": test_ci(ens), "doc": doc}


def baselines_figure(bars: dict[str, list[dict]]) -> None:
    """docs/figures_final/metricas.png with the SSL bars at 200 epochs (fold 0, seed 1)."""
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    # Each SSL bar is one network (seed 1). The supervised network varies a lot with the seed
    # (fold-0 composite CV 0.68-0.72, test 0.65-0.75), so its bar is the mean of its three
    # single-seed networks, points = seeds; sin SSL is deterministic (one run).
    sups = [scored(d) for d in fold0_runs("sup_cnx")]
    sup = {
        "seeds": sups,
        "ens": {
            w: {
                m: float(np.mean([s["ens"][w][m] for s in sups]))
                for m in ("auc", "aupr", "f1_macro", "mean3")
            }
            for w in ("cv_rep", "test")
        },
    }
    init = scored(fold0_runs("init_cnx")[0])
    ref = bars["vicreg"][-1]["doc"]["scores"]
    for b in (*sups, init):
        sc = b["doc"]["scores"]
        if sc["cv_subjects"] != ref["cv_subjects"] or sc["test_subjects"] != ref["test_subjects"]:
            raise ValueError("baseline scored different subjects than the 200-epoch runs")
    order = [
        ("sup", "Supervisado", "completo", "#5f6b73", sup, None),
        *[
            (k, ri.METHODS[k][0], sub, COLOR[k], bars[k][-1], bars[k][0])
            for k, sub in (
                ("pretext", "24 clases"),
                ("vicreg", "geo"),
                ("dino", "elastic"),
                ("byol", "noise"),
            )
        ],
        ("init", "Sin SSL", "congelado", "#c3c2b7", init, None),
    ]
    xs = [0.0, 1.3, 2.3, 3.3, 4.3, 5.6]
    cols = (("auc", "AUROC"), ("f1_macro", "F1-macro"), ("aupr", "AUPR"))
    rows = (("cv_rep", "Validación (CV)"), ("test", "Test"))
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), sharey="col")
    for c, (m, mname) in enumerate(cols):
        values = []
        for r, (where, wname) in enumerate(rows):
            ax = axes[r, c]
            for x, (key, _, _, color, b, ref) in zip(xs, order, strict=True):
                value = b["ens"][where][m]
                if key == "sup":
                    ax.bar(
                        x,
                        value,
                        width=0.8,
                        facecolor="white",
                        edgecolor=color,
                        hatch="///",
                        linewidth=1.4,
                        zorder=2,
                    )
                else:
                    ax.bar(
                        x,
                        value,
                        width=0.8,
                        color=color,
                        edgecolor="white",
                        linewidth=1.5,
                        zorder=2,
                    )
                if key == "sup":  # points = its three seeds, in both rows
                    pts = [s["ens"][where][m] for s in b["seeds"]]
                    ax.scatter(
                        x + np.linspace(-0.2, 0.2, len(pts)),
                        pts,
                        s=16,
                        color=INK,
                        zorder=4,
                        linewidths=0,
                        marker="D",
                    )
                    top = max([value, *pts])
                    values += pts
                elif where == "cv_rep":
                    pts = b["reps"][m]
                    ax.scatter(
                        x + np.linspace(-0.24, 0.24, len(pts)),
                        pts,
                        s=11,
                        color=INK,
                        zorder=4,
                        linewidths=0,
                    )
                    top = max([value, *pts])
                    values += pts
                else:
                    lo, hi = b["ci"][m]
                    ax.plot([x, x], [lo, hi], color=INK, linewidth=1.0, zorder=4)
                    top = hi
                    values += [lo, hi]
                if ref is not None:
                    old = ref["ens"][where][m]
                    ax.plot(
                        [x - 0.4, x + 0.4],
                        [old, old],
                        color=INK,
                        linewidth=2.2,
                        zorder=5,
                        solid_capstyle="butt",
                    )
                    ax.plot(
                        [x - 0.4, x + 0.4],
                        [old, old],
                        color="white",
                        linewidth=0.8,
                        zorder=6,
                        solid_capstyle="butt",
                    )
                    top = max(top, old)
                values.append(value)
                ax.text(
                    x,
                    top + 0.006,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="normal" if key in ("sup", "init") else "bold",
                    color=INK,
                )
            ax.set_title(f"{mname} — {wname}", fontsize=11.5, fontweight="bold", color=INK)
            ax.set_xticks(xs, [f"{o[1]}\n{o[2]}" for o in order], fontsize=8.6)
            base.style(ax)
        lo = np.floor((min(values) - 0.02) * 20) / 20
        axes[0, c].set_ylim(lo, max(values) + 0.035)
    handles = [
        Patch(facecolor="white", edgecolor="#5f6b73", hatch="///"),
        tuple(Patch(color=COLOR[k]) for k in ("pretext", "vicreg", "dino", "byol")),
        Patch(color="#c3c2b7"),
        Line2D([0], [0], color=INK, linewidth=3),
    ]
    labels = [
        "Supervisado completo: ConvNeXt-T de punta a punta con etiquetas (media de 3 "
        "semillas, rombos = semillas)",
        "SSL (200 épocas, semilla 1) + probe lineal congelado",
        "Sin SSL: ConvNeXt-T ImageNet congelado + probe lineal",
        "raya = la misma receta SSL a 50 épocas",
    ]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=10,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        handlelength=4.5,
    )
    fig.suptitle(
        "SSL a 200 épocas vs supervisado completo y sin SSL · pliegue 0 (split_deploy) · "
        "ConvNeXt-T 3D, hipocampos 2×32³\nSSL y sin SSL: CV = media de las 5 repeticiones "
        "(puntos), test = valor ± IC 95 % bootstrap · cada barra es una sola red",
        fontsize=12.5,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.94), h_pad=2.2)
    fig.savefig(base.FIGURES / "ep200_vs_supervisado.png", dpi=200, facecolor="white")
    plt.close(fig)
    for name, b in (
        *[(f"Supervisado s{i + 1}", s) for i, s in enumerate(sups)],
        ("Supervisado media", sup),
        ("Sin SSL", init),
        *[(ri.METHODS[k][0] + " 200 ép.", bars[k][-1]) for k in bars],
    ):
        e = b["ens"]
        print(
            f"{name:20s} CV AUROC {e['cv_rep']['auc']:.3f} F1 {e['cv_rep']['f1_macro']:.3f} "
            f"AUPR {e['cv_rep']['aupr']:.3f} comp {e['cv_rep']['mean3']:.3f} | test AUROC "
            f"{e['test']['auc']:.3f} F1 {e['test']['f1_macro']:.3f} AUPR {e['test']['aupr']:.3f}"
            f" comp {e['test']['mean3']:.3f}"
        )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    bars = collect()
    metrics_figure(bars)
    for key in bars:
        curves_figure(key, bars[key])
    baselines_figure(bars)
    print(
        "written:",
        ", ".join(
            ["ep200_metricas.png", "ep200_vs_supervisado.png"]
            + [f"ep200_curvas_{k}.png" for k in bars]
        ),
    )


if __name__ == "__main__":
    main()
