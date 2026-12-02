#!/usr/bin/env python
"""AUROC, AUPR and F1-macro of the final 200-epoch runs in bars, next to sin SSL and supervised.

    python scripts/5_reports/plot_epochs200_metrics.py [--split outer5|simple|test40|all]

Same runs, probe and pooling as ``report_epochs200_splits.py`` (protocol v2; ``outer5`` = the
5 disjoint tests joined, 880 subjects). Writes to ``campaign_ssl3d_runpod/epochs200/final/
metricas/``:

- ``metricas_<split>.png``: the three metrics on the test with the cohort's real distribution,
  on its age-matched subset (each AD with up to 2 HC within 2.5 years,
  ``protocol_v2.age_matched_subset``), and on the CV (mean of the folds, representative and
  age-matched);
- ``deltas_<split>.png``: SSL - sin SSL and SSL - supervised on the test, paired bootstrap over
  test subjects (95 % interval);
- ``metricas_<split>.json``: every value and interval of the figures.

F1-macro predicts AD at each fold's representative threshold, chosen on its own CV as the
report does. Supervised = mean of its 3 seeds (thin line = seed range); it was trained end to
end for at most 50 epochs with early stopping on the validation AUROC, so there is no
200-epoch supervised run to compare with.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import report_epochs200_splits as rep  # same folder: runs, scoring and colours of the report

from t5_ssl.evaluation import protocol_v2 as pp

OUT = rep.OUT / "metricas"
DRAWS = 1000
METRICS = ("auc", "aupr", "f1_macro")
LABELS = {"auc": "AUROC", "aupr": "AUPR", "f1_macro": "F1-macro"}
TEST_SUBSETS = ("real", "emparejado")
CV_FIELDS = {
    "cv_real": {"auc": "cv_rep", "aupr": "cv_rep_aupr", "f1_macro": "cv_rep_f1"},
    "cv_emparejado": {"auc": "cv_matched", "aupr": "cv_matched_aupr", "f1_macro": "cv_matched_f1"},
}
SSL = tuple(rep.METHODS)
REFS = ("sin SSL", "Supervisado")
ORDER = (*REFS, *SSL)
COLOR = {
    "sin SSL": "#9c9a92",
    "Supervisado": "#52514e",
    **{m: c for m, (_, c) in rep.METHODS.items()},
}
INK, MUTED, GRID, SURFACE = rep.INK, rep.MUTED, rep.GRID, rep.SURFACE
HEAD = "#1f4e79"


# ---------------------------------------------------------------- metrics
def metrics(y: np.ndarray, score: np.ndarray, margin: np.ndarray) -> dict:
    """AUROC and AUPR on ``score``; F1-macro on ``margin`` = score - fold threshold."""
    return {
        "auc": pp.auc(y, score),
        "aupr": pp.aupr(y, score),
        "f1_macro": pp.at_threshold(y, margin, 0.0)["f1_macro"],
    }


class Model:
    """Test scores of one model (1 member, or the 3 supervised seeds) in a common subject order."""

    def __init__(self, scored, subjects: list[str]):
        members = getattr(scored, "members", [scored])
        self.tests = []
        for s in members:
            pos = {x: i for i, x in enumerate(s.subjects)}
            idx = np.array([pos[x] for x in subjects])
            self.tests.append((s.y[idx], s.p[idx], s.t[idx]))
        self.cv = [s.m for s in members]

    def test(self, rows: np.ndarray) -> list[dict]:
        return [metrics(y[rows], p[rows], (p - t)[rows]) for y, p, t in self.tests]

    def cv_values(self, subset: str) -> list[dict]:
        return [{k: m[field] for k, field in CV_FIELDS[subset].items()} for m in self.cv]


def mean_of(docs: list[dict]) -> dict:
    return {k: float(np.mean([d[k] for d in docs])) for k in docs[0]}


def span_of(docs: list[dict]) -> dict:
    return {k: [min(d[k] for d in docs), max(d[k] for d in docs)] for k in docs[0]}


def score(res: dict) -> dict:
    """Values, seed ranges and paired-bootstrap test deltas of every model and metric."""
    base = res["refs"]["sin SSL"]
    subjects, y, matched = base.subjects, base.y, base.matched
    scored = {**res["refs"], **{m: res["curves"][m][200] for m in SSL if m in res["curves"]}}
    models = {name: Model(scored[name], subjects) for name in ORDER if name in scored}
    for name, model in models.items():
        assert all((t[0] == y).all() for t in model.tests), name
    rows = {"real": np.arange(len(y)), "emparejado": matched}
    out = {
        "n_test": len(y),
        "ad_test": int(y.sum()),
        "n_matched": len(matched),
        "ad_matched": int(y[matched].sum()),
        "values": {},
        "range": {},
        "delta": {},
    }
    for name, model in models.items():
        per = {sub: model.test(r) for sub, r in rows.items()}
        per.update({sub: model.cv_values(sub) for sub in CV_FIELDS})
        out["values"][name] = {sub: mean_of(docs) for sub, docs in per.items()}
        out["range"][name] = {sub: span_of(docs) for sub, docs in per.items()}
    rng = np.random.default_rng(0)
    compared = [n for n in (*REFS, *SSL) if n in models]
    boots = {n: {sub: [] for sub in TEST_SUBSETS} for n in compared}
    for _ in range(DRAWS):
        for sub, r in rows.items():
            draw = r[rng.integers(0, len(r), len(r))]
            if not 0 < y[draw].sum() < len(draw):
                continue
            for n in compared:
                boots[n][sub].append(mean_of(models[n].test(draw)))
    for m in (m for m in SSL if m in models):
        out["delta"][m] = {}
        for ref in REFS:
            out["delta"][m][ref] = {}
            for sub in TEST_SUBSETS:
                ds = {
                    k: [a[k] - b[k] for a, b in zip(boots[m][sub], boots[ref][sub], strict=True)]
                    for k in METRICS
                }
                out["delta"][m][ref][sub] = {
                    k: [
                        out["values"][m][sub][k] - out["values"][ref][sub][k],
                        float(np.percentile(ds[k], 2.5)),
                        float(np.percentile(ds[k], 97.5)),
                    ]
                    for k in METRICS
                }
    return out


# ---------------------------------------------------------------- figures
def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=7, length=0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def legend_handles() -> list:
    from matplotlib.patches import Patch

    return [Patch(facecolor=COLOR[n], label=f"{n} (200 ép.)" if n in SSL else n) for n in ORDER]


def bar_panel(ax, title: str, vals: dict, ranges: dict, chance: float | None) -> None:
    style(ax)
    for x, name in enumerate(ORDER):
        if name not in vals:
            continue
        v, (lo, hi) = vals[name], ranges[name]
        ax.bar(x, v, width=0.78, color=COLOR[name], lw=0, zorder=2)
        if hi > lo:  # supervised: range of its 3 seeds
            ax.plot([x, x], [lo, hi], color=INK, lw=0.9, zorder=3)
        ax.text(x, max(v, hi) + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.axhline(vals["sin SSL"], color=COLOR["sin SSL"], lw=0.9, zorder=1.5)
    ax.axhline(vals["Supervisado"], color=COLOR["Supervisado"], lw=0.9, ls=(0, (4, 2)), zorder=1.5)
    if chance is not None:
        ax.axhline(chance, color=MUTED, lw=0.7, ls=(0, (1, 2)), zorder=1)
    ax.set_ylim(0, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_title(title, fontsize=8, color=INK, loc="left", pad=2)


def plot_values(s: dict, split_title: str, path, plt) -> None:
    n, ad, nm, adm = s["n_test"], s["ad_test"], s["n_matched"], s["ad_matched"]
    sections = (
        ("real", f"Test, distribución real: {n} sujetos, {ad} AD ({ad / n:.0%})", ad / n),
        (
            "emparejado",
            f"Test emparejado por edad: {nm} sujetos, {adm} AD (la edad sola da ~0,5)",
            adm / nm,
        ),
        ("cv_real", "CV, distribución real (media de los folds)", None),
        (
            "cv_emparejado",
            "CV emparejado por edad (media de los folds; sujetos del probe, 1 AD : 1 HC)",
            0.5,
        ),
    )
    fig = plt.figure(figsize=(7.8, 10.4), layout="constrained")
    fig.patch.set_facecolor("white")
    fig.get_layout_engine().set(h_pad=0.04, hspace=0.03)
    top, *subfigs = fig.subfigures(
        len(sections) + 1, 1, height_ratios=[0.32] + [1] * len(sections)
    )
    top.set_facecolor("white")
    top.suptitle(
        f"{split_title} · SSL a 200 épocas, probe lineal protocolo v2",
        fontsize=9.2,
        color=INK,
        x=0.005,
        ha="left",
    )
    top.legend(
        handles=legend_handles(),
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=7.2,
        handlelength=1.4,
        columnspacing=1.2,
        labelcolor=INK,
    )
    for sf, (sub, head, prevalence) in zip(subfigs, sections, strict=True):
        sf.set_facecolor("white")
        sf.suptitle(head, x=0.005, ha="left", fontsize=8.4, color=HEAD, fontweight="bold")
        for ax, key in zip(sf.subplots(1, len(METRICS)), METRICS, strict=True):
            chance = 0.5 if key == "auc" else prevalence if key == "aupr" else None
            bar_panel(
                ax,
                LABELS[key],
                {m: v[sub][key] for m, v in s["values"].items()},
                {m: r[sub][key] for m, r in s["range"].items()},
                chance,
            )
    fig.supxlabel(
        "Línea continua = sin SSL; discontinua = supervisado (media de 3 semillas, trazo "
        "fino = rango de semillas; máx. 50 épocas con early\nstopping, no hay supervisado "
        "a 200 épocas). Punteada = azar (AUPR: prevalencia). F1-macro con el umbral "
        "elegido en el CV de cada fold.",
        fontsize=6.4,
        color=MUTED,
        x=0.005,
        ha="left",
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_deltas(s: dict, split_title: str, path, plt) -> None:
    rows = [(sub, k) for sub in TEST_SUBSETS for k in METRICS]
    methods = [m for m in SSL if m in s["delta"]]
    step, gap = 0.2, 0.3
    ys, y0 = {}, 0.0
    for i, (sub, key) in enumerate(rows):
        if i == len(METRICS):
            y0 += 0.5  # section break
        for j, m in enumerate(methods):
            ys[(sub, key, m)] = y0 + j * step
        y0 += len(methods) * step + gap
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 0.42 * y0 + 1.7), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, ref in zip(axes, REFS, strict=True):
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.axvline(0, color=INK, lw=0.8, zorder=2)
        for (sub, key, m), y in ys.items():
            d, lo, hi = s["delta"][m][ref][sub][key]
            sig = lo > 0 or hi < 0
            ax.barh(
                y,
                d,
                height=step * 0.82,
                color=rep.METHODS[m][1],
                alpha=1 if sig else 0.38,
                lw=0,
                zorder=3,
            )
            ax.plot([lo, hi], [y, y], color=INK, lw=0.7, zorder=4)
        ax.set_title(
            f"SSL 200 ép. − {'supervisado' if ref == 'Supervisado' else ref}",
            fontsize=8.6,
            color=INK,
            loc="left",
        )
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.2f}" if v else "0"))
    centers = [np.mean([ys[(sub, key, m)] for m in methods]) for sub, key in rows]
    axes[0].set_yticks(centers, [LABELS[k] for _, k in rows], fontsize=7.4, color=INK)
    axes[0].invert_yaxis()
    for sub, text in (
        ("real", f"Test real ({s['n_test']})"),
        ("emparejado", f"Test emparejado ({s['n_matched']})"),
    ):
        y = ys[(sub, METRICS[0], methods[0])] - 0.3
        axes[0].annotate(
            text,
            (0, y),
            xycoords=("axes fraction", "data"),
            xytext=(-80, 0),
            textcoords="offset points",
            fontsize=7.6,
            color=HEAD,
            fontweight="bold",
            annotation_clip=False,
        )
    lim = max(
        abs(v)
        for m in methods
        for ref in REFS
        for sub in s["delta"][m][ref].values()
        for t in sub.values()
        for v in t[1:]
    )
    for ax in axes:
        ax.set_xlim(-lim * 1.08, lim * 1.08)
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(facecolor=rep.METHODS[m][1], label=m) for m in methods],
        loc="upper center",
        bbox_to_anchor=(0.55, 1 - 0.42 / fig.get_figheight()),
        ncol=4,
        frameon=False,
        fontsize=7.4,
        labelcolor=INK,
    )
    fig.suptitle(
        f"Diferencias en el test: {split_title}",
        fontsize=9.2,
        color=INK,
        x=0.02,
        ha="left",
        y=0.997,
    )
    fig.text(
        0.02,
        0.004,
        "Barra = diferencia; trazo = IC 95 % (bootstrap pareado sobre sujetos de "
        f"test, {DRAWS} muestras). Color pleno = el IC no cruza 0; color tenue = no\n"
        "significativo. Supervisado = media de 3 semillas en cada muestra. El CV no tiene "
        "bootstrap por sujeto: sus valores están en la figura de métricas.",
        fontsize=6.4,
        color=MUTED,
        va="bottom",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1 - 0.62 / fig.get_figheight()), w_pad=1.0)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", default="outer5", choices=("outer5", "simple", "test40", "all"))
    ap.add_argument("--simple-tag", default="ep200_f0w")
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": ["Segoe UI", "DejaVu Sans"], "hatch.linewidth": 0.6, "hatch.color": MUTED}
    )
    OUT.mkdir(parents=True, exist_ok=True)
    specs = rep.splits(args.simple_tag)
    for name in specs if args.split == "all" else [args.split]:
        res = rep.score_split(specs[name])
        if res is None:
            continue
        s = score(res)
        title = specs[name]["title"]
        plot_values(s, title, OUT / f"metricas_{name}.png", plt)
        plot_deltas(s, title, OUT / f"deltas_{name}.png", plt)
        (OUT / f"metricas_{name}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
        print(
            name, {m: {sub: round(v[sub]["auc"], 3) for sub in v} for m, v in s["values"].items()}
        )


if __name__ == "__main__":
    main()
