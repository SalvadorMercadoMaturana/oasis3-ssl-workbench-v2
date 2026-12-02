#!/usr/bin/env python
"""Final 200-epoch test (2026-11-25): the four SSL methods on three subject-level splits.

    python scripts/5_reports/report_epochs200_splits.py [--simple-tag ep200_f0w]

Every split is subject-level (one subject never in two partitions), the SSL never reads a
label, and the probe is protocol v2 (standardization + class-balanced logistic regression,
C by inner 3-fold log-loss) fit on age-matched labeled subjects only, so age cannot be
learned as a shortcut. The test of every split keeps the cohort's real distribution
(23 % AD, real ages) and is never seen by the SSL or by the probe.

- ``simple``: split_deploy (fold 0), test 178 subjects (41 AD). Runs ``ep200_f0w``.
- ``test40``: split_test40 (``make_split_deploy.py --test-ad 81``), the same design with a
  test twice as large, 351 subjects (81 AD). Runs ``ep200_t40``, sin SSL
  ``ep200_t40_init``, supervised ``ep200_t40_sup``.
- ``outer5``: split_deploy + split_outer5 folds 1-4. Each OASIS3 AD/HC subject is tested
  exactly once (880 subjects, 203 AD) by the fold whose SSL and probe never saw it; test
  predictions are pooled, CV metrics averaged over folds. Runs ``ep200_f0w`` + ``ep200_f1..4``.

The four methods (VICReg, BYOL, DINOv2, rotation pretext; tuned recipes, ConvNeXt-T 3D,
hippocampal 32-voxel cubes, seed 1) are probed at epochs 50/100/150 (``probe_epoch<NNN>.json``)
and 200 (``result.json``); epoch 0 is sin SSL (the ImageNet-inflated start of every run).
References with the same probe: sin SSL, end-to-end supervised (metrics averaged over its
3 seeds: the SSL has one seed per method, and the mean neither picks a lucky seed nor gains
from ensembling), the hippocampal volume (left + right, FreeSurfer aseg) and, where they
exist, the 50-epoch recipe (seed 1).

Choice rule, fixed before the results: the verdict is read on the split with the largest
test (narrowest confidence intervals), ``outer5``; the three are reported. Δ = paired
bootstrap over test subjects (2000 draws, 95 % interval).

Writes ``campaign_ssl3d_runpod/epochs200/final/``: ``REPORT.md`` (+ ``REPORT.png`` with
render_md_tables.py), ``splits.png``, ``curves.png``, ``deltas.png``, ``summary.json``, and the
headline metric alone (age-matched test, readable at page width): ``curves_emparejado.png``,
``deltas_emparejado.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from t5_ssl.evaluation import protocol_v2 as pp  # noqa: E402

CAMPAIGN = ROOT / "campaign_ssl3d_runpod"
RUNS = CAMPAIGN / "epochs200/runs"
DEP, O5 = CAMPAIGN / "deploy/runs", CAMPAIGN / "outer5/runs"
OUT = CAMPAIGN / "epochs200/final"
SUF = "__bbconvnext_tiny__roi32"
EPOCHS = (50, 100, 150, 200)
DRAWS = 2000
# label: (run name, colour = validated categorical slots 1-4 of the report palette)
METHODS = {
    "VICReg": ("vicreg_campaign_augval__geo", "#2a78d6"),
    "BYOL": ("byol_wide_dproj0.1__noise", "#eb6834"),
    "DINOv2": ("dinov2_b64_k256__elastic_tio_gpu", "#1baf7a"),
    "Rotación": ("pretext_rot24_h2048__geo", "#eda100"),
}
INIT, SUP = "vicreg_init", "vicreg_supervised__geo"
INK, MUTED, GRID, SURFACE = "#2b2b28", "#6f6e69", "#e6e5e0", "#fcfcfb"
REF_STYLE = {
    "sin SSL": ("#9c9a92", (0, (1, 0))),
    "Supervisado": ("#52514e", (0, (5, 3))),
    "Volumen hipocampal": ("#898781", (0, (1, 2))),
}


def manifest(k: int | str) -> Path:
    if k == "t40":
        return CAMPAIGN / "split_test40/manifest.csv"
    return (
        CAMPAIGN / "split_deploy/manifest.csv"
        if k == 0
        else CAMPAIGN / f"split_outer5/fold{k}/manifest.csv"
    )


def fold_spec(k: int | str, ssl_tag: str) -> dict:
    """Where the SSL runs and the references of one fold live."""
    if k == "t40":
        return {
            "k": k,
            "ssl": ssl_tag,
            "init": (RUNS, "ep200_t40_init"),
            "sup": (RUNS, "ep200_t40_sup"),
            "ssl50": None,
        }
    if k == 0:
        return {
            "k": 0,
            "ssl": ssl_tag,
            "init": (DEP, "dep50_init"),
            "sup": (DEP, "v2_sup"),
            "ssl50": {
                "VICReg": (DEP, "v2_ssl"),
                "BYOL": (DEP, "v2_ssl"),
                "DINOv2": (DEP, "dino_fix"),
                "Rotación": (O5, "pretext_tune"),
            },
        }
    return {
        "k": k,
        "ssl": ssl_tag,
        "init": (O5, f"outer_f{k}_init"),
        "sup": (O5, f"outer_f{k}_sup"),
        "ssl50": {m: (O5, f"outer_f{k}") for m in METHODS},
    }


def splits(simple_tag: str) -> dict[str, dict]:
    return {
        "simple": {
            "title": "Split simple (split_deploy, test 178)",
            "folds": [fold_spec(0, simple_tag)],
        },
        "test40": {
            "title": "Split con test 40 % (split_test40, test 351)",
            "folds": [fold_spec("t40", "ep200_t40")],
        },
        "outer5": {
            "title": "5 tests disjuntos unidos (cada sujeto 1 vez, test 880)",
            "folds": [fold_spec(0, simple_tag)]
            + [fold_spec(k, f"ep200_f{k}") for k in range(1, 5)],
        },
    }


# ---------------------------------------------------------------- protocol-v2 documents
def seed_docs(root: Path, tag: str, name: str) -> list[dict]:
    """Protocol-v2 documents of every seed of one run name, by seed."""
    return sorted(pp.load_runs(root, tag, name + SUF), key=lambda d: d["run"])


def seed1(root: Path, tag: str, name: str) -> dict | None:
    docs = [d for d in seed_docs(root, tag, name) if d["run"].endswith("_s1")]
    return docs[0] if docs else None


def ssl_doc(tag: str, method: str, epoch: int) -> dict | None:
    run = RUNS / tag / f"{METHODS[method][0]}{SUF}_s1"
    path = run / ("result.json" if epoch == 200 else f"probe_epoch{epoch:03d}.json")
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["protocol_v2"]


def volume_doc(like: dict, ages: dict[str, float], manifest_path: Path) -> dict:
    """Protocol v2 on the left + right hippocampal volumes, same subjects as ``like``."""
    s = like["scores"]
    lab, pool = s["cv_subjects"][: s["n_lab"]], s["cv_subjects"][s["n_lab"] :]
    y = np.asarray(s["cv_y"])
    bf = np.load(CAMPAIGN / "outer5/baselines/features.npz", allow_pickle=True)
    names = list(bf["aseg_names"])
    cols = [names.index("hippocampus_L"), names.index("hippocampus_R")]
    row_of = {i: n for n, i in enumerate(bf["idx"])}
    prim = {
        r["subject"]: r["idx"]
        for r in csv.DictReader(manifest_path.open(encoding="utf-8"))
        if r["primary"] == "1"
    }
    vol = np.stack(
        [bf["aseg"][row_of[prim[x]]][cols] for x in lab + pool + s["test_subjects"]]
    ).astype(np.float64)
    vol = np.where(np.isnan(vol), np.nanmean(vol[: len(lab)], 0), vol)
    n1, n2 = len(lab), len(lab) + len(pool)
    return pp.evaluate(
        (vol[:n1], y[:n1], lab),
        (vol[n1:n2], y[n1:], pool),
        (vol[n2:], s["test_y"], s["test_subjects"]),
        ages,
    )


# ---------------------------------------------------------------- pooled scoring
class Scored:
    """Metrics of one model over the folds of a split: pooled test, fold-mean CV."""

    def __init__(self, docs: list[dict], ages: list[dict[str, float]]):
        cv_rep, cv_m, ys, ps, ts, subs = [], [], [], [], [], []
        for doc, a in zip(docs, ages, strict=True):
            e = pp.ensemble([doc], a)
            cv_rep.append(e["cv_rep"])
            cv_m.append(e["cv_matched"])
            y, p = e["_test"]
            ys.append(np.asarray(y))
            ps.append(np.asarray(p))
            ts.append(np.full(len(y), e["threshold_rep"]))
            subs += list(doc["scores"]["test_subjects"])
        self.y, self.p, self.t = np.concatenate(ys), np.concatenate(ps), np.concatenate(ts)
        self.subjects = subs
        self.ages = {s: a[s] for a in ages for s in a}
        self.age = np.array([self.ages[s] for s in subs])
        self.matched = pp.age_matched_subset(subs, self.y, self.ages)
        thr = pp.at_threshold(self.y, self.p - self.t, 0.0)  # each fold's own threshold
        cv = lambda folds, k: float(np.mean([f[k] for f in folds]))  # noqa: E731  fold mean
        self.m = {
            "cv_rep": cv(cv_rep, "auc"),
            "cv_matched": cv(cv_m, "auc"),
            "cv_rep_aupr": cv(cv_rep, "aupr"),
            "cv_rep_f1": cv(cv_rep, "f1_macro"),
            "cv_matched_aupr": cv(cv_m, "aupr"),
            "cv_matched_f1": cv(cv_m, "f1_macro"),
            "test_auc": pp.auc(self.y, self.p),
            "test_aupr": pp.aupr(self.y, self.p),
            "test_f1": thr["f1_macro"],
            "test_sens": thr["sensitivity"],
            "test_spec": thr["specificity"],
            "test_matched": pp.auc(self.y[self.matched], self.p[self.matched]),
            "test_auc_age": pp.auc_age(self.y, self.p, self.age, 3.0),
            "n_test": len(self.y),
            "ad_test": int(self.y.sum()),
            "n_matched": len(self.matched),
        }


class SeedMean:
    """Several seeds of one reference on the same test subjects: metrics averaged over seeds.

    The SSL runs have one seed each, so a single-seed reference compares like with like
    only on average; the per-seed mean neither picks a lucky seed nor gains from ensembling.
    """

    def __init__(self, members: list[Scored]):
        self.members = members
        self.subjects, self.y, self.matched = members[0].subjects, members[0].y, members[0].matched
        self.m = {k: float(np.mean([s.m[k] for s in members])) for k in members[0].m}
        self.per_seed = [s.m for s in members]


def delta(a: Scored, b: Scored | SeedMean, seed: int = 0) -> dict[str, list[float]]:
    """Paired bootstrap of a - b over the test subjects (representative and age-matched AUROC).

    With several seeds in ``b`` each draw compares ``a`` with the mean AUROC of the seeds.
    """
    refs = []
    for member in getattr(b, "members", [b]):
        order = {s: i for i, s in enumerate(member.subjects)}
        refs.append(member.p[np.array([order[s] for s in a.subjects])])
    rng = np.random.default_rng(seed)
    out = {}
    for key, rows in (("rep", np.arange(len(a.y))), ("matched", a.matched)):
        y, pa, qs = a.y[rows], a.p[rows], [q[rows] for q in refs]
        d0 = pp.auc(y, pa) - np.mean([pp.auc(y, q) for q in qs])
        boots = []
        for _ in range(DRAWS):
            i = rng.integers(0, len(rows), len(rows))
            if 0 < y[i].sum() < len(i):
                boots.append(pp.auc(y[i], pa[i]) - np.mean([pp.auc(y[i], q[i]) for q in qs]))
        out[key] = [float(d0), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


def score_split(spec: dict) -> dict | None:
    folds = spec["folds"]
    ages = [pp.session_ages(manifest(f["k"])) for f in folds]
    init = [seed1(*f["init"], INIT) for f in folds]
    sup = [seed_docs(*f["sup"], SUP) for f in folds]
    n_sup = min(len(d) for d in sup)
    if any(d is None for d in init) or n_sup == 0:
        print(spec["title"], "- falta sin SSL o supervisado")
        return None
    supervised = SeedMean([Scored([d[i] for d in sup], ages) for i in range(n_sup)])
    res = {
        "refs": {
            "sin SSL": Scored(init, ages),
            "Supervisado": supervised,
            "Volumen hipocampal": Scored(
                [
                    volume_doc(d, a, manifest(f["k"]))
                    for d, a, f in zip(init, ages, folds, strict=True)
                ],
                ages,
            ),
        },
        "curves": {},
        "ssl50": {},
    }
    for method in METHODS:
        curve = {0: res["refs"]["sin SSL"]}
        for epoch in EPOCHS:
            docs = [ssl_doc(f["ssl"], method, epoch) for f in folds]
            if all(d is not None for d in docs):
                curve[epoch] = Scored(docs, ages)
        if 200 in curve:
            res["curves"][method] = curve
        else:
            print(spec["title"], method, "- incompleto")
        if all(f["ssl50"] for f in folds):
            docs50 = [seed1(*f["ssl50"][method], METHODS[method][0]) for f in folds]
            if all(d is not None for d in docs50):
                res["ssl50"][method] = Scored(docs50, ages)
    if not res["curves"]:
        return None
    res["delta"] = {
        m: {
            "vs_sin_ssl": delta(c[200], res["refs"]["sin SSL"]),
            "vs_supervisado": delta(c[200], res["refs"]["Supervisado"]),
        }
        for m, c in res["curves"].items()
    }
    return res


# ---------------------------------------------------------------- split composition
def composition(spec: dict) -> dict:
    """Subjects per role over the folds (test summed over folds: each subject once)."""
    rows = []
    for f in spec["folds"]:
        with manifest(f["k"]).open(encoding="utf-8") as stream:
            rows.append([r for r in csv.DictReader(stream) if r["primary"] == "1"])
    first = rows[0]
    c = Counter((r["split"], r["labeled"], r["group"]) for r in first)
    test = Counter(r["group"] for fold in rows for r in fold if r["split"] == "test")
    return {
        "ssl_train": sum(1 for r in first if r["split"] == "train"),
        "probe_ad": c[("train", "1", "AD")] + c[("val", "1", "AD")],
        "probe_hc": c[("train", "1", "HC")] + c[("val", "1", "HC")],
        "test_ad": test["AD"],
        "test_hc": test["HC"],
        "folds": len(rows),
    }


# ---------------------------------------------------------------- figures
def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def end_labels(ax, labels: list[tuple[float, str, str]], x: float, lo: float, hi: float) -> None:
    """Right-edge labels pushed apart so none collide, with thin leader lines."""
    gap = 0.06 * (hi - lo)
    labels = sorted(labels)
    ys = [y for y, _, _ in labels]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = max(0.0, ys[-1] - (hi - 0.01 * (hi - lo)))
    ys = [y - shift for y in ys]
    for i in range(len(ys) - 2, -1, -1):
        ys[i] = min(ys[i], ys[i + 1] - gap)
    for (y, text, colour), y_lab in zip(labels, ys, strict=True):
        ax.annotate(
            text,
            (x, y),
            xytext=(x + 12, y_lab),
            textcoords="data",
            va="center",
            fontsize=8,
            color=colour,
            arrowprops={"arrowstyle": "-", "color": GRID, "lw": 0.8, "shrinkA": 0, "shrinkB": 2},
        )


def plot_splits(comp: dict[str, dict], titles: dict[str, str], plt) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.6), facecolor=SURFACE)
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)
    names = list(comp)[::-1]
    for i, name in enumerate(names):
        c = comp[name]
        parts = [
            ("SSL (sin etiquetas)", c["ssl_train"], "#d3d1ca"),
            ("sonda AD", c["probe_ad"], "#eb6834"),
            ("sonda HC", c["probe_hc"], "#f4b393"),
            ("test AD", c["test_ad"], "#1c5cab"),
            ("test HC", c["test_hc"], "#86b6ef"),
        ]
        left = 0
        for label, n, colour in parts:
            ax.barh(
                i,
                n,
                left=left,
                color=colour,
                height=0.55,
                edgecolor=SURFACE,
                lw=2,
                label=label if i == 0 else None,
            )
            if n >= 60:  # narrower segments are named in the note at the end of the bar
                ax.text(left + n / 2, i, str(n), ha="center", va="center", fontsize=8, color=INK)
            left += n
        n_test = c["test_ad"] + c["test_hc"]
        note = f"test {n_test} = {c['test_ad']} AD + {c['test_hc']} HC ({c['test_ad'] / n_test:.0%} AD)"
        ax.text(
            left + 15,
            i,
            note,
            va="center",
            fontsize=8,
            color=MUTED,
            bbox={"fc": SURFACE, "ec": "none", "pad": 1},
        )
    ax.set_yticks(range(len(names)), [titles[n] for n in names], fontsize=8.5, color=INK)
    ax.set_xlabel(
        "sujetos (outer5: SSL y sonda de un pliegue; test sumado sobre los 5 pliegues)",
        fontsize=8.5,
        color=MUTED,
    )
    ax.set_xlim(0, max(sum(v for k, v in c.items() if k != "folds") for c in comp.values()) * 1.4)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.16))
    fig.tight_layout()
    fig.savefig(OUT / "splits.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


CURVE_PANELS = (
    ("test_auc", "Test, distribución real (AUROC)"),
    ("test_matched", "Test emparejado por edad (AUROC)"),
    ("cv_matched", "CV emparejada por edad (AUROC)"),
)
DELTA_PANELS = (
    ("vs_sin_ssl", "matched", "SSL 200 ép. − sin SSL, test emparejado"),
    ("vs_sin_ssl", "rep", "SSL 200 ép. − sin SSL, test distribución real"),
    ("vs_supervisado", "matched", "SSL 200 ép. − supervisado, test emparejado"),
    ("vs_supervisado", "rep", "SSL 200 ép. − supervisado, test distribución real"),
)
XS_ALL = (0, *EPOCHS)


def curve_panel(ax, res: dict, key: str, title: str) -> None:
    """AUROC ``key`` against the SSL epoch for every method, references as flat lines."""
    style(ax)
    vals, labels = [], []
    for method, curve in res["curves"].items():
        xs = [x for x in XS_ALL if x in curve]
        v = [curve[x].m[key] for x in xs]
        vals += v
        ax.plot(
            xs,
            v,
            color=METHODS[method][1],
            lw=2,
            marker="o",
            ms=6,
            mec=SURFACE,
            mew=1.5,
            label=method,
        )
        labels.append((v[-1], method, INK))
    for ref in ("Supervisado", "Volumen hipocampal"):
        colour, dash = REF_STYLE[ref]
        y = res["refs"][ref].m[key]
        ax.plot([0, 200], [y, y], color=colour, lw=1.5, ls=dash)
        labels.append((y, "supervisado" if ref == "Supervisado" else "volumen hipoc.", MUTED))
        vals.append(y)
    lo, hi = min(vals) - 0.02, max(vals) + 0.02
    ax.set_ylim(lo, hi)
    end_labels(ax, labels, 200, lo, hi)
    ax.set_xlim(-8, 292)
    ax.set_xticks(XS_ALL, ["0\n(sin SSL)", "50", "100", "150", "200"])
    ax.set_title(title, fontsize=10, color=INK, loc="left")


def plot_curves(results: dict[str, dict], titles: dict[str, str], plt) -> None:
    """curves.png: one row per split, one column per metric."""
    fig, axes = plt.subplots(
        len(results), 3, figsize=(15, 4.3 * len(results)), facecolor=SURFACE, squeeze=False
    )
    for row, (name, res) in enumerate(results.items()):
        for col, (key, title) in enumerate(CURVE_PANELS):
            curve_panel(axes[row, col], res, key, f"{title}\n{titles[name]}")
            if row == len(results) - 1:
                axes[row, col].set_xlabel("época de SSL", color=MUTED, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "curves.png", dpi=140, facecolor=SURFACE)
    plt.close(fig)


def plot_curves_matched(results: dict[str, dict], titles: dict[str, str], plt) -> None:
    """curves_emparejado.png: the headline metric only, one panel per split (readable in a PDF)."""
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 3.9), facecolor=SURFACE)
    for ax, (name, res) in zip(axes, results.items(), strict=True):
        curve_panel(ax, res, "test_matched", titles[name].replace(" (", "\n("))
        ax.set_xlabel("época de SSL", color=MUTED, fontsize=9)
    axes[0].set_ylabel("AUROC, test emparejado por edad", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "curves_emparejado.png", dpi=170, facecolor=SURFACE)
    plt.close(fig)


def plot_deltas(
    results: dict[str, dict],
    titles: dict[str, str],
    plt,
    panels: tuple = DELTA_PANELS,
    out: str = "deltas.png",
) -> None:
    """Paired Δ with 95 % CI of every SSL at 200 epochs, one panel per (reference, test)."""
    rows = [(name, method) for name, res in results.items() for method in res["delta"]]
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(4 * len(panels), 0.32 * len(rows) + 1.8),
        facecolor=SURFACE,
        sharey=True,
        sharex=True,
    )
    ypos = {}
    y = 0
    for name, res in results.items():
        for method in res["delta"]:
            ypos[(name, method)] = y
            y += 1
        y += 0.8
    for ax, (ref, key, title) in zip(axes, panels, strict=True):
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.axvline(0, color=MUTED, lw=1)
        if ref == "vs_sin_ssl":
            ax.axvline(0.05, color=MUTED, lw=1, ls=(0, (4, 3)))
            ax.text(0.05, -0.85, " meta +0,05", fontsize=7.5, color=MUTED, va="center")
        for (name, method), yy in ypos.items():
            d0, lo, hi = results[name]["delta"][method][ref][key]
            colour = METHODS[method][1]
            ax.plot([lo, hi], [yy, yy], color=colour, lw=2, solid_capstyle="round")
            ax.plot(d0, yy, "o", color=colour, ms=7, mec=SURFACE, mew=1.5)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("Δ AUROC (IC 95 %, bootstrap pareado por sujetos)", fontsize=8, color=MUTED)
    axes[0].set_yticks(
        list(ypos.values()),
        [f"{m}  ·  {titles[n].split(' (')[0]}" for n, m in ypos],
        fontsize=8,
        color=INK,
    )
    axes[0].set_ylim(
        max(ypos.values()) + 0.6, -1.2
    )  # inverted, with a band on top for the target label
    fig.tight_layout()
    fig.savefig(OUT / out, dpi=150 if len(panels) > 2 else 170, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------- report
def fmt_ci(t: list[float]) -> str:
    return f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def write_report(results: dict[str, dict], comp: dict[str, dict], titles: dict[str, str]) -> None:
    lines = [
        "# Prueba final: SSL a 200 épocas en tres splits",
        "",
        "Sujeto como unidad en todos los splits. El SSL nunca lee etiquetas. La sonda (protocolo v2) "
        "se entrena solo con sujetos etiquetados emparejados por edad. El test conserva la distribución "
        "real de OASIS3 (23 % AD, edades reales) y nunca lo ven ni el SSL ni la sonda. Regla de elección "
        "fijada antes de ver resultados: el veredicto se lee en el split con el test más grande (outer5).",
        "",
        "## Splits",
        "",
        "| Split | SSL sin etiquetas (sujetos) | Sonda AD / HC | Test AD / HC | Pliegues |",
        "|---|---|---|---|---|",
    ]
    for name, c in comp.items():
        lines.append(
            f"| {titles[name]} | {c['ssl_train']} | {c['probe_ad']} / {c['probe_hc']} | "
            f"{c['test_ad']} / {c['test_hc']} | {c['folds']} |"
        )
    for name, res in results.items():
        lines += [
            "",
            f"## {titles[name]}",
            "",
            "| Modelo | CV rep | CV emp. | Test AUROC | Test AUPR | Test F1-macro | Sens. | Espec. | Test AUROC emp. |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        sup = res["refs"]["Supervisado"]
        rows = [
            (f"{ref} (media de {len(s.members)} semillas)" if isinstance(s, SeedMean) else ref, s)
            for ref, s in res["refs"].items()
        ]
        rows += [(f"{m} 50 ép.", s) for m, s in res["ssl50"].items()]
        rows += [(f"{m} 200 ép.", c[200]) for m, c in res["curves"].items()]
        for label, s in rows:
            m = s.m
            lines.append(
                f"| {label} | {m['cv_rep']:.3f} | {m['cv_matched']:.3f} | {m['test_auc']:.3f} | "
                f"{m['test_aupr']:.3f} | {m['test_f1']:.3f} | {m['test_sens']:.2f} | "
                f"{m['test_spec']:.2f} | {m['test_matched']:.3f} |"
            )
        lines += [
            "",
            "| Modelo (200 ép.) | Δ vs sin SSL, emp. | Δ vs sin SSL, rep | Δ vs supervisado, emp. | Δ vs supervisado, rep |",
            "|---|---|---|---|---|",
        ]
        for m, d in res["delta"].items():
            lines.append(
                f"| {m} | {fmt_ci(d['vs_sin_ssl']['matched'])} | {fmt_ci(d['vs_sin_ssl']['rep'])} | "
                f"{fmt_ci(d['vs_supervisado']['matched'])} | {fmt_ci(d['vs_supervisado']['rep'])} |"
            )
        n = next(iter(res["refs"].values())).m
        lines += [
            "",
            f"Test: {n['n_test']} sujetos ({n['ad_test']} AD); subconjunto emparejado por edad "
            f"{n['n_matched']} (cada AD con hasta 2 HC a ≤ 2,5 años). rep = distribución real; "
            "emp. = emparejado por edad (sin atajo de edad); F1, sensibilidad y especificidad con el "
            "umbral elegido en la CV representativa de cada pliegue. Supervisado por semilla, test "
            "AUROC / emparejado: "
            + ", ".join(f"{m['test_auc']:.3f} / {m['test_matched']:.3f}" for m in sup.per_seed)
            + "; el SSL es 1 semilla por método, así que se compara con la media de las semillas.",
        ]
    lines += [
        "",
        "Figuras: `splits.png`, `curves.png`, `deltas.png` (sólo la métrica principal: "
        "`curves_emparejado.png`, `deltas_emparejado.png`).",
        "Generado con `scripts/5_reports/report_epochs200_splits.py`.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--simple-tag", default="ep200_f0w", help="fold-0 runs (ep200_f0 = the older runs)"
    )
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"]})
    OUT.mkdir(parents=True, exist_ok=True)
    specs = splits(args.simple_tag)
    titles = {k: v["title"] for k, v in specs.items()}
    results = {}
    for name, spec in specs.items():
        res = score_split(spec)
        if res is not None:
            results[name] = res
    comp = {name: composition(specs[name]) for name in results}
    write_report(results, comp, titles)
    plot_splits(comp, titles, plt)
    plot_curves(results, titles, plt)
    plot_deltas(results, titles, plt)
    plot_curves_matched(results, titles, plt)
    plot_deltas(
        results,
        titles,
        plt,
        panels=(DELTA_PANELS[0], DELTA_PANELS[2]),
        out="deltas_emparejado.png",
    )
    summary = {
        name: {
            "composition": comp[name],
            "refs": {k: s.m for k, s in res["refs"].items()},
            "ssl50": {k: s.m for k, s in res["ssl50"].items()},
            "curves": {m: {str(e): s.m for e, s in c.items()} for m, c in res["curves"].items()},
            "delta": res["delta"],
        }
        for name, res in results.items()
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("render_md_tables.py")),
            str(OUT / "REPORT.md"),
        ],
        check=False,
    )
    print((OUT / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
