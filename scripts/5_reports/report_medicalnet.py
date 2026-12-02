#!/usr/bin/env python
"""Native 3D medical weights vs ImageNet inflated (2026-11-26), on the QC-filtered splits.

    python scripts/5_reports/report_medicalnet.py

Question: does one SSL method (VICReg, its tuned recipe, 50 epochs, seed 1) do better when its
encoder starts from weights learned on 3D medical volumes instead of ConvNeXt-T with
ImageNet-1k weights inflated to 3D? VICReg is the cheapest of the four methods per run on
every encoder (10 / 24 / 30 min for ConvNeXt / MedicalNet / SFCN on a shared 3090, against
12-39 min for BYOL, DINOv2 and rotation). The other three methods were started on ConvNeXt,
MedicalNet and SFCN and then stopped to save balance (user's decision, 2026-11-26), so their
runs in ``runs/`` cover folds 0-2 or 0-3 only and are not reported (``SSL`` below). Weight
families (t5_ssl.recipes.BACKBONES; every hemisphere cube through the shared encoder,
embeddings concatenated):

- ``cq``: ConvNeXt-T ImageNet-1k inflated (the reference of every earlier campaign);
- ``mn``: MedicalNet ResNet-10 (Med3D, segmentation on 23 CT/MRI datasets), ``mednet10_x2``;
- ``sf``: SFCN brain age (UK Biobank T1), ``sf_backbone`` chosen below;
- ``sc``: ResNet-18 of 3D-Neuro-SimCLR (SimCLR on ~45k public T1 scans), chosen below.

SFCN and SimCLR ingestion (resolution, intensity normalization, embedding width) was chosen
before any SSL run by the frozen start on fold 0 (tag ``scr_init_f0``): highest age-matched CV
AUROC; the test was not looked at. Both chosen ingestions are upsampled, so they train as
``<name>_ck``: their full-resolution blocks run in checkpointed chunks of 16 volumes
(identical frozen embeddings; BatchNorm statistics per chunk while training). MedicalNet's ``mednet10_x2`` came from the same rule in the
2026-11-22 ingestion campaign.

Splits: ``split_qc`` (scripts/2_splits/make_split_qc.py) = split_deploy + split_outer5
without the 35 sessions whose cube is not anatomy (scripts/1_data/qc_hippo_cubes.py): each
OASIS3 AD/HC subject left is tested once, 858 subjects (198 AD). Probe = protocol v2;
headline = age-matched test AUROC on the pooled test; Δ = paired bootstrap over test
subjects (2000 draws, 95 % interval). CV = mean over the five folds.

Also: the effect of the QC itself, ConvNeXt-T on ``split_qc`` vs the same recipe on the
unfiltered splits (deploy/outer5 runs), scored on the 858 shared test subjects.

Runs in ``campaign_ssl3d_runpod/medicalnet/runs/<tag>_f<k>`` and ``<tag>_init_f<k>``.
Writes ``campaign_ssl3d_runpod/medicalnet/``: ``REPORT.md``, ``summary.json``,
``pesos_medicos_emparejado.png``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from report_epochs200_splits import (  # noqa: E402
    DEP,
    INIT,
    METHODS,
    O5,
    SUF,
    Scored,
    delta,
    volume_doc,
)
from report_epochs200_splits import manifest as old_manifest  # noqa: E402

from t5_ssl.evaluation import protocol_v2 as pp  # noqa: E402

CAMPAIGN = HERE.parents[1] / "campaign_ssl3d_runpod"
OUT = CAMPAIGN / "medicalnet"
RUNS = OUT / "runs"
FOLDS = range(5)
DRAWS = 2000
# tag: (label, backbone name or None = chosen by the screen, screen prefix, colour)
FAMILIES = {
    "cq": ("ConvNeXt-T ImageNet", "convnext_tiny", None, "#2a78d6"),
    "mn": ("MedicalNet-10", "mednet10_x2", None, "#eb6834"),
    "sf": ("SFCN edad cerebral", None, "sfcn", "#1baf7a"),
    "sc": ("SimCLR cerebro", None, "simclr18", "#6250d6"),
}
SSL = {m: METHODS[m] for m in ("VICReg",)}  # the reported method(s); see the docstring


def manifest(k: int) -> Path:
    return CAMPAIGN / f"split_qc/fold{k}/manifest.csv"


def seed1(root: Path, tag: str, name: str) -> dict | None:
    docs = [d for d in pp.load_runs(root, tag, name) if d["run"].endswith("_s1")]
    return docs[0] if docs else None


def screen() -> tuple[list[dict], dict[str, str]]:
    """Frozen fold-0 start of every screened ingestion; the best age-matched CV per family."""
    rows = []
    for run in sorted((RUNS / "scr_init_f0").glob("vicreg_init__bb*_s1")):
        doc = seed1(RUNS, "scr_init_f0", run.name[:-3])
        if doc is None:
            continue
        name = run.name.split("__bb")[1].rsplit("__roi", 1)[0]
        ens = pp.ensemble([doc], pp.session_ages(manifest(0)))
        rows.append(
            {
                "backbone": name,
                "cv_matched": ens["cv_matched"]["auc"],
                "cv_rep": ens["cv_rep"]["auc"],
            }
        )
    chosen = {}
    for prefix in ("sfcn", "simclr18"):
        cands = [r for r in rows if r["backbone"].startswith(prefix)]
        if cands:
            chosen[prefix] = max(cands, key=lambda r: r["cv_matched"])["backbone"]
    return rows, chosen


class FoldScored(Scored):
    """Scored plus the fold of every pooled test subject (for the per-fold table)."""

    def __init__(self, docs: list[dict], ages: list[dict[str, float]]):
        super().__init__(docs, ages)
        self.fold = np.concatenate(
            [np.full(len(d["scores"]["test_subjects"]), k) for k, d in enumerate(docs)]
        )

    def per_fold_matched(self) -> list[float]:
        out = []
        for k in FOLDS:
            rows = np.flatnonzero(self.fold == k)
            subs = [self.subjects[i] for i in rows]
            keep = rows[pp.age_matched_subset(subs, self.y[rows], self.ages)]
            out.append(pp.auc(self.y[keep], self.p[keep]))
        return out


def boot_ci(s: Scored, rows: np.ndarray, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    y, p = s.y[rows], s.p[rows]
    vals = []
    for _ in range(DRAWS):
        i = rng.integers(0, len(rows), len(rows))
        if 0 < y[i].sum() < len(i):
            vals.append(pp.auc(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def fmt(d: list[float]) -> str:
    star = " *" if d[1] > 0 or d[2] < 0 else ""
    return f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]{star}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    screen_rows, chosen = screen()
    # the chosen ingestion trains with its upsampled blocks checkpointed (``_ck``; recipes)
    backbone = {
        tag: name or (chosen[prefix] + "_ck" if prefix in chosen else None)
        for tag, (_, name, prefix, _) in FAMILIES.items()
    }
    ages = [pp.session_ages(manifest(k)) for k in FOLDS]
    res: dict[str, FoldScored] = {}
    missing = []

    def add(label: str, docs: list[dict | None], fold_ages=ages) -> None:
        if all(d is not None for d in docs):
            res[label] = FoldScored(docs, fold_ages)
        else:
            missing.append(
                f"{label} (pliegues {[k for k, d in zip(FOLDS, docs, strict=True) if d is None]})"
            )

    for tag, (label, _, _, _) in FAMILIES.items():
        bb = backbone[tag]
        if bb is None:
            missing.append(f"{label}: screening incompleto")
            continue
        suf = f"__bb{bb}__roi32"
        add(f"sin SSL {label}", [seed1(RUNS, f"{tag}_init_f{k}", INIT + suf) for k in FOLDS])
        for method, (name, _) in SSL.items():
            add(f"{method} {label}", [seed1(RUNS, f"{tag}_f{k}", name + suf) for k in FOLDS])
    init_cq = [seed1(RUNS, f"cq_init_f{k}", INIT + SUF) for k in FOLDS]
    if all(d is not None for d in init_cq):
        res["Volumen hipocampal"] = FoldScored(
            [volume_doc(d, a, manifest(k)) for d, a, k in zip(init_cq, ages, FOLDS, strict=True)],
            ages,
        )
    # the same ConvNeXt-T recipe on the unfiltered splits (880 test subjects)
    old_ages = [pp.session_ages(old_manifest(k)) for k in FOLDS]
    old_src = {"VICReg": "v2_ssl", "BYOL": "v2_ssl", "DINOv2": "dino_fix", "Rotación": None}
    old = {}
    for method, (name, _) in SSL.items():
        docs = [
            seed1(
                *(
                    (DEP, old_src[method])
                    if k == 0 and old_src[method]
                    else (O5, "pretext_tune")
                    if k == 0
                    else (O5, f"outer_f{k}")
                ),
                name + SUF,
            )
            for k in FOLDS
        ]
        if all(d is not None for d in docs):
            old[method] = FoldScored(docs, old_ages)
    docs = [
        seed1(*((DEP, "dep50_init") if k == 0 else (O5, f"outer_f{k}_init")), INIT + SUF)
        for k in FOLDS
    ]
    if all(d is not None for d in docs):
        old["sin SSL"] = FoldScored(docs, old_ages)

    qc = json.loads((OUT / "qc/summary.json").read_text(encoding="utf-8"))
    split_qc = json.loads((CAMPAIGN / "split_qc/summary.json").read_text(encoding="utf-8"))
    lines = [
        "# Pesos médicos 3D nativos vs ConvNeXt-T ImageNet inflado",
        "",
        f"Un método SSL ({', '.join(SSL)}, el más barato por corrida en todos los encoders) "
        "con su receta de siempre, 50 épocas, semilla 1, sobre los 5 pliegues de `split_qc` "
        "(cada sujeto AD/HC en test una vez). Sólo cambia el encoder y sus pesos de partida. "
        "Sonda = protocolo v2. Métrica principal: AUROC en el test emparejado por edad (test "
        "unido). Δ = bootstrap pareado sobre los sujetos de test, * = IC 95 % sin el 0.",
        "",
    ]
    pct = qc["percentiles"]
    lines += [
        "## 1. QC de la ingesta (antes de entrenar)",
        "",
        f"- {qc['sessions']} sesiones de los 5 manifiestos; {qc['with_roi']} tienen aseg "
        f"propio: en todas, el 100 % de ambos hipocampos cae dentro del cubo evaluado "
        f"(mín. izq. {pct['left_inside']['0']:.0%}, der. {pct['right_inside']['0']:.0%}); "
        f"desplazamiento del centroide ≤ "
        f"{max(pct['left_offset_mm']['100'], pct['right_offset_mm']['100']):.1f} mm.",
        f"- Caché = LMDB (diferencia máxima {qc['cache_max_abs_diff']:.1e}).",
        f"- {split_qc['excluded_sessions']} sesiones sin aseg con el cubo descorrelacionado "
        f"del cubo mediano (r < 0,85; las demás sin aseg ≥ 0,92) son registros fallidos: "
        f"cabeza rotada o corrida, cráneo y cuello dentro del cubo. Se excluyen "
        f"(`split_qc/excluded.csv`); el test unido pasa de 880 a "
        f"{sum(split_qc['test_pooled'].values())} sujetos "
        f"({split_qc['test_pooled']['AD']} AD).",
        "",
    ]
    if screen_rows:
        lines += [
            "## 2. Elección de la ingesta de SFCN y SimCLR (inicio congelado, pliegue 0)",
            "",
            "| Ingesta | CV emparejada | CV representativa |",
            "|---|---:|---:|",
        ]
        for r in sorted(screen_rows, key=lambda r: -r["cv_matched"]):
            mark = " **(elegida)**" if r["backbone"] in chosen.values() else ""
            lines.append(
                f"| `{r['backbone']}`{mark} | {r['cv_matched']:.3f} | {r['cv_rep']:.3f} |"
            )
        lines.append("")
    if missing:
        lines += ["Faltan: " + "; ".join(missing), ""]

    order = ["Volumen hipocampal"] + [f"sin SSL {f[0]}" for f in FAMILIES.values()]
    order += [f"{m} {f[0]}" for m in SSL for f in FAMILIES.values()]
    summary = {
        "backbones": backbone,
        "screen": screen_rows,
        "models": {},
        "deltas": {},
        "per_fold_test_matched": {},
        "qc_effect": {},
    }
    lines += [
        "## 3. Métricas (test unido; CV = media de los 5 pliegues)",
        "",
        "| Modelo | CV emparejada | **Test emparejado** [IC 95 %] | Test AUROC | Test AUPR "
        "| Test F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in order:
        if label not in res:
            continue
        s, m = res[label], res[label].m
        ci = boot_ci(s, s.matched)
        summary["models"][label] = {**m, "test_matched_ci": ci}
        lines.append(
            f"| {label} | {m['cv_matched']:.3f} | **{m['test_matched']:.3f}** "
            f"[{ci[0]:.3f}, {ci[1]:.3f}] | {m['test_auc']:.3f} | {m['test_aupr']:.3f} | "
            f"{m['test_f1']:.3f} |"
        )
    n0 = next(iter(res.values())) if res else None
    if n0 is not None:
        lines += [
            "",
            f"Test unido: {n0.m['n_test']} sujetos ({n0.m['ad_test']} AD); "
            f"emparejado por edad: {n0.m['n_matched']}.",
            "",
        ]

    ref = FAMILIES["cq"][0]
    comparisons = []
    for tag, (label, _, _, _) in FAMILIES.items():
        if tag == "cq":
            continue
        comparisons.append((f"sin SSL {label}", f"sin SSL {ref}"))
        for method in SSL:
            comparisons += [
                (f"{method} {label}", f"{method} {ref}"),
                (f"{method} {label}", f"sin SSL {label}"),
            ]
    for method in SSL:
        comparisons.append((f"{method} {ref}", f"sin SSL {ref}"))
        comparisons += [(f"{method} {f[0]}", "Volumen hipocampal") for f in FAMILIES.values()]
    lines += [
        "## 4. Diferencias pareadas (test unido)",
        "",
        "| A − B | Δ test emparejado | Δ test distribución real |",
        "|---|---|---|",
    ]
    for a, b in comparisons:
        if a in res and b in res:
            d = delta(res[a], res[b])
            summary["deltas"][f"{a} - {b}"] = d
            lines.append(f"| {a} − {b} | {fmt(d['matched'])} | {fmt(d['rep'])} |")
    lines.append("")

    lines += [
        "## 5. Pliegue a pliegue (AUROC del test emparejado de cada pliegue)",
        "",
        "| Modelo | " + " | ".join(f"pl. {k}" for k in FOLDS) + " |",
        "|---|" + "---:|" * len(FOLDS),
    ]
    for label in order:
        if label in res:
            vals = res[label].per_fold_matched()
            summary["per_fold_test_matched"][label] = vals
            lines.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    lines.append("")

    if old:
        lines += [
            "## 6. Efecto del QC: ConvNeXt-T sobre `split_qc` − la misma receta sobre los "
            "splits sin filtrar",
            "",
            "Puntuado sobre los sujetos de test comunes (los del split filtrado). La sonda "
            "y el SSL del split filtrado no vieron las 35 sesiones malas.",
            "",
            "| Modelo | Δ test emparejado | Δ test distribución real |",
            "|---|---|---|",
        ]
        for key, s_old in old.items():
            label = f"{key} {ref}"
            if label in res:
                d = delta(res[label], s_old)
                summary["qc_effect"][key] = d
                lines.append(f"| {label} | {fmt(d['matched'])} | {fmt(d['rep'])} |")
        lines.append("")

    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if res:
        plot(summary)
    print("\n".join(lines))


def plot(summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#2b2b28", "#6f6e69", "#e6e5e0", "#fcfcfb"
    groups = ["sin SSL", *SSL]
    fig, ax = plt.subplots(figsize=(3 + 2.2 * len(groups), 4.4), facecolor=surface)
    ax.set_facecolor(surface)
    fams = list(FAMILIES.values())
    width = 0.8 / len(fams)
    for i, g in enumerate(groups):
        for j, (label, _, _, colour) in enumerate(fams):
            key = f"sin SSL {label}" if g == "sin SSL" else f"{g} {label}"
            m = summary["models"].get(key)
            if m is None:
                continue
            x = i + (j - (len(fams) - 1) / 2) * width
            lo, hi = m["test_matched_ci"]
            ax.plot([x, x], [lo, hi], color=colour, lw=2, alpha=0.45, solid_capstyle="round")
            ax.plot(
                x, m["test_matched"], "o", color=colour, ms=6.5, label=label if i == 0 else None
            )
    vol = summary["models"].get("Volumen hipocampal")
    if vol:
        ax.axhline(vol["test_matched"], color=muted, lw=1, ls=(0, (1, 2)))
        ax.text(
            len(groups) - 0.5,
            vol["test_matched"] + 0.004,
            f"volumen hipocampal {vol['test_matched']:.3f}",
            fontsize=7.5,
            color=muted,
            ha="right",
        )
    ax.set_xticks(range(len(groups)), groups, fontsize=9, color=ink)
    ax.set_ylabel("AUROC test emparejado por edad (test unido)", fontsize=8.5, color=muted)
    ax.grid(axis="y", color=grid, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=muted, labelsize=8)
    ax.legend(
        frameon=False, fontsize=8, loc="upper center", ncol=len(fams), bbox_to_anchor=(0.5, 1.12)
    )
    ax.set_title(
        "50 épocas, semilla 1; barras = IC 95 % bootstrap",
        fontsize=8,
        color=muted,
        loc="left",
        pad=22,
    )
    fig.tight_layout()
    fig.savefig(OUT / "pesos_medicos_emparejado.png", dpi=150, facecolor=surface)
    plt.close(fig)


if __name__ == "__main__":
    main()
