#!/usr/bin/env python
"""Label budgets of the frozen probes (CPU): 10-100 % of the labels, the same subjects as fine-tuning.

    python scripts/4_evaluate/label_budget_probes.py [--names in1k_init P_rot_s1 ...] [--out FILE]

For every frozen encoder (``emb_all/<name>.npz`` of split_simple40, embedded by
scripts/4_evaluate/embed_all.py) and every fraction of ``protocol_v2.LABEL_FRACTIONS`` of the
240 labeled CV subjects (120 AD + 120 HC), the protocol-v2 probe (standardization +
class-balanced logistic regression, C by inner 3-fold log-loss) is fit on
``protocol_v2.label_subset(..., draw)`` and scored on the split_simple40 test (80 AD +
270 HC): AUROC, AUPR and the age-conditional AUROC. Every encoder gets draws 1..``--draws``
(10): the probe is cheap, and 3 draws left the curves noisy (+-0.03 at 10 %). The GPU
fine-tuning runs of scripts/3_train/jobs_finetune.py (``B_*_s<k>``) use draw ``k`` = seed
1..3, so they read the same labeled subjects as the first three probe draws.

Writes (merges into) ``campaign_ssl3d_runpod/split_simple40/label_budget_probes.json``:
``{name: {"<fraction>": {draw, n_ad, n_hc, C, auc, aupr, auc_age}}}``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from t5_ssl.evaluation import protocol_v2 as pp  # noqa: E402

S40 = ROOT / "campaign_ssl3d_runpod/split_simple40"
MANIFEST = ROOT / "campaign_ssl3d_runpod/split_simple40L/manifest.csv"
DEFAULT_NAMES = (
    ["in1k_init", "in1k_random", "mn_init"]
    + [f"{t}_s{k}" for t in ("P_rot", "P_byol", "P_vicreg", "A_geoph") for k in (1, 2, 3)]
    + [f"S_{m}_s{k}" for m in ("rot", "byol", "vicreg", "dino") for k in (1, 2, 3)]
)


def reference() -> dict:
    """CV (labeled) and test subjects, labels and primary sessions of split_simple40."""
    (path,) = (S40 / "runs/s40_init").glob("*/embeddings.npz")
    z = np.load(path, allow_pickle=True)
    with MANIFEST.open(encoding="utf-8") as stream:
        primary = {r["subject"]: r["idx"] for r in csv.DictReader(stream) if r["primary"] == "1"}
    ref = {}
    for part in ("cv", "test"):
        subjects = [str(s) for s in z[f"{part}_subjects"]]
        ref[part] = {
            "subjects": subjects,
            "y": np.asarray(z[f"{part}_y"]).astype(int),
            "idx": [primary[s] for s in subjects],
        }
    ages = pp.session_ages(MANIFEST)
    ref["test"]["age"] = np.array([ages[s] for s in ref["test"]["subjects"]])
    return ref


def run(name: str, ref: dict, draws: list[int]) -> dict:
    z = np.load(S40 / "emb_all" / f"{name}.npz", allow_pickle=True)
    row = {str(k): i for i, k in enumerate(z["idx"])}
    x = {part: z["x"][[row[i] for i in ref[part]["idx"]]] for part in ("cv", "test")}
    cv_s, cv_y, te = ref["cv"]["subjects"], ref["cv"]["y"], ref["test"]
    pos = {s: i for i, s in enumerate(cv_s)}
    out: dict[str, list[dict]] = {}
    for fraction in pp.LABEL_FRACTIONS:
        for draw in draws:
            kept = [pos[s] for s in pp.label_subset(cv_s, cv_y, fraction, draw)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                probe = pp.make_probe().fit(x["cv"][kept], cv_y[kept])
            s = probe.decision_function(x["test"])
            out.setdefault(f"{fraction:g}", []).append(
                {
                    "draw": draw,
                    "n_ad": int(cv_y[kept].sum()),
                    "n_hc": int((cv_y[kept] == 0).sum()),
                    "C": pp.chosen_c(probe),
                    "auc": pp.auc(te["y"], s),
                    "aupr": pp.aupr(te["y"], s),
                    "auc_age": pp.auc_age(te["y"], s, te["age"]),
                }
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--names", nargs="+", default=DEFAULT_NAMES)
    ap.add_argument("--out", type=Path, default=S40 / "label_budget_probes.json")
    ap.add_argument("--draws", type=int, default=10)
    args = ap.parse_args()
    ref = reference()
    doc = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    for name in args.names:
        if not (S40 / "emb_all" / f"{name}.npz").is_file():
            print(f"{name}: no emb_all/{name}.npz, skipped", flush=True)
            continue
        t0 = time.time()
        doc[name] = run(name, ref, list(range(1, args.draws + 1)))
        aucs = "  ".join(
            f"{f}: {np.mean([d['auc'] for d in v]):.3f}" for f, v in doc[name].items()
        )
        print(f"{name} ({time.time() - t0:.0f} s)  {aucs}", flush=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
