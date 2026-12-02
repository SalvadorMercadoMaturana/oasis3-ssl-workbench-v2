#!/usr/bin/env python
"""Simple OASIS3 split like split_361_63_84: balanced labeled train/val, representative test.

    python scripts/2_splits/make_split_simple.py [--out campaign_ssl3d_runpod/split_simple] \
        [--leftover-hc drop|ssl] [--test-ad N]

Design (2026-11-27), the old 361/63/84 layout with a test as data arrive:

- ``test``: the representative test of ``split_qc`` fold 0 as it is (the cohort's AD:HC
  prevalence and real ages, after the cube QC): one session per subject.
  With ``--test-ad N`` (``split_simple40``: N = 80, 40 % of the AD) the test is drawn here
  instead: N AD and the HC at the cohort's HC:AD ratio, each class drawn proportionally over
  its strata of age tertile x hippocampal-volume tertile at the evaluated session (FreeSurfer
  L + R hippocampus over the brain volume, ``outer5/baselines/features.npz``; sessions
  without a parcellation are a stratum of their own), so the test and the CV share the
  within-class distributions of both, and the labeled HC of the CV are drawn on the same
  strata. A test of 39 AD has an AUROC standard error near 0.04; 80 AD bring it near 0.03.
- labeled ``train`` + ``val``: every remaining AD subject and as many HC subjects (1:1),
  the HC drawn at random proportionally over the HC age tertiles (seed 42). No age matching:
  each class keeps its own ages (AD older), so how much the representations follow age stays
  measurable. ``val`` takes 30 AD + 30 HC proportionally over each class's age tertiles.
- labeled ``train`` subjects keep every session (SSL draws one per subject each epoch);
  ``primary=1`` marks the evaluated session, the only one the probes read with
  ``data.probe_primary_only=true`` (the test and val subjects have that session only).
- subjects with another or mixed diagnosis: ``train``, SSL-only (``labeled=0``), every session.
- the HC left over by the 1:1 draw: dropped (``--leftover-hc drop``, as the old balanced
  manifest did) or SSL-only train subjects (``ssl``).

Sessions excluded by the cube QC (``split_qc/excluded.csv``) never appear; a subject whose
evaluated session was excluded is evaluated on its nearest remaining session in days.
Writes ``manifest.csv``, ``SPLIT.md``, ``split.json`` and ``sessions.txt`` (every LMDB key
of the manifest, for a cache subset).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from t5_ssl.data.splits import (  # noqa: E402
    MANIFEST_FIELDS,
    OASIS_SUBJECT,
    age_volume_strata,
    allocate,
    stratified_draw,
    tertile_strata,
    visit_day,
    write_split,
)
from t5_ssl.recipes import MANIFEST  # noqa: E402

ORIGINAL = ROOT / MANIFEST  # the balanced manifest every split re-partitions
CLINICAL = ROOT / "data/dementia/mni-dataset.csv"
CACHE_META = ROOT / "data/roi3d/hippo_s32.json"
QC = ROOT / "campaign_ssl3d_runpod/split_qc"
FEATURES = ROOT / "campaign_ssl3d_runpod/outer5/baselines/features.npz"
VAL_PER_CLASS = 30


def hippocampal_volume() -> dict[str, float]:
    """(L + R hippocampus) / brain volume per session from the aparc+aseg counts."""
    z = np.load(FEATURES, allow_pickle=True)
    names = list(z["aseg_names"])
    left, right, brain = (names.index(n) for n in ("hippocampus_L", "hippocampus_R", "brain"))
    return {
        str(i): float((a[left] + a[right]) / a[brain])
        for i, a in zip(z["idx"], z["aseg"], strict=True)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="campaign_ssl3d_runpod/split_simple")
    parser.add_argument("--leftover-hc", choices=("drop", "ssl"), default="drop")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--test-ad",
        type=int,
        default=None,
        help="draw a representative test of N AD (stratified by age and "
        "hippocampal volume) instead of split_qc fold 0's",
    )
    args = parser.parse_args()
    excluded = {r["idx"] for r in csv.DictReader((QC / "excluded.csv").open(encoding="utf-8"))}
    cached = set(json.loads(CACHE_META.read_text(encoding="utf-8"))["idx"])
    oasis = [
        r
        for r in csv.DictReader(CLINICAL.open(encoding="utf-8"))
        if r["study_name"].strip().upper() == "OASIS3"
    ]
    groups: dict[str, set[str]] = defaultdict(set)
    sessions: dict[str, list[dict]] = defaultdict(list)
    for r in oasis:
        subject = OASIS_SUBJECT.match(r["original_code"]).group(1)
        groups[subject].add(r["group"].strip().upper())  # the label uses every session
        if r["idx"] in cached and r["idx"] not in excluded:
            sessions[subject].append(r)
    for rs in sessions.values():
        rs.sort(key=lambda r: visit_day(r["original_code"]))
    original_primary = {
        row["subject"]: row["idx"]
        for row in csv.DictReader(ORIGINAL.open(encoding="utf-8"))
        if row["primary"] == "1"
    }
    by_idx = {r["idx"]: r for r in oasis}

    def label(subject: str) -> str:
        values = groups[subject]
        only = next(iter(values))
        return only if len(values) == 1 and only in ("AD", "HC") else "OTHER"

    def eval_session(subject: str) -> dict:
        """Return the original primary session (else the earliest), or the nearest kept one."""
        ref = (
            by_idx[original_primary[subject]]
            if subject in original_primary
            else min(
                (r for r in oasis if OASIS_SUBJECT.match(r["original_code"]).group(1) == subject),
                key=lambda r: visit_day(r["original_code"]),
            )
        )
        return min(
            sessions[subject],
            key=lambda r: abs(visit_day(r["original_code"]) - visit_day(ref["original_code"])),
        )

    def age(subject: str) -> float:
        return float(by_idx[evaluated[subject]]["age"])

    rng = random.Random(args.seed)
    if args.test_ad is None:  # split_qc fold 0's test, its sessions as they are
        test_rows = [
            r
            for r in csv.DictReader((QC / "fold0/manifest.csv").open(encoding="utf-8"))
            if r["split"] == "test"
        ]
        test: dict[str, dict | None] = {r["subject"]: r for r in test_rows}
        evaluated = {s: test[s]["idx"] if s in test else eval_session(s)["idx"] for s in sessions}
    else:  # drawn here: N AD + the HC at the cohort ratio, on age x volume strata
        evaluated = {s: eval_session(s)["idx"] for s in sessions}
        vol = hippocampal_volume()

        def volume(subject: str) -> float:
            return vol.get(evaluated[subject], float("nan"))

        everyone = {d: sorted(s for s in sessions if label(s) == d) for d in ("AD", "HC")}
        n_test_hc = round(args.test_ad * len(everyone["HC"]) / len(everyone["AD"]))
        drawn = stratified_draw(
            rng, args.test_ad, age_volume_strata(everyone["AD"], age, volume)
        ) + stratified_draw(rng, n_test_hc, age_volume_strata(everyone["HC"], age, volume))
        test = dict.fromkeys(drawn)
    pool = {
        d: sorted(s for s in sessions if label(s) == d and s not in test) for d in ("AD", "HC")
    }
    if args.test_ad is None:
        hc: list[str] = []
        for key, n in allocate(len(pool["AD"]), tertile_strata(pool["HC"], age)).items():
            hc += rng.sample(sorted(tertile_strata(pool["HC"], age)[key]), n)
    else:
        hc = stratified_draw(rng, len(pool["AD"]), age_volume_strata(pool["HC"], age, volume))
    labeled = {"AD": pool["AD"], "HC": sorted(hc)}
    val: set[str] = set()
    for members in labeled.values():
        strata = tertile_strata(members, age)
        for key, n in allocate(VAL_PER_CLASS, strata).items():
            val.update(rng.sample(sorted(strata[key]), n))
    is_labeled = set(labeled["AD"]) | set(labeled["HC"])
    leftover = sorted(set(pool["HC"]) - set(hc))

    def row_of(split: str, r: dict, subject: str, is_lab: bool) -> dict:
        return {
            "split": split,
            "subject": subject,
            "idx": r["idx"],
            "session": r["original_code"],
            "group": r["group"].strip().upper(),
            "primary": "1" if r["idx"] == evaluated[subject] else "0",
            "labeled": "1" if is_lab else "0",
        }

    rows: list[dict] = []
    for subject in sorted(sessions):
        if subject in test and test[subject] is not None:
            rows.append({k: test[subject][k] for k in MANIFEST_FIELDS})
        elif subject in test:
            rows.append(row_of("test", by_idx[evaluated[subject]], subject, True))
        elif subject in val:
            rows.append(row_of("val", by_idx[evaluated[subject]], subject, True))
        elif subject in is_labeled:
            rows += [row_of("train", r, subject, True) for r in sessions[subject]]
        elif label(subject) == "OTHER" or (args.leftover_hc == "ssl" and subject in leftover):
            rows += [row_of("train", r, subject, False) for r in sessions[subject]]
    assert all(r["idx"] in cached and r["idx"] not in excluded for r in rows)
    primaries = defaultdict(int)
    for r in rows:
        primaries[r["subject"]] += r["primary"] == "1"
    assert all(n == 1 for n in primaries.values()), "one evaluated session per subject"
    n_ad = len(labeled["AD"])
    n_test = (sum(label(s) == "AD" for s in test), sum(label(s) == "HC" for s in test))
    strata_note = (
        "tercil de edad"
        if args.test_ad is None
        else "tercil de edad × tercil de volumen hipocampal"
    )
    write_split(
        ROOT / args.out,
        rows,
        label,
        age,
        "Split simple: CV balanceada, test representativo",
        [
            (
                f"Test: el representativo de `split_qc` pliegue 0 ({n_test[0]} AD + {n_test[1]} HC, "
                "prevalencia y edades reales de la cohorte), una sesión por sujeto."
                if args.test_ad is None
                else f"Test sorteado aquí ({n_test[0]} AD + {n_test[1]} HC, la razón HC:AD de la "
                "cohorte), cada clase por estrato de tercil de edad × tercil de volumen hipocampal "
                "(FreeSurfer, sesión evaluada), una sesión por sujeto."
            ),
            f"Train/val etiquetados balanceados 1:1: los {n_ad} AD restantes y {n_ad} HC al azar "
            f"por {strata_note} de los HC, sin emparejar por edad (cada clase conserva sus "
            f"edades). Validación {VAL_PER_CLASS} + {VAL_PER_CLASS}.",
            "Los sujetos de train guardan todas sus sesiones para el SSL; `primary=1` marca la "
            "sesión evaluada, la única que leen los probes con `data.probe_primary_only=true`.",
            "Otros diagnósticos: train, solo-SSL, todas sus sesiones. "
            f"HC sobrantes del sorteo 1:1 ({len(leftover)}): "
            + ("fuera del split." if args.leftover_hc == "drop" else "solo-SSL en train."),
            "Ninguna de las sesiones excluidas por el QC de los cubos (`split_qc/excluded.csv`) aparece.",
            "Generado con `scripts/2_splits/make_split_simple.py`.",
        ],
    )
    out = ROOT / args.out
    (out / "sessions.txt").write_text(
        "\n".join(sorted(r["idx"] for r in rows)) + "\n", encoding="utf-8"
    )
    print(f"{len(rows)} sessions; leftover HC {len(leftover)} ({args.leftover_hc})")


if __name__ == "__main__":
    main()
