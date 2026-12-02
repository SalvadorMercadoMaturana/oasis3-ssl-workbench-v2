#!/usr/bin/env python
"""BraTS 2020 split in the layout of split_simple40: balanced labeled CV, representative test.

    python scripts/2_splits/make_split_brats.py [--out campaign_ssl3d_runpod/brats_ssl]

Task: glioma grade, **LGG (positive, the minority class as AD) vs HGG**, one scan per
subject, from the 369 training subjects of BraTS 2020 (76 LGG, 293 HGG). Source = the
institution / collection in the BraTS 2019 ID (2013, CBICA, TCIA01..13, TMC; ``2020new``
for the 34 HGG added in 2020): grade and source are confounded (CBICA and TCIA01..08 are
HGG only, TCIA09..13 LGG only), so every draw keeps each source's share.

- ``test``: 40 % of each grade (30 LGG + 117 HGG, the cohort prevalence 0.21), each grade
  allocated over its sources by largest remainder and, within a source, taken at evenly
  spaced ranks of whole-tumor volume (random offset, seed 0): test and CV share the
  within-grade distributions of source and tumor size.
- labeled ``train`` + ``val`` (the CV, balanced 1:1 as split_simple40): the 46 remaining
  LGG and 46 HGG drawn the same way from the remaining HGG. ``val`` = 12 LGG + 12 HGG
  (monitoring of the SSL loss only; the probes' CV pools train + val).
- SSL-only ``train`` rows (``labeled=0``): the 130 HGG left over by the 1:1 draw (the pool
  of the representative CV, as the leftover HC of split_simple40) and the 125 subjects of
  the BraTS 2020 validation set (no grade, no segmentation). No test subject is ever seen by
  SSL.

Writes, under ``--out``: ``manifest.csv`` (split, subject, idx, session, group, primary,
labeled), ``subjects.csv`` (per subject: split, set, grade, source, age, survival, tumor
volumes; the labels of the offline evaluation), ``SPLIT.md`` and ``split.json``; and
``data/brats2020/clinical_ssl.csv``: the clinical CSV the datamodule reads
(``study_name=BRATS``, a single-session study; ``group`` = LGG / HGG / UNK, never AD/HC,
so no probe or supervised label reaches training).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ZIP = REPO / "data/brats2020/brats20.zip"
TRAIN = "BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/"
VALIDATION = "BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData/"
TEST_FRACTION, VAL_PER_GRADE = 0.4, 12


def read_csv(zf: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.TextIOWrapper(zf.open(name), encoding="utf-8-sig")))


def source(row: dict[str, str]) -> str:
    """Institution of a BraTS 2019 ID: BraTS19_2013_10_1 -> 2013, BraTS19_TCIA01_131_1 -> TCIA01."""
    ident = row["BraTS_2019_subject_ID"]
    return "2020new" if ident in ("", "NA") else ident.split("_")[1]


def largest_remainder(sizes: dict[str, int], total: int) -> dict[str, int]:
    n = sum(sizes.values())
    quota = {k: total * v / n for k, v in sizes.items()}
    out = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (out[k] - quota[k], k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def draw(subjects: list[dict], n: int, rng: random.Random) -> list[dict]:
    """N subjects spread over sources by share and, within a source, over tumor volume."""
    by_source: dict[str, list[dict]] = defaultdict(list)
    for s in subjects:
        by_source[s["source"]].append(s)
    chosen = []
    for src, k in largest_remainder({s: len(v) for s, v in by_source.items()}, n).items():
        pool = sorted(by_source[src], key=lambda s: (s["tumor_mm3"], s["subject"]))
        offset = rng.random()
        chosen += [pool[int((i + offset) * len(pool) / k)] for i in range(k)]
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=REPO / "campaign_ssl3d_runpod/brats_ssl")
    parser.add_argument("--clinical", type=Path, default=REPO / "data/brats2020/clinical_ssl.csv")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    with zipfile.ZipFile(ZIP) as zf:
        mapping = read_csv(zf, TRAIN + "name_mapping.csv")
        survival = {r["Brats20ID"]: r for r in read_csv(zf, TRAIN + "survival_info.csv")}
        valid = read_csv(zf, VALIDATION + "name_mapping_validation_data.csv")
    volumes = {
        r["subject"]: r
        for r in csv.DictReader((REPO / "data/brats2020/subjects.csv").open(encoding="utf-8"))
    }
    subjects = []
    for r in mapping:
        sid = r["BraTS_2020_subject_ID"]
        v, s = volumes[sid], survival.get(sid, {})
        if v["grade"] != r["Grade"]:
            raise ValueError(f"{sid}: grade {v['grade']} vs {r['Grade']}")
        subjects.append(
            {
                "subject": sid,
                "set": "training",
                "grade": r["Grade"],
                "source": source(r),
                "tcga_id": r["TCGA_TCIA_subject_ID"],
                "age": s.get("Age", ""),
                "survival_days": s.get("Survival_days", ""),
                "resection": s.get("Extent_of_Resection", ""),
                **{k: int(v[k]) for k in ("vol_ncr_mm3", "vol_ed_mm3", "vol_et_mm3", "tumor_mm3")},
            }
        )
    split: dict[str, str] = {}
    labeled: dict[str, str] = {}
    for grade in ("LGG", "HGG"):
        pool = [s for s in subjects if s["grade"] == grade]
        for s in draw(pool, round(TEST_FRACTION * len(pool)), rng):
            split[s["subject"]] = "test"
    lgg_rest = [s for s in subjects if s["grade"] == "LGG" and s["subject"] not in split]
    hgg_rest = [s for s in subjects if s["grade"] == "HGG" and s["subject"] not in split]
    hgg_cv = draw(hgg_rest, len(lgg_rest), rng)
    cv = {"LGG": lgg_rest, "HGG": hgg_cv}
    for grade, pool in cv.items():
        val = {s["subject"] for s in draw(pool, VAL_PER_GRADE, rng)}
        for s in pool:
            split[s["subject"]] = "val" if s["subject"] in val else "train"
    cv_ids = {s["subject"] for pool in cv.values() for s in pool}
    for s in hgg_rest:
        if s["subject"] not in cv_ids:
            split[s["subject"]], labeled[s["subject"]] = "train", "0"
    for r in valid:
        sid = r["BraTS_2020_subject_ID"]
        subjects.append(
            {
                "subject": sid,
                "set": "validation",
                "grade": "UNK",
                "source": source(r),
                "tcga_id": r["TCGA_TCIA_subject_ID"],
                "age": "",
                "survival_days": "",
                "resection": "",
                "vol_ncr_mm3": "",
                "vol_ed_mm3": "",
                "vol_et_mm3": "",
                "tumor_mm3": "",
            }
        )
        split[sid], labeled[sid] = "train", "0"
    for s in subjects:
        s["split"], s["labeled"] = split[s["subject"]], labeled.get(s["subject"], "1")
        s["role"] = (
            "test"
            if s["split"] == "test"
            else "cv"
            if s["labeled"] == "1"
            else "ssl_pool_hgg"
            if s["set"] == "training"
            else "ssl_unlabeled"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    order = {"train": 0, "val": 1, "test": 2}
    subjects.sort(key=lambda s: (order[s["split"]], s["subject"]))
    with (args.out / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["split", "subject", "idx", "session", "group", "primary", "labeled"])
        for s in subjects:
            w.writerow(
                [s["split"], s["subject"], s["subject"], s["subject"], s["grade"], 1, s["labeled"]]
            )
    fields = [
        "subject",
        "split",
        "role",
        "labeled",
        "set",
        "grade",
        "source",
        "tcga_id",
        "age",
        "survival_days",
        "resection",
        "vol_ncr_mm3",
        "vol_ed_mm3",
        "vol_et_mm3",
        "tumor_mm3",
    ]
    with (args.out / "subjects.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(subjects)
    with args.clinical.open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "idx",
                "study_name",
                "original_code",
                "has_roi",
                "age",
                "sex",
                "group",
                "diagnosis",
                "education",
            ]
        )
        for s in sorted(subjects, key=lambda s: s["subject"]):
            w.writerow(
                [s["subject"], "BRATS", s["subject"], True, s["age"], "", s["grade"], "-", ""]
            )

    def median(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else float("nan")

    rows, summary = [], {}
    for role in ("cv", "test", "ssl_pool_hgg", "ssl_unlabeled"):
        group = [s for s in subjects if s["role"] == role]
        grades = Counter(s["grade"] for s in group)
        splits = Counter(s["split"] for s in group)
        vol = {
            g: median([s["tumor_mm3"] / 1000 for s in group if s["grade"] == g])
            for g in ("LGG", "HGG")
        }
        src = Counter(s["source"] for s in group)
        summary[role] = {
            "n": len(group),
            "grades": dict(grades),
            "splits": dict(splits),
            "sources": dict(sorted(src.items())),
            "median_tumor_cm3": {g: (round(v, 1) if v == v else None) for g, v in vol.items()},
        }
        rows.append(
            f"| {role} | {len(group)} | {grades.get('LGG', 0)} | {grades.get('HGG', 0)} | "
            f"{grades.get('UNK', 0)} | {', '.join(f'{k} {v}' for k, v in sorted(splits.items()))} | "
            f"{vol['LGG']:.0f} / {vol['HGG']:.0f} | "
            f"{', '.join(f'{k} {v}' for k, v in sorted(src.items()))} |"
        )
    ssl = [s for s in subjects if s["split"] == "train"]
    summary["ssl_items_per_epoch"] = len(ssl)
    (args.out / "split.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (args.out / "SPLIT.md").write_text(
        "\n".join(
            [
                "# Split BraTS 2020: CV balanceada LGG:HGG 1:1, test representativo",
                "",
                "Generado con `scripts/2_splits/make_split_brats.py` (seed 0). Tarea: grado del glioma, "
                "LGG (positivo, la clase minoritaria como AD) vs HGG, un escaneo por sujeto.",
                "",
                "- Test: 40 % de cada grado (prevalencia de la cohorte), repartido por fuente "
                "(institución) y, dentro de cada fuente, a rangos equiespaciados de volumen tumoral.",
                "- CV etiquetada (train + val): los LGG restantes y la misma cantidad de HGG, sorteados "
                "igual. Val 12 + 12 solo monitorea la pérdida SSL.",
                "- Solo SSL (`labeled=0`): los HGG sobrantes (pool de la CV representativa) y los 125 "
                "sujetos de validation de BraTS 2020 (sin grado ni segmentación).",
                f"- Ítems SSL por época: {len(ssl)} (train). Ningún sujeto de test entra al SSL.",
                "",
                "| Rol | Sujetos | LGG | HGG | sin etiqueta | Splits | Mediana tumor LGG / HGG (cm³) | Fuentes |",
                "|---|---:|---:|---:|---:|---|---|---|",
                *rows,
                "",
            ]
        ),
        encoding="utf-8",
    )
    print((args.out / "SPLIT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
