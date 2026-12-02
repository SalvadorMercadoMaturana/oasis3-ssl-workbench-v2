#!/usr/bin/env python
"""Outer folds with every non-OASIS3 scan of the CSV added as SSL-only training data.

    python scripts/2_splits/make_split_extra_ssl.py

For each outer fold k (fold 0 = split_deploy, 1-4 = split_outer5/fold<k>) writes
``campaign_ssl3d_runpod/split_extra_ssl/fold<k>/manifest.csv``: the fold's rows unchanged
plus all ADNI, BRAINLAT and LIFESPAN sessions as ``split=train, labeled=0`` (diagnoses are
never read from them: the datamodules and protocol v2 take labels from OASIS3 rows only, so
these subjects are neither probe data nor part of the representative pool). Per subject
the earliest session is ``primary``. Also writes ``new_sessions.txt`` (sessions missing
from data/roi3d/hippo_s32) for scripts/1_data/extend_roi_caches.py.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from t5_ssl.data.clinical import SINGLE_SESSION_STUDIES, clinical_rows  # noqa: E402
from t5_ssl.data.splits import MANIFEST_FIELDS  # noqa: E402

CAMPAIGN = ROOT / "campaign_ssl3d_runpod"
OUT = CAMPAIGN / "split_extra_ssl"
CSV = ROOT / "data/dementia/mni-dataset.csv"


def base_manifest(k: int) -> Path:
    return (
        CAMPAIGN / "split_deploy/manifest.csv"
        if k == 0
        else CAMPAIGN / f"split_outer5/fold{k}/manifest.csv"
    )


def extra_rows() -> list[dict[str, str]]:
    rows = clinical_rows(CSV, studies=("ADNI", *SINGLE_SESSION_STUDIES))
    first: dict[str, tuple[float, str]] = {}
    for r in rows:
        age = float(r["age"]) if r["age"] else 1e9
        if r["subject"] not in first or (age, r["idx"]) < first[r["subject"]]:
            first[r["subject"]] = (age, r["idx"])
    return [
        {
            "split": "train",
            "subject": r["subject"],
            "idx": r["idx"],
            "session": r["session"],
            "group": r["group"],
            "primary": "1" if first[r["subject"]][1] == r["idx"] else "0",
            "labeled": "0",
        }
        for r in sorted(rows, key=lambda r: (r["subject"], r["idx"]))
    ]


def main() -> None:
    extra = extra_rows()
    cached = set(
        json.loads((ROOT / "data/roi3d/hippo_s32.json").read_text(encoding="utf-8"))["idx"]
    )
    for k in range(5):
        with base_manifest(k).open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        have = {r["idx"] for r in rows}
        if have & {r["idx"] for r in extra}:
            raise SystemExit(f"fold {k}: extra sessions already in the manifest")
        out = OUT / f"fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows([{f: r.get(f, "") for f in MANIFEST_FIELDS} for r in rows] + extra)
        print(f"fold {k}: {len(rows)} + {len(extra)} rows -> {out / 'manifest.csv'}")
    missing = sorted({r["idx"] for r in extra} - cached)
    (OUT / "new_sessions.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    subjects = {r["subject"] for r in extra}
    print(f"extra: {len(extra)} sessions, {len(subjects)} subjects; {len(missing)} not cached")


if __name__ == "__main__":
    main()
