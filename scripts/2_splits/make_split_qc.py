#!/usr/bin/env python
"""Split_deploy + split_outer5 without the sessions whose hippocampal cube is not anatomy.

    python scripts/2_splits/make_split_qc.py campaign_ssl3d_runpod/medicalnet/qc/qc_sessions.csv

Input: the per-session table of scripts/1_data/qc_hippo_cubes.py. Exclusion rule (fixed on
2026-11-26 before any training on these manifests): a session is dropped when no own aseg
confirms where its hippocampus is (``has_roi`` false) AND either cube correlates < 0.85 with
the population median cube. Every session with an aseg had 100 % of both hippocampi inside
the evaluated cube; the 35 sessions caught by the rule are failed registrations (head
rotated or shifted, skull and neck tissue inside the cube), with correlations <= 0.77 versus
>= 0.92 for the other sessions without an aseg.

Each fold's manifest keeps its subjects and roles; the dropped rows go, and a subject left
without a primary session gets the remaining session nearest in days (``sesdNNNN``) to the
dropped one. Subjects with no session left disappear (a labeled or test subject has exactly
one session, so a bad one removes it from the probe or the test).

Writes ``campaign_ssl3d_runpod/split_qc/fold<k>/manifest.csv`` (fold 0 = split_deploy) and
``split_qc/excluded.csv`` + ``split_qc/summary.json``.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "campaign_ssl3d_runpod"
OUT = CAMPAIGN / "split_qc"
CORR_MIN = 0.85
DAY = re.compile(r"sesd(\d+)")


def source(k: int) -> Path:
    return (
        CAMPAIGN / "split_deploy/manifest.csv"
        if k == 0
        else CAMPAIGN / f"split_outer5/fold{k}/manifest.csv"
    )


def day(session: str) -> int:
    match = DAY.search(session)
    return int(match.group(1)) if match else 0


def main() -> None:
    qc_path = Path(sys.argv[1])
    with qc_path.open(encoding="utf-8") as stream:
        qc = list(csv.DictReader(stream))
    bad = {
        r["idx"]: r
        for r in qc
        if r["has_roi"] != "True"
        and min(float(r["left_cube_corr"]), float(r["right_cube_corr"])) < CORR_MIN
    }
    summary = {
        "rule": f"no own aseg and min cube correlation < {CORR_MIN}",
        "excluded_sessions": len(bad),
        "folds": {},
    }
    for k in range(5):
        with source(k).open(encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        by_subject = defaultdict(list)
        for r in rows:
            by_subject[r["subject"]].append(r)
        kept, promoted, removed = [], 0, Counter()
        for subject, srows in by_subject.items():
            good = [r for r in srows if r["idx"] not in bad]
            dropped = [r for r in srows if r["idx"] in bad]
            if not good:
                removed[(srows[0]["split"], srows[0]["labeled"], srows[0]["group"])] += 1
                continue
            if any(r["primary"] == "1" for r in dropped) and not any(
                r["primary"] == "1" for r in good
            ):
                ref = day(next(r for r in dropped if r["primary"] == "1")["session"])
                nearest = min(good, key=lambda r: abs(day(r["session"]) - ref))
                nearest["primary"] = "1"
                promoted += 1
            kept += good
        path = OUT / f"fold{k}" / "manifest.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
        test = Counter(r["group"] for r in kept if r["split"] == "test" and r["primary"] == "1")
        summary["folds"][k] = {
            "rows_before": len(rows),
            "rows_after": len(kept),
            "dropped_rows": len(rows) - len(kept),
            "primary_promoted": promoted,
            "subjects_removed": {"/".join(key): n for key, n in removed.items()},
            "test_ad": test["AD"],
            "test_hc": test["HC"],
        }
        print(k, summary["folds"][k])
    with (OUT / "excluded.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "idx",
                "session",
                "subject",
                "group",
                "left_cube_corr",
                "right_cube_corr",
                "brain_corr",
                "uses",
            ]
        )
        for r in sorted(bad.values(), key=lambda r: r["idx"]):
            writer.writerow(
                [
                    r["idx"],
                    r["session"],
                    r["subject"],
                    r["group"],
                    f"{float(r['left_cube_corr']):.3f}",
                    f"{float(r['right_cube_corr']):.3f}",
                    f"{float(r['brain_corr']):.3f}",
                    r["uses"],
                ]
            )
    summary["test_pooled"] = {
        g: sum(f[f"test_{g.lower()}"] for f in summary["folds"].values()) for g in ("AD", "HC")
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary["test_pooled"])


if __name__ == "__main__":
    main()
