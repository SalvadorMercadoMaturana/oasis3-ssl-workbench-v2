"""split_qc with a diagnosis-balanced SSL pool (the composition of the preliminary report).

    python scripts/2_splits/make_split_qc_balanced.py [--seed 42]

Why (2026-11-27): in split_qc the SSL training set is 69 % HC subjects and 74 % HC
sessions (the HC left over by the age matching enter as SSL-only with every visit, while
almost every AD subject has a single MRI); in the preliminary report's split (361/63/84)
it was 37 % AD / 37 % HC / 26 % other, and VICReg gained +0.07 age-matched CV AUROC over
its start there but not here. This variant keeps every row of ``split_qc/fold<k>`` and
marks most SSL-only HC subjects ``ssl_skip=1`` (kept out of SSL training only), so the
SSL pool has as many HC subjects as AD subjects (labeled HC are always trained on).
Probes, the representative pool (``labeled=0`` primary sessions) and the test are
unchanged. The diagnosis is used to pick which unlabeled subjects SSL trains on, never
by the encoder's objective.

Writes ``campaign_ssl3d_runpod/split_qc_bal/fold<k>/manifest.csv`` and ``SPLIT.md``.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "campaign_ssl3d_runpod"
OUT = CAMPAIGN / "split_qc_bal"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    lines = [
        "# split_qc con pool SSL balanceado por diagnóstico",
        "",
        "Cada `fold<k>` tiene todas las filas de `split_qc/fold<k>`; los sujetos HC "
        "solo-SSL sobrantes llevan `ssl_skip=1` (fuera del entrenamiento SSL, dentro del "
        "pool de evaluación), para que el SSL vea tantos sujetos HC como AD. Generado con "
        "`scripts/2_splits/make_split_qc_balanced.py`.",
        "",
        "| pliegue | AD | HC | otros | HC omitidos | sesiones SSL |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k in range(5):
        with (CAMPAIGN / f"split_qc/fold{k}/manifest.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        train = [r for r in rows if r["split"] == "train"]
        groups: dict[str, set[str]] = defaultdict(set)
        for r in train:
            groups[r["subject"]].add(r["group"])
        kind = {
            s: next(iter(g)) if len(g) == 1 and next(iter(g)) in ("AD", "HC") else "OTHER"
            for s, g in groups.items()
        }
        labeled = {r["subject"] for r in train if r["labeled"] == "1"}
        n_ad = sum(1 for s in kind if kind[s] == "AD")
        n_hc_labeled = sum(1 for s in labeled if kind[s] == "HC")
        ssl_hc = sorted(s for s in kind if kind[s] == "HC" and s not in labeled)
        keep = set(random.Random(args.seed + k).sample(ssl_hc, max(0, n_ad - n_hc_labeled)))
        skip = set(ssl_hc) - keep
        for r in rows:
            r["ssl_skip"] = "1" if r["subject"] in skip else ""
            assert not (r["ssl_skip"] and (r["split"] != "train" or r["labeled"] != "0"))
        path = OUT / f"fold{k}" / "manifest.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        trained = Counter(kind[s] for s in kind if s not in skip)
        n_sessions = sum(1 for r in train if r["subject"] not in skip)
        lines.append(
            f"| {k} | {trained['AD']} | {trained['HC']} | {trained['OTHER']} | "
            f"{len(skip)} | {n_sessions} |"
        )
        print(
            f"fold{k}: SSL trains on AD {trained['AD']}, HC {trained['HC']}, other "
            f"{trained['OTHER']} subjects ({n_sessions} sessions); {len(skip)} HC skipped"
        )
    (OUT / "SPLIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
