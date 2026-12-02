"""Subject-level splits: how a manifest is read (training) and how one is drawn (scripts).

**Reading** (:func:`select_rows`, every datamodule): a split manifest is a CSV with one row
per session and the columns of ``MANIFEST_FIELDS``:

- ``split``: ``train``, ``val``, ``test`` or an extra held-out ``test_<name>``;
- ``subject``, ``idx`` (LMDB key), ``session``: checked against the clinical CSV;
- ``group``: the diagnosis written when the split was drawn (informative only);
- ``primary``: ``1`` marks the evaluated session of a subject (probes may read only it);
- ``labeled``: ``0`` = SSL-only train subject, whose diagnosis no probe or supervised
  model may use; optional ``ssl_skip=1`` keeps such a row out of SSL training too.

Without a manifest, :func:`random_subject_split` draws train/val/test subjects per
diagnosis stratum (AD, HC, OTHER) with a seeded shuffle. No subject is ever in two splits.

**Drawing** (``scripts/2_splits/make_split_*.py``): the shared helpers below -
largest-remainder allocation over strata, age (and hippocampal-volume) tertile strata,
stratified draws, and :func:`write_split` (manifest + leakage checks + the balance table
``SPLIT.md`` / ``split.json``).

No torch import.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

from t5_ssl.data.clinical import (
    SINGLE_SESSION_STUDIES,
    clinical_rows,
    subject_groups,
    subject_stratum,
)

MANIFEST_FIELDS = ["split", "subject", "idx", "session", "group", "primary", "labeled"]
OASIS_SUBJECT = re.compile(r"^(sub-OAS3\d+)")  # subject of an OASIS3 session key
_VISIT_DAY = re.compile(r"d(\d+)$")

Rows = dict[str, list[dict[str, str]]]


# ---------------------------------------------------------------- reading a split
def select_rows(
    csv_path: str | Path,
    manifest_path: str | Path | None,
    primary_only: bool,
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[Rows, dict[str, list[str]]]:
    """Validate a fixed subject manifest, or form deterministic full-data splits.

    Returns the clinical rows of every split (``train``, ``val``, ``test`` and any
    ``test_<name>``) and the sorted subject ids of each. Rows of SSL-only subjects carry
    ``labeled="0"`` (and ``ssl_skip="1"`` when the manifest says so); every manifest row
    carries its ``primary`` flag.
    """
    # A manifest may add ADNI, BRAINLAT and LIFESPAN sessions (SSL-only train subjects: labels
    # never come from them; the datamodules read diagnoses from the OASIS3 rows only).
    rows = clinical_rows(
        csv_path,
        studies=("OASIS3", "ADNI", *SINGLE_SESSION_STUDIES) if manifest_path else ("OASIS3",),
    )
    selected: Rows = {name: [] for name in ("train", "val", "test")}
    if manifest_path is not None:
        _rows_from_manifest(rows, manifest_path, primary_only, selected)
    else:
        assignment = random_subject_split(subject_groups(rows), seed, train_ratio, val_ratio)
        for row in rows:
            selected[assignment[row["subject"]]].append(row)
    subjects = {
        name: sorted({row["subject"] for row in split_rows})
        for name, split_rows in selected.items()
    }
    sets = {name: set(ids) for name, ids in subjects.items()}
    if any(sets[a] & sets[b] for a in sets for b in sets if a < b):
        raise RuntimeError("Subject leakage across LMDB splits")
    if not all(selected.values()):
        raise ValueError("LMDB splits must each contain at least one record")
    return selected, subjects


def _rows_from_manifest(
    rows: list[dict[str, str]], manifest_path: str | Path, primary_only: bool, selected: Rows
) -> None:
    """Fill ``selected`` with the clinical row of every manifest session, checked."""
    indexed = {row["idx"]: row for row in rows}
    with Path(manifest_path).open(newline="", encoding="utf-8") as stream:
        manifest = list(csv.DictReader(stream))
    for item in manifest:
        split = item["split"]
        if split not in selected and not split.startswith("test_"):
            raise ValueError(f"Unexpected split {split}")
        row = indexed.get(item["idx"])
        if row is None or row["subject"] != item["subject"] or row["session"] != item["session"]:
            raise ValueError(f"Manifest/clinical mismatch for LMDB key {item['idx']}")
        if item.get("labeled", "1") == "0":
            if split != "train":
                raise ValueError(f"Unlabeled subject {item['subject']} outside train")
            row = {**row, "labeled": "0"}
        if item.get("ssl_skip") == "1":  # SSL-only subject left out of SSL training
            if split != "train" or item.get("labeled", "1") != "0":
                raise ValueError(f"ssl_skip session {item['idx']} is not an SSL-only train row")
            row = {**row, "ssl_skip": "1"}
        row = {**row, "primary": item.get("primary", "1")}  # the evaluated session
        if not primary_only or item["primary"] == "1":
            selected.setdefault(split, []).append(row)


def random_subject_split(
    groups: dict[str, set[str]], seed: int, train_ratio: float, val_ratio: float
) -> dict[str, str]:
    """Subject -> ``train`` / ``val`` / ``test``, drawn per diagnosis stratum.

    Each stratum (AD, HC, OTHER, in order of first appearance) is sorted, shuffled with one
    shared ``random.Random(seed)`` and cut at ``train_ratio`` / ``val_ratio``; a stratum of
    three or more subjects keeps at least one subject in every split.
    """
    strata: dict[str, list[str]] = defaultdict(list)
    for subject, values in groups.items():
        strata[subject_stratum(values)].append(subject)
    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for ids in strata.values():
        ids.sort()
        rng.shuffle(ids)
        n = len(ids)
        n_train, n_val = int(n * train_ratio), int(n * val_ratio)
        if n >= 3:
            n_train = max(1, min(n_train, n - 2))
            n_val = max(1, min(n_val, n - n_train - 1))
        for split, cohort in (
            ("train", ids[:n_train]),
            ("val", ids[n_train : n_train + n_val]),
            ("test", ids[n_train + n_val :]),
        ):
            assignment.update({subject: split for subject in cohort})
    return assignment


# ---------------------------------------------------------------- drawing a split
def visit_day(session: str) -> int:
    """Days since entry of an OASIS3 session key (``...d0129`` -> 129); raises if absent."""
    return int(_VISIT_DAY.search(session).group(1))


def allocate(total: int, strata: dict[str, list[str]]) -> dict[str, int]:
    """Largest-remainder proportional allocation of ``total`` over the strata."""
    n = sum(len(v) for v in strata.values())
    quotas = {k: total * len(v) / n for k, v in strata.items()}
    counts = {k: int(q) for k, q in quotas.items()}
    by_remainder = sorted(quotas, key=lambda k: quotas[k] - counts[k], reverse=True)
    for k in by_remainder[: total - sum(counts.values())]:
        counts[k] += 1
    return counts


def tertile_strata(subjects: list[str], age: Callable[[str], float]) -> dict[int, list[str]]:
    """Subjects by age tertile (0, 1, 2) of ``subjects`` themselves."""
    cuts = np.quantile([age(s) for s in subjects], [1 / 3, 2 / 3])
    strata: dict[int, list[str]] = defaultdict(list)
    for s in subjects:
        strata[int(np.searchsorted(cuts, age(s), side="right"))].append(s)
    return strata


def age_volume_strata(
    subjects: list[str], age: Callable[[str], float], volume: Callable[[str], float]
) -> dict[tuple, list[str]]:
    """Age tertile x hippocampal-volume tertile; sessions without a volume: their own stratum."""
    ages = tertile_strata(subjects, age)
    with_vol = [s for s in subjects if np.isfinite(volume(s))]
    cuts = np.quantile([volume(s) for s in with_vol], [1 / 3, 2 / 3])
    strata: dict[tuple, list[str]] = defaultdict(list)
    for a, members in ages.items():
        for s in members:
            v = volume(s)
            v_tertile = int(np.searchsorted(cuts, v, side="right")) if np.isfinite(v) else -1
            strata[(a, v_tertile)].append(s)
    return strata


def stratified_draw(rng: random.Random, n: int, strata: dict) -> list[str]:
    """``n`` subjects drawn at random, proportionally over ``strata`` (largest remainder)."""
    out: list[str] = []
    for key, k in sorted(allocate(n, strata).items()):
        out += rng.sample(sorted(strata[key]), k)
    return sorted(out)


def write_split(
    out: Path,
    rows: list[dict],
    label: Callable[[str], str],
    age: Callable[[str], float],
    title: str,
    notes: list[str],
) -> None:
    """Manifest, leakage checks and the balance table (SPLIT.md + split.json)."""
    from scipy.stats import ks_2samp

    subjects: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        subjects[row["split"]].add(row["subject"])
    names = list(subjects)
    assert not any(subjects[a] & subjects[b] for a in names for b in names if a < b), "leakage"
    assert len({r["idx"] for r in rows}) == len(rows), "duplicated session"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    labeled = {r["subject"]: r["labeled"] for r in rows}
    lines = [
        f"# {title}",
        "",
        *[n + "\n" for n in notes],
        "| Split | Sujetos | HC etiq. | AD etiq. | Solo SSL (HC/AD/otros) | Sesiones | "
        "Edad HC (media ± DE) | Edad AD | KS edad HC vs AD (p) |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    summary = {}
    for split in ("train", "val", "test", "test_imb"):
        subs = sorted(subjects.get(split, ()))
        if not subs:
            continue
        on = [s for s in subs if labeled[s] == "1"]
        off = Counter(label(s) for s in subs if labeled[s] == "0" or label(s) == "OTHER")
        ages = {d: [age(s) for s in on if label(s) == d] for d in ("HC", "AD")}
        cell = {d: f"{np.mean(a):.1f} ± {np.std(a):.1f}" if a else "—" for d, a in ages.items()}
        p = ks_2samp(ages["HC"], ages["AD"]).pvalue if ages["HC"] and ages["AD"] else float("nan")
        lines.append(
            f"| {split} | {len(subs)} | {len(ages['HC'])} | {len(ages['AD'])} | "
            f"{off['HC']}/{off['AD']}/{off['OTHER']} | "
            f"{sum(r['split'] == split for r in rows)} | {cell['HC']} | {cell['AD']} | "
            f"{p:.3f} |"
        )
        summary[split] = {
            "subjects": len(subs),
            "hc": len(ages["HC"]),
            "ad": len(ages["AD"]),
            "ssl_only": dict(off),
            "age_hc": ages["HC"],
            "age_ad": ages["AD"],
        }
    lines += ["", "Ningún sujeto ni sesión aparece en dos splits; edad de la sesión evaluada.", ""]
    (out / "SPLIT.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "split.json").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    print("\n".join(lines))
