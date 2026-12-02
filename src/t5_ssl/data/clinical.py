"""The clinical CSV: one row per MRI session, keyed by the LMDB index.

``data/dementia/mni-dataset.csv`` columns used here: ``idx`` (zero-padded LMDB key),
``study_name`` (OASIS3, ADNI, BRAINLAT, LIFESPAN, BRATS), ``original_code`` (the session
key, e.g. ``sub-OAS30000sesd0129``) and ``group`` (AD, HC or another diagnosis).

:func:`clinical_rows` adds ``subject``, ``session`` and a normalized ``group``. A subject's
diagnosis label (:func:`diagnosis_labels`) is AD or HC only when every one of its sessions
carries that group; everything else is "OTHER" (never a probe label).

No torch import (split scripts and audits use it on their own).
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

SUBJECT_RE = re.compile(r"^(sub-OAS\d+)ses")
ADNI_SUBJECT_RE = re.compile(r"^(sub-\d+S\d+)ses")
# Cross-sectional cohorts of the CSV, usable as SSL-only manifest rows (2026-11-24; BRATS:
# data/brats2020/clinical_ssl.csv, 2026-12-02).
SINGLE_SESSION_STUDIES = ("BRAINLAT", "LIFESPAN", "BRATS")
LABELS = ("AD", "HC")


def clinical_rows(
    csv_path: str | Path, studies: tuple[str, ...] = ("OASIS3",)
) -> list[dict[str, str]]:
    """Select the rows of ``studies`` (OASIS3 by default) indexed by the original LMDB key."""
    with Path(csv_path).open(newline="", encoding="utf-8") as stream:
        rows = [
            row for row in csv.DictReader(stream) if row["study_name"].strip().upper() in studies
        ]
    for row in rows:
        study = row["study_name"].strip().upper()
        if study in SINGLE_SESSION_STUDIES:
            # one scan per subject: the code (sub-COB000, sub-000000) is the subject
            row["subject"] = row["original_code"]
        else:
            pattern = SUBJECT_RE if study == "OASIS3" else ADNI_SUBJECT_RE
            match = pattern.match(row["original_code"])
            if match is None:
                raise ValueError(f"Invalid {row['study_name']} code: {row['original_code']}")
            row["subject"] = match.group(1)
        row["session"] = row["original_code"]
        row["group"] = row["group"].strip().upper()
    return rows


def subject_groups(rows: Iterable[dict[str, str]]) -> dict[str, set[str]]:
    """Every group a subject's sessions carry, subjects in order of first appearance."""
    groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        groups[row["subject"]].add(row["group"])
    return groups


def subject_stratum(groups: set[str]) -> str:
    """AD or HC when every session agrees, else OTHER."""
    label = next(iter(groups))
    return label if len(groups) == 1 and label in LABELS else "OTHER"


def diagnosis_labels(groups: dict[str, set[str]]) -> dict[str, str]:
    """Subject -> AD / HC for the subjects with one consistent diagnosis."""
    return {
        subject: next(iter(values))
        for subject, values in groups.items()
        if subject_stratum(values) != "OTHER"
    }


def session_day(session: str) -> int | None:
    """Days since the subject's entry from an OASIS3 session key (``...sesd0129`` -> 129)."""
    head, sep, days = session.rpartition("sesd")
    return int(days) if sep and head and days.isdigit() else None
