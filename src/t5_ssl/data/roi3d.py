"""Dataset and datamodule of the 3D cube pipeline (``data.source: roi3d``).

- :class:`ROI3DDataModule`: reads the split manifest (``t5_ssl.data.splits.select_rows``),
  memory-maps the cube cache (``t5_ssl.data.cubes``) and builds one :class:`ROI3DDataset`
  per split, with the training views for ``train`` and the evaluation views otherwise
  (``t5_ssl.data.views3d``). Diagnoses come from the clinical CSV; SSL-only subjects
  (``labeled=0``) never get one.
- :class:`ROI3DDataset`: one random session per subject when training, every session when
  evaluating; optional cross-session positives, longitudinal pairs and an expanded SSL
  base (``ssl_extra_cache``).
- :func:`load_external`: an external labeled cohort (ADNI, BrainLat) for the probes.
"""

from __future__ import annotations

import contextlib
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from t5_ssl.data.clinical import clinical_rows, diagnosis_labels, session_day, subject_groups
from t5_ssl.data.cubes import load_cube_cache
from t5_ssl.data.splits import select_rows


def load_external(name: str, csv_path: str | Path, cache_path: str | Path) -> dict[str, Any]:
    """Load an external labeled test set (another cohort) for the probes.

    ``csv_path`` rows (subject, idx, group AD/HC); the cubes live in ``<name>_<cache>``
    next to ``cache_path`` (scripts/1_data/extend_roi_caches.py --into).
    """
    cache = Path(cache_path)
    cache = cache.with_name(f"{name}_{cache.name}")
    cubes = load_cube_cache(cache)
    with Path(csv_path).open(encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["group"] in ("AD", "HC")]
    missing = [r["idx"] for r in rows if r["idx"] not in cubes]
    if missing:
        raise ValueError(f"{len(missing)} external sessions missing from {cache}")
    records = [
        {
            "subject": r["subject"],
            "idx": r["idx"],
            "session": r.get("session", r["idx"]),
            "group": r["group"],
        }
        for r in rows
    ]
    return {
        "records": records,
        "cubes": cubes,
        "labels": {r["subject"]: int(r["group"] == "AD") for r in rows},
    }


@contextlib.contextmanager
def _seeded_rng(seed: int):
    """Seed python, numpy and torch for one call, then restore their previous state."""
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


class ROI3DDataset(Dataset):
    """Cached hippocampal pairs; one random session per subject when training.

    ``view_seed`` makes a random transform deterministic per record (seed
    ``view_seed + index``), so augmented validation views are identical every epoch.

    ``cross_session_p`` (training, one session per subject): with that probability a
    subject with several sessions gives its second view from another of its sessions
    (the other views from the first one), so the SSL positives also differ by the real
    scanner, registration and follow-up changes between visits.

    ``pair_min_days`` > 0 (training, one session per subject): every item also carries a
    longitudinal pair, two sessions at least that many days apart (``long_a`` earlier,
    ``long_b`` later, both through ``pair_transform``, the clean probe cube) and
    ``long_years`` between them. The pair comes from a random subject that has one, not
    from the item's subject: few subjects have such pairs (the labeled ones have a single
    session), so every row of the batch carries one and the batch shape stays fixed. The
    SSL views are unchanged.
    """

    def __init__(
        self,
        records: list[dict[str, str]],
        cubes: dict[str, np.ndarray],
        transform: Any = None,
        one_session_per_subject: bool = False,
        view_seed: int | None = None,
        cross_session_p: float = 0.0,
        pair_min_days: int = 0,
        pair_transform: Any = None,
        alternatives: dict[str, list[np.ndarray]] | None = None,
        extra_items: list[list[np.ndarray]] | None = None,
    ) -> None:
        if cross_session_p and not one_session_per_subject:
            raise ValueError("cross_session_p needs one_session_per_subject")
        if pair_min_days and (not one_session_per_subject or pair_transform is None):
            raise ValueError("pair_min_days needs one_session_per_subject and pair_transform")
        # Expanded SSL base (ROI3DDataModule ssl_extra_cache), training only: a session's
        # cube is drawn at random among its own cube and its ``alternatives`` (sub-cubes of
        # the whole brain in the same pair format); ``extra_items`` are unlabeled subjects
        # of another dataset, each a list of such cubes, added after the manifest subjects.
        if (alternatives or extra_items) and (
            not one_session_per_subject or pair_min_days or cross_session_p
        ):
            raise ValueError(
                "alternatives / extra_items need one_session_per_subject and no "
                "pair_min_days / cross_session_p"
            )
        self.alternatives, self.extra_items = alternatives or {}, extra_items or []
        self.records, self.cubes, self.transform = records, cubes, transform
        self.one_session_per_subject, self.view_seed = one_session_per_subject, view_seed
        self.cross_session_p = float(cross_session_p)
        self.pair_min_days, self.pair_transform = int(pair_min_days), pair_transform
        by_subject: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            by_subject[record["subject"]].append(index)
        self.subject_record_indices = [by_subject[s] for s in sorted(by_subject)]
        # (earlier, later) record pairs at least pair_min_days apart, per subject that has any
        self.subject_pairs: list[list[tuple[int, int]]] = []
        if self.pair_min_days:
            for indices in self.subject_record_indices:
                dated = sorted(
                    (d, i)
                    for i in indices
                    if (d := session_day(records[i]["session"])) is not None
                )
                pairs = [
                    (i, j)
                    for a, (di, i) in enumerate(dated)
                    for dj, j in dated[a + 1 :]
                    if dj - di >= self.pair_min_days
                ]
                if pairs:
                    self.subject_pairs.append(pairs)
            if not self.subject_pairs:
                raise ValueError(f"no subject has two sessions {self.pair_min_days} days apart")
        # Same (record, position) layout as the slice dataset, for shared probe code.
        self.indices = [(i, 0.5) for i in range(len(records))]

    def __len__(self) -> int:
        if self.one_session_per_subject:
            return len(self.subject_record_indices) + len(self.extra_items)
        return len(self.records)

    def _cube(self, index: int) -> torch.Tensor:
        idx = self.records[index]["idx"]
        cube = self.cubes[idx]
        if self.alternatives.get(idx):
            cube = random.choice([cube, *self.alternatives[idx]])
        return torch.from_numpy(np.asarray(cube, dtype=np.float32))

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.one_session_per_subject and index >= len(self.subject_record_indices):
            k = index - len(self.subject_record_indices)
            cube = torch.from_numpy(
                np.asarray(random.choice(self.extra_items[k]), dtype=np.float32)
            )
            return {
                "image": self.transform(cube) if self.transform is not None else cube,
                "subject": f"extra{k}",
                "session": f"extra{k}",
                "group": "SSL",
            }
        item = self._views(index)
        if self.pair_min_days:
            i, j = random.choice(random.choice(self.subject_pairs))
            days = session_day(self.records[j]["session"]) - session_day(
                self.records[i]["session"]
            )
            item.update(
                long_a=self.pair_transform(self._cube(i)),
                long_b=self.pair_transform(self._cube(j)),
                long_years=float(days) / 365.25,
            )
        return item

    def _views(self, index: int) -> dict[str, Any]:
        other = None
        if self.one_session_per_subject:
            sessions = self.subject_record_indices[index]
            if (
                self.cross_session_p > 0
                and len(sessions) > 1
                and self.transform is not None
                and random.random() < self.cross_session_p
            ):
                index, other = random.sample(sessions, 2)
            else:
                index = random.choice(sessions)
        record = self.records[index]
        cube = self._cube(index)
        if other is not None:
            views = self.transform(cube)
            image = (views[0], self.transform(self._cube(other))[1], *views[2:])
        elif self.transform is None:
            image = cube
        elif self.view_seed is None:
            image = self.transform(cube)
        else:
            with _seeded_rng(self.view_seed + index):
                image = self.transform(cube)
        return {
            "image": image,
            "subject": record["subject"],
            "session": record["session"],
            "group": record["group"],
        }


class ROI3DDataModule(L.LightningDataModule):
    """Subject-safe splits from the manifest, images from the ROI cube cache."""

    def __init__(
        self,
        *,
        csv_path: str,
        cache_path: str,
        manifest_path: str,
        batch_size: int = 16,
        num_workers: int = 0,
        pin_memory: bool = False,
        one_session_per_subject_train: bool = True,
        seed: int = 42,
        train_transform: Any = None,
        eval_transform: Any = None,
        prefetch_factor: int | None = None,
        val_transform: Any = None,
        val_view_seed: int | None = None,
        train_monitor_subjects: int = 0,
        cross_session_p: float = 0.0,
        pair_min_days: int = 0,
        pair_transform: Any = None,
        probe_primary_only: bool = False,
        ssl_extra_cache: str | None = None,
    ) -> None:
        super().__init__()
        # ssl_extra_cache: an expanded SSL base (scripts/1_data/build_wholebrain_ssl_cache.py):
        # whole-brain sub-cube pairs of the manifest's sessions ("groups": idx -> rows) plus
        # unlabeled subjects of other datasets ("extra_subjects": name -> rows). Only the SSL
        # training items read it; probes, validation and the train monitor keep cache_path.
        self.ssl_extra_cache = ssl_extra_cache
        self.cross_session_p = float(cross_session_p)
        # probe_primary_only: the probes read only the manifest's primary session of every
        # subject (the evaluated one, at the age the analyses use), while SSL training still
        # draws from all of a subject's sessions.
        self.probe_primary_only = bool(probe_primary_only)
        # pair_min_days > 0: longitudinal pairs for the training items (ROI3DDataset), each
        # session through pair_transform (the clean probe cube, not the SSL eval views).
        self.pair_min_days, self.pair_transform = int(pair_min_days), pair_transform
        # train_monitor_subjects > 0 (with val_transform): a second validation loader with
        # that many training subjects (one session each, fixed random choice) under the
        # same fixed validation views, so the SSL objective on training subjects is
        # measured exactly like the validation one (eval mode, same view distribution).
        self.train_monitor_subjects = int(train_monitor_subjects)
        self.train_monitor_dataset: ROI3DDataset | None = None
        self.prefetch_factor = prefetch_factor
        # Validation SSL views: ``eval_transform`` unless ``val_transform`` is given
        # (e.g. the training augmentations, made fixed per record by ``val_view_seed``).
        self.val_transform, self.val_view_seed = val_transform, val_view_seed
        self.csv_path, self.cache_path, self.manifest_path = csv_path, cache_path, manifest_path
        self.batch_size, self.num_workers, self.pin_memory = batch_size, num_workers, pin_memory
        self.one_session_per_subject_train, self.seed = one_session_per_subject_train, seed
        self.train_transform, self.eval_transform = train_transform, eval_transform
        self.split_subject_ids: dict[str, list[str]] = {}
        self.subject_labels: dict[str, str] = {}
        self.cubes: dict[str, np.ndarray] = {}
        self.train_dataset = self.val_dataset = self.test_dataset = None
        self.unlabeled_subjects: list[str] = []
        self.extra_test_splits: list[str] = []

    def prepare_data(self) -> None:
        if not Path(self.cache_path).is_file():
            raise FileNotFoundError(
                f"{self.cache_path}: build it first with scripts/1_data/build_roi_caches.py"
            )

    def setup(self, stage: str | None = None) -> None:
        del stage
        self.prepare_data()
        self.subject_labels = diagnosis_labels(subject_groups(clinical_rows(self.csv_path)))
        selected, self.split_subject_ids = select_rows(
            self.csv_path, self.manifest_path, False, self.seed, 0.7, 0.15
        )
        # SSL-only train subjects (manifest labeled=0): hidden from probes and supervised models.
        self.unlabeled_subjects = sorted(
            {row["subject"] for row in selected["train"] if row.get("labeled") == "0"}
        )
        for subject in self.unlabeled_subjects:
            self.subject_labels.pop(subject, None)
        # Extra held-out splits (test_<name>): each is scored together with test.
        self.extra_test_splits = [split for split in selected if split.startswith("test_")]
        self.cubes = load_cube_cache(self.cache_path)
        missing = [
            row["idx"]
            for rows in selected.values()
            for row in rows
            if row["idx"] not in self.cubes
        ]
        if missing:
            raise ValueError(f"{len(missing)} sessions missing from {self.cache_path}")
        if self.probe_primary_only:
            primaries = Counter(
                row["subject"]
                for rows in selected.values()
                for row in rows
                if row.get("primary") == "1" and row["subject"] in self.subject_labels
            )
            labeled = {
                row["subject"]
                for rows in selected.values()
                for row in rows
                if row["subject"] in self.subject_labels
            }
            bad = sorted(s for s in labeled if primaries[s] != 1)
            if bad:
                raise ValueError(
                    f"probe_primary_only: {len(bad)} labeled subjects without exactly "
                    f"one primary session (e.g. {bad[0]})"
                )
        alternatives, extra_items = self._ssl_extra(selected["train"])
        for split, rows in selected.items():
            transform, view_seed = self.eval_transform, None
            if split == "train":
                transform = self.train_transform
            elif split == "val" and self.val_transform is not None:
                transform, view_seed = self.val_transform, self.val_view_seed
            one = split == "train" and self.one_session_per_subject_train
            if split == "train":  # manifest ssl_skip=1: SSL-only subjects kept out of training
                rows = [r for r in rows if r.get("ssl_skip") != "1"]
            setattr(
                self,
                f"{split}_dataset",
                ROI3DDataset(
                    rows,
                    self.cubes,
                    transform,
                    view_seed=view_seed,
                    one_session_per_subject=one,
                    cross_session_p=self.cross_session_p if one else 0.0,
                    pair_min_days=self.pair_min_days if one else 0,
                    pair_transform=self.pair_transform if one and self.pair_min_days else None,
                    alternatives=alternatives if split == "train" else None,
                    extra_items=extra_items if split == "train" else None,
                ),
            )
        if self.val_transform is not None and self.train_monitor_subjects > 0:
            first: dict[str, dict] = {}
            for row in sorted(selected["train"], key=lambda r: (r["subject"], r["session"])):
                first.setdefault(row["subject"], row)
            rng = random.Random(0)
            chosen = sorted(
                rng.sample(sorted(first), min(self.train_monitor_subjects, len(first)))
            )
            self.train_monitor_dataset = ROI3DDataset(
                [first[s] for s in chosen],
                self.cubes,
                self.val_transform,
                view_seed=(self.val_view_seed or 0) + 500_000,
            )

    def _ssl_extra(self, train_rows: list[dict]) -> tuple[dict | None, list | None]:
        """Alternatives per training session and extra subjects from ``ssl_extra_cache``."""
        if not self.ssl_extra_cache:
            return None, None
        path = Path(self.ssl_extra_cache)
        cubes = np.load(path, mmap_mode="r")
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if tuple(cubes.shape[1:]) != tuple(next(iter(self.cubes.values())).shape):
            raise ValueError(f"{path}: cubes {cubes.shape[1:]} differ from cache_path's")
        alternatives = {idx: [cubes[r] for r in rows] for idx, rows in meta["groups"].items()}
        wanted = {r["idx"] for r in train_rows if r.get("ssl_skip") != "1"}
        missing = sorted(wanted - set(alternatives))
        if missing:
            raise ValueError(
                f"{len(missing)} training sessions without sub-cubes in {path} (e.g. {missing[0]})"
            )
        extra = [
            [cubes[r] for r in rows] for _, rows in sorted(meta.get("extra_subjects", {}).items())
        ]
        return {k: v for k, v in alternatives.items() if k in wanted}, extra

    def _loader(
        self, dataset: ROI3DDataset | None, shuffle: bool, drop_last: bool = False
    ) -> DataLoader:
        if dataset is None:
            raise RuntimeError("Call setup() before requesting a dataloader")
        extra = (
            {"prefetch_factor": self.prefetch_factor}
            if self.num_workers > 0 and self.prefetch_factor
            else {}
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            drop_last=drop_last,
            **extra,
        )

    def train_dataloader(self) -> DataLoader:
        # A last training batch of one sample crashes the BatchNorm1d of the SSL heads
        # ("Expected more than 1 value per channel"): e.g. 745 subjects (outer5 folds 1-2)
        # at batch 8, the size of the first out-of-memory retry. Only that batch is
        # dropped; every other batch size keeps its last partial batch, as before.
        dataset = self.train_dataset
        one_left = dataset is not None and len(dataset) % self.batch_size == 1
        return self._loader(dataset, True, drop_last=one_left)

    def val_dataloader(self) -> DataLoader | list[DataLoader]:
        if self.train_monitor_dataset is not None:
            return [
                self._loader(self.val_dataset, False),
                self._loader(self.train_monitor_dataset, False),
            ]
        return self._loader(self.val_dataset, False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset, False)

    def eval_dataset(self, split: str, transform: Any) -> ROI3DDataset:
        """Rebuild a split with a deterministic transform.

        Every session of the split, or only the primary ones with ``probe_primary_only``.
        """
        dataset = getattr(self, f"{split}_dataset")
        if dataset is None:
            raise RuntimeError("Call setup() first")
        records = dataset.records
        if self.probe_primary_only:
            records = [r for r in records if r.get("primary", "1") == "1"]
        return ROI3DDataset(records, self.cubes, transform)
