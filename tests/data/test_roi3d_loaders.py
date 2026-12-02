"""ROI loaders: one-sample batches, hemisphere swap, cross-session views, pairs, ssl_skip."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from t5_ssl.data.clinical import session_day
from t5_ssl.data.roi3d import ROI3DDataModule, ROI3DDataset
from t5_ssl.data.views3d import swap_hemispheres


def _datamodule(subjects: int, batch_size: int) -> ROI3DDataModule:
    cubes = {str(i): np.zeros((2, 4, 4, 4), np.float16) for i in range(subjects)}
    records = [
        {"idx": str(i), "subject": f"s{i}", "session": f"d{i}", "group": "HC"}
        for i in range(subjects)
    ]
    dm = ROI3DDataModule(csv_path="", cache_path="", manifest_path="", batch_size=batch_size)
    dm.train_dataset = ROI3DDataset(records, cubes, one_session_per_subject=True)
    dm.val_dataset = ROI3DDataset(records, cubes)
    return dm


@pytest.mark.parametrize(
    ("subjects", "batch_size", "sizes"),
    [
        (745, 8, [8] * 93),  # outer5 folds 1-2 at the first OOM retry: 1 left -> dropped
        (743, 16, [16] * 46 + [7]),  # split_deploy at batch 16: unchanged
        (745, 16, [16] * 46 + [9]),
        (17, 16, [16]),
        (16, 16, [16]),
        (10, 4, [4, 4, 2]),
    ],
)
def test_train_loader_never_ends_on_one_sample(subjects, batch_size, sizes):
    loader = _datamodule(subjects, batch_size).train_dataloader()
    assert [len(batch["subject"]) for batch in loader] == sizes


def test_validation_loader_keeps_every_subject():
    loader = _datamodule(17, 16).val_dataloader()
    assert [len(batch["subject"]) for batch in loader] == [16, 1]


def test_swap_hemispheres_rejects_batches_and_odd_channels():
    with pytest.raises(ValueError, match="one"):
        swap_hemispheres(torch.rand(4, 2, 3, 3, 3))  # a batch would swap samples
    with pytest.raises(ValueError, match="pairs"):
        swap_hemispheres(torch.rand(3, 3, 3, 3))


def _session_views(cube: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return cube + 0.0, cube + 1.0, cube + 2.0  # view k = cube + k: the source is recoverable


def test_cross_session_second_view_comes_from_another_session():
    # subject a has sessions 0, 1, 2 (cube value = session); subject b has one session (9)
    cubes = {str(i): np.full((2, 2, 2, 2), i, np.float16) for i in (0, 1, 2, 9)}
    records = [
        {"idx": str(i), "subject": "a" if i < 9 else "b", "session": f"d{i}", "group": "HC"}
        for i in (0, 1, 2, 9)
    ]
    dataset = ROI3DDataset(
        records, cubes, _session_views, one_session_per_subject=True, cross_session_p=1.0
    )
    for _ in range(20):
        first, second, local = (float(v.flatten()[0]) for v in dataset[0]["image"])
        assert first != second - 1.0 and local == first + 2.0  # views 1 and 3 share a session
        alone = [float(v.flatten()[0]) for v in dataset[1]["image"]]
        assert alone == [9.0, 10.0, 11.0]  # one session: the usual views


def test_cross_session_off_keeps_one_session():
    cubes = {str(i): np.full((2, 2, 2, 2), i, np.float16) for i in range(3)}
    records = [
        {"idx": str(i), "subject": "a", "session": f"d{i}", "group": "HC"} for i in range(3)
    ]
    dataset = ROI3DDataset(records, cubes, _session_views, one_session_per_subject=True)
    for _ in range(20):
        first, second, _ = (float(v.flatten()[0]) for v in dataset[0]["image"])
        assert second == first + 1.0
    with pytest.raises(ValueError, match="one_session_per_subject"):
        ROI3DDataset(records, cubes, _session_views, cross_session_p=0.5)


def test_session_day_reads_oasis_keys_only():
    assert session_day("sub-OAS30000sesd0129") == 129
    assert session_day("sub-000S0000ses20200101") is None  # ADNI: no day count
    assert session_day("d3") is None


def test_longitudinal_pairs_are_ordered_and_far_enough_apart():
    # subject a: days 0, 100, 500 (cube value = idx); subject b: one session
    days = {"0": 0, "1": 100, "5": 500, "9": 0}
    cubes = {k: np.full((2, 2, 2, 2), float(k), np.float16) for k in days}
    records = [
        {
            "idx": k,
            "subject": "b" if k == "9" else "a",
            "group": "HC",
            "session": f"sub-OAS3000{'b' if k == '9' else 'a'}sesd{days[k]:04d}",
        }
        for k in days
    ]
    dataset = ROI3DDataset(
        records,
        cubes,
        _session_views,
        one_session_per_subject=True,
        pair_min_days=365,
        pair_transform=lambda cube: cube * 1.0,
    )
    seen = set()
    for index in (0, 1) * 20:  # the single-session subject b also carries a pair (of a)
        item = dataset[index]
        assert len(item["image"]) == 3  # the SSL views are unchanged
        a, b = float(item["long_a"].flatten()[0]), float(item["long_b"].flatten()[0])
        seen.add((a, b))
        assert item["long_years"] == pytest.approx(
            (days[str(int(b))] - days[str(int(a))]) / 365.25
        )
    assert seen == {(0.0, 5.0), (1.0, 5.0)}  # earlier first; 100 -> 0 days is too close
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2)))
    assert batch["long_a"].shape == (2, 2, 2, 2, 2)
    with pytest.raises(ValueError, match="pair_transform"):
        ROI3DDataset(
            records, cubes, _session_views, one_session_per_subject=True, pair_min_days=365
        )
    with pytest.raises(ValueError, match="no subject"):
        ROI3DDataset(
            records,
            cubes,
            _session_views,
            one_session_per_subject=True,
            pair_min_days=1000,
            pair_transform=lambda cube: cube * 1.0,
        )


def _write_tiny_cohort(tmp_path, ssl_skip_labeled: bool = False):
    """Clinical CSV, manifest (labeled 1, 2; SSL-only 3 kept, 4 skipped) and cube cache."""
    import csv
    import json

    sessions = [
        ("0", "1", "AD", 0),
        ("1", "2", "HC", 0),
        ("2", "3", "HC", 0),
        ("3", "3", "HC", 800),
        ("4", "4", "HC", 0),
        ("5", "5", "AD", 0),
        ("6", "6", "HC", 0),
    ]
    with (tmp_path / "clinical.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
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
        for idx, s, g, d in sessions:
            writer.writerow(
                [idx, "OASIS3", f"sub-OAS3000{s}sesd{d:04d}", "True", "70", "", g, "-", "12"]
            )
    role = {
        "1": ("train", "1"),
        "2": ("train", "1"),
        "3": ("train", "0"),
        "4": ("train", "0"),
        "5": ("test", "1"),
        "6": ("val", "1"),
    }
    with (tmp_path / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["split", "subject", "idx", "session", "group", "primary", "labeled", "ssl_skip"]
        )
        for idx, s, g, d in sessions:
            skip = s == "4" or (ssl_skip_labeled and s == "1")
            writer.writerow(
                [
                    role[s][0],
                    f"sub-OAS3000{s}",
                    idx,
                    f"sub-OAS3000{s}sesd{d:04d}",
                    g,
                    "1" if d == 0 else "0",
                    role[s][1],
                    "1" if skip else "",
                ]
            )
    np.save(tmp_path / "cache.npy", np.zeros((len(sessions), 2, 4, 4, 4), np.float16))
    (tmp_path / "cache.json").write_text(json.dumps({"idx": [s[0] for s in sessions]}))
    return ROI3DDataModule(
        csv_path=str(tmp_path / "clinical.csv"),
        cache_path=str(tmp_path / "cache.npy"),
        manifest_path=str(tmp_path / "manifest.csv"),
        batch_size=2,
        pair_min_days=365,
        pair_transform=lambda cube: cube * 1.0,
        eval_transform=lambda cube: (cube, cube),
    )  # SSL eval views: a pair


def test_ssl_skip_leaves_subjects_out_of_ssl_training_only(tmp_path):
    dm = _write_tiny_cohort(tmp_path)
    dm.setup()
    trained = {r["subject"] for r in dm.train_dataset.records}
    assert trained == {"sub-OAS30001", "sub-OAS30002", "sub-OAS30003"}
    assert dm.unlabeled_subjects == ["sub-OAS30003", "sub-OAS30004"]  # still SSL-only
    assert "sub-OAS30004" not in dm.subject_labels
    labeled = {
        r["subject"]
        for r in dm.eval_dataset("train", None).records
        if r["subject"] in dm.subject_labels
    }
    assert labeled == {"sub-OAS30001", "sub-OAS30002"}  # the probe input is unchanged
    records = dm.train_dataset.records
    assert [
        [(records[i]["subject"], records[j]["subject"]) for i, j in pairs]
        for pairs in dm.train_dataset.subject_pairs
    ] == [[("sub-OAS30003", "sub-OAS30003")]]


def test_ssl_skip_on_a_labeled_row_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="ssl_skip"):
        _write_tiny_cohort(tmp_path, ssl_skip_labeled=True).setup()


def test_probe_primary_only_reads_the_evaluated_session(tmp_path):
    """SSL training draws from every session of a subject; the probes read the primary one."""
    import csv
    import json

    # (idx, subject, group, day, primary): labeled train subject 1 has a second session
    sessions = [
        ("0", "1", "AD", 0, "1"),
        ("1", "1", "AD", 400, "0"),
        ("2", "2", "HC", 0, "1"),
        ("3", "3", "HC", 0, "1"),
        ("4", "4", "AD", 0, "1"),
    ]
    role = {"1": "train", "2": "train", "3": "val", "4": "test"}
    with (tmp_path / "clinical.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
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
        for idx, s, g, d, _ in sessions:
            writer.writerow(
                [idx, "OASIS3", f"sub-OAS3000{s}sesd{d:04d}", "True", "70", "", g, "-", "12"]
            )

    def write_manifest(primary_of_first: str) -> None:
        with (tmp_path / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["split", "subject", "idx", "session", "group", "primary", "labeled"])
            for idx, s, g, d, p in sessions:
                writer.writerow(
                    [
                        role[s],
                        f"sub-OAS3000{s}",
                        idx,
                        f"sub-OAS3000{s}sesd{d:04d}",
                        g,
                        primary_of_first if idx == "0" else p,
                        "1",
                    ]
                )

    np.save(tmp_path / "cache.npy", np.zeros((len(sessions), 2, 4, 4, 4), np.float16))
    (tmp_path / "cache.json").write_text(json.dumps({"idx": [s[0] for s in sessions]}))

    def datamodule(primary_only: bool) -> ROI3DDataModule:
        return ROI3DDataModule(
            csv_path=str(tmp_path / "clinical.csv"),
            cache_path=str(tmp_path / "cache.npy"),
            manifest_path=str(tmp_path / "manifest.csv"),
            batch_size=2,
            probe_primary_only=primary_only,
        )

    write_manifest("1")
    dm = datamodule(True)
    dm.setup()
    assert sorted(r["idx"] for r in dm.train_dataset.records) == ["0", "1", "2"]  # SSL: all
    assert sorted(r["idx"] for r in dm.eval_dataset("train", None).records) == ["0", "2"]
    every = datamodule(False)
    every.setup()
    assert sorted(r["idx"] for r in every.eval_dataset("train", None).records) == ["0", "1", "2"]
    write_manifest("0")  # subject 1 left without a primary session
    with pytest.raises(ValueError, match="primary"):
        datamodule(True).setup()
