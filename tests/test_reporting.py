"""t5_ssl.reporting: the shared figure style and result readers of the report scripts."""

from __future__ import annotations

import json
from pathlib import Path

from t5_ssl import reporting


def _result(cv_auc: float, test_auc: float) -> dict:
    return {"cv": {"clean": {"metrics": {"auc": cv_auc}}}, "test": {"test_auc": test_auc}}


def test_load_dir_groups_seeds_and_metric_reads_both_splits(tmp_path: Path) -> None:
    for seed, auc in ((1, 0.7), (2, 0.8)):
        run = tmp_path / f"byol_wide_s{seed}"
        run.mkdir()
        (run / "result.json").write_text(json.dumps(_result(auc, auc + 0.1)), encoding="utf-8")
    groups = reporting.load_dir(tmp_path)
    assert list(groups) == ["byol_wide"] and len(groups["byol_wide"]) == 2
    key = reporting.METRICS[0]
    assert reporting.metric(groups["byol_wide"][0], "cv", key) == 0.7
    assert reporting.metric(groups["byol_wide"][1], "test", key) == 0.9


def test_style_and_bar_draw_without_a_display() -> None:
    fig, ax = reporting.plt.subplots()
    reporting.style(ax)
    reporting.bar(
        ax,
        0,
        [_result(0.7, 0.8), _result(0.9, 0.8)],
        "cv",
        reporting.METRICS[0],
        reporting.COLOR["byol"],
        0.5,
    )
    assert not ax.spines["top"].get_visible()
    assert abs(ax.patches[0].get_height() - 0.8) < 1e-9  # bar = mean over seeds
    reporting.plt.close(fig)


def test_series_reads_the_training_curve_keys() -> None:
    doc = {"training_metrics": {"train/loss_epoch": [3.0, 2.0], "val/invariance": [1.0]}}
    assert reporting.series(doc, "train", "loss") == [3.0, 2.0]
    assert reporting.series(doc, "val", "invariance") == [1.0]
    assert reporting.series({}, "val", "loss") is None
