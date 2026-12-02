"""Shared look of the campaign figures and the readers the report scripts have in common.

Moved here on 2026-11-25 from ``scripts/5_reports/plot_ssl3d_runpod.py`` (now in
``scripts/legacy/``), which had become the style library of every report script while
also drawing the figures of one October campaign. The current report scripts
(``scripts/5_reports/``) and the archived ones (``scripts/legacy/``) both import it, so
every figure keeps the same palette and axes. Importing it selects the non-interactive
Agg backend and sets the matplotlib defaults below.

    from t5_ssl import reporting as base
    fig, ax = base.plt.subplots(); base.style(ax); fig.savefig(base.FIGURES / "x.png")
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "campaign_ssl3d_runpod"
FIGURES = CAMPAIGN / "figures"
# Categorical slots of the report palette, in fixed order (rotation pretext = "#eda100").
COLOR = {"vicreg": "#2a78d6", "byol": "#eb6834", "dinov2": "#1baf7a"}
LABEL = {"vicreg": "VICReg", "byol": "BYOL", "dinov2": "DINOv2"}
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# (label, key in a protocol-v1 ``cv`` block, key in its ``test`` block)
METRICS = [
    ("AUROC", "auc", "test_auc"),
    ("F1-macro", "f1", "test_f1_macro"),
    ("AUPR", "aupr", "test_average_precision"),
]

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": BASE,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.titlecolor": INK,
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb",
    }
)


def load_dir(path: Path) -> dict[str, list[dict]]:
    """``result.json`` of every run under ``path``, grouped by run name without the seed."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for result in sorted(path.glob("*/result.json")):
        groups[result.parent.name.rsplit("_s", 1)[0]].append(
            json.loads(result.read_text(encoding="utf-8"))
        )
    for result in sorted(path.glob("*_s*.json")):
        groups[result.stem.rsplit("_s", 1)[0]].append(
            json.loads(result.read_text(encoding="utf-8"))
        )
    return groups


def metric(doc: dict, split: str, key: tuple[str, str, str]) -> float:
    """One protocol-v1 metric of a ``result.json``: clean CV or test."""
    return doc["cv"]["clean"]["metrics"][key[1]] if split == "cv" else doc["test"][key[2]]


def style(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def bar(
    ax: plt.Axes,
    x: float,
    docs: list[dict],
    split: str,
    key: tuple,
    color: str,
    width: float,
    alpha: float = 1.0,
    label: str | None = None,
    text_y: float = 0.565,
    hatch: str | None = None,
) -> None:
    """Bar = mean over seeds, points = seeds, value written vertically at ``text_y``."""
    values = [metric(d, split, key) for d in docs]
    mean = float(np.mean(values))
    ax.bar(
        x,
        mean,
        width=width,
        color=color,
        alpha=alpha,
        edgecolor="white",
        linewidth=1.2,
        label=label,
        hatch=hatch,
    )
    if len(values) > 1:
        ax.scatter([x] * len(values), values, s=9, color=INK, zorder=3, linewidths=0)
    ax.text(
        x, text_y, f"{mean:.3f}", ha="center", va="bottom", fontsize=6.5, color=INK, rotation=90
    )


def series(doc: dict, stage: str, term: str) -> list[float] | None:
    """Per-epoch curve of one loss term (``stage`` = train / val) from a ``result.json``."""
    metrics = doc.get("training_metrics") or {}
    key = f"{stage}/loss_epoch" if (stage, term) == ("train", "loss") else f"{stage}/{term}"
    return metrics.get(key)
