"""Ingestion: cut the hippocampal (or other bilateral ROI) cubes once, into a cache.

Input: the LMDB volumes (``t5_ssl.data.lmdb_store``), 2 mm MNI grids of shape
(97, 115, 97) with axes (left->right, posterior->anterior, inferior->superior), most with a
FreeSurfer parcellation in ``roi`` (aseg 17 = left hippocampus, 53 = right).

Steps (:func:`build_cache` for the hippocampal pair, :func:`build_region_cache` for any
list of ``REGIONS``):

1. normalize every session (``t5_ssl.data.normalization.normalize_volume``, [0, 1]);
2. place one cube per hemisphere around the population-mean centroid of the region over
   the *training* sessions (anatomy only, never the diagnosis), shifted so that it stays
   inside the brain box shared by every session (:func:`cube_start`);
3. store the pair as channels ``[left, right mirrored left-right]``: both hippocampi share
   one orientation, and a left-right flip of the head is exactly a channel swap
   (``t5_ssl.data.views3d.swap_hemispheres``).

The network sees cubes of ``size`` voxels per side (32 -> 64 mm); the cache keeps
``extract_size(size) = round(1.2 * size)`` voxels so random crops and rotations have
margin, and evaluation takes the central ``size`` cube.

Cache format (``data/roi3d/<name>.npy`` + ``.json``): a float16 array
``(sessions, channels, E, E, E)`` that training memory-maps, and its metadata with ``idx``
(the LMDB key of every row, in order) and ``cube_starts`` (the corner of every channel's
cube, so new scans are cut at the same place by :func:`crop_cubes`).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from t5_ssl.data.lmdb_store import open_lmdb, read_payload
from t5_ssl.data.normalization import BRAIN_THRESHOLD, normalize_volume
from t5_ssl.data.splits import select_rows

HIPPOCAMPUS_LABELS = {"left": 17, "right": 53}
LR_AXIS = 0  # volume axis that runs left -> right
# Bilateral regions for multi-ROI caches: (left labels, right labels) of the
# FreeSurfer aparc+aseg parcellation stored in the LMDB ``roi`` volumes.
REGIONS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "hippocampus": ((17,), (53,)),
    "amygdala": ((18,), (54,)),
    "ventricle": ((4,), (43,)),  # lateral ventricle
    "entorhinal": ((1006,), (2006,)),
    # posterior + isthmus cingulate and precuneus (posteromedial cortex)
    "posteromedial": ((1023, 1010, 1025), (2023, 2010, 2025)),
    # inferior + middle temporal gyri (lateral temporal neocortex)
    "lateral_temporal": ((1009, 1015), (2009, 2015)),
    # inferior parietal + supramarginal (lateral parietal association cortex)
    "parietal": ((1008, 1031), (2008, 2031)),
}


def extract_size(size: int) -> int:
    """Side of the cached cube for an evaluated side of ``size`` (20 % margin)."""
    return round(1.2 * size)


def cube_start(center: float, extract: int, low: int, high: int) -> int:
    """First index of a cube around `center`, shifted to lie inside [low, high]."""
    start = round(center) - extract // 2
    if high - low + 1 >= extract:
        start = min(max(start, low), high - extract + 1)
    return start


def _manifest_sessions(csv_path: str, manifest_path: str) -> tuple[list[dict[str, str]], set[str]]:
    """Every manifest session (train, val, test order) and the LMDB keys of training ones."""
    selected, _ = select_rows(csv_path, manifest_path, False, 42, 0.7, 0.15)
    rows = [row for split in ("train", "val", "test") for row in selected[split]]
    return rows, {row["idx"] for row in selected["train"]}


def build_cache(
    cache_path: str | Path, *, csv_path: str, lmdb_path: str, manifest_path: str, size: int
) -> dict[str, Any]:
    """Crop and store both hippocampal cubes of every manifest session."""
    rows, train_idx = _manifest_sessions(csv_path, manifest_path)
    extract = extract_size(size)
    env = open_lmdb(lmdb_path)

    def volume_of(txn: Any, row: dict[str, str]) -> tuple[np.ndarray, dict]:
        payload = read_payload(txn, row["idx"])
        if payload["original_code"] != row["session"]:
            raise ValueError(f"LMDB/CSV mismatch at {row['idx']}")
        return normalize_volume(np.asarray(payload["image"])), payload

    # Pass 1: shared brain box and hippocampal centroids (two passes keep RAM low).
    centroids: dict[str, list[np.ndarray]] = defaultdict(list)
    boxes = []
    with env.begin() as txn:
        for row in rows:
            volume, payload = volume_of(txn, row)
            brain = np.argwhere(volume > BRAIN_THRESHOLD)
            boxes.append((brain.min(axis=0), brain.max(axis=0)))
            # Anatomy only (no diagnosis) and only from training sessions.
            if "roi" in payload and row["idx"] in train_idx:
                roi = np.asarray(payload["roi"])
                for side, label in HIPPOCAMPUS_LABELS.items():
                    voxels = np.argwhere(roi == label)
                    if len(voxels):
                        centroids[side].append(voxels.mean(axis=0))
    low = np.max([box[0] for box in boxes], axis=0)  # brain box shared by every session
    high = np.min([box[1] for box in boxes], axis=0)
    centers = {side: np.mean(values, axis=0) for side, values in centroids.items()}
    starts = {
        side: [cube_start(centers[side][a], extract, int(low[a]), int(high[a])) for a in range(3)]
        for side in HIPPOCAMPUS_LABELS
    }
    # Pass 2: crop.
    cubes = np.empty((len(rows), 2, extract, extract, extract), dtype=np.float16)
    empty_slices: Counter[str] = Counter()
    txn = env.begin()
    for i, row in enumerate(rows):
        volume = volume_of(txn, row)[0]
        for channel, side in enumerate(("left", "right")):
            s = starts[side]
            cube = volume[s[0] : s[0] + extract, s[1] : s[1] + extract, s[2] : s[2] + extract]
            if cube.shape != (extract,) * 3:
                raise RuntimeError(f"{side} cube leaves the volume: start={s}")
            if side == "right":
                cube = np.flip(cube, axis=LR_AXIS)
            cubes[i, channel] = cube
            # Slices of the evaluated central cube that contain no brain voxel.
            margin = (extract - size) // 2
            core = cube[margin : margin + size, margin : margin + size, margin : margin + size]
            for axis in range(3):
                other = tuple(a for a in range(3) if a != axis)
                empty_slices[f"{side}_axis{axis}"] += int(
                    ((core > BRAIN_THRESHOLD).sum(axis=other) == 0).sum()
                )
    txn.abort()
    meta = {
        "size": size,
        "extract": extract,
        "sessions": len(rows),
        "hippocampus_centers_voxel": {k: v.round(2).tolist() for k, v in centers.items()},
        "centroid_sessions": {k: len(v) for k, v in centroids.items()},
        "shared_brain_box": [low.tolist(), high.tolist()],
        "cube_starts": starts,
        "empty_slices_in_evaluated_cube": dict(empty_slices),
        "channels": ["left hippocampus", "right hippocampus mirrored left-right"],
    }
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Raw .npy so training processes can memory-map it and share the OS page cache.
    meta["idx"] = [row["idx"] for row in rows]
    np.save(cache_path.with_suffix(".npy"), cubes)
    cache_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def build_region_cache(
    cache_path: str | Path,
    *,
    csv_path: str,
    lmdb_path: str,
    manifest_path: str,
    size: int,
    regions: list[str],
) -> dict[str, Any]:
    """Like :func:`build_cache` for any list of bilateral ``REGIONS``.

    Channels are ``[left, right mirrored]`` per region, in order (so a
    left-right flip of the head swaps the channels of each pair). Each cube is
    centered on the region's population-mean centroid over the training
    sessions, shifted into the brain box shared by every session when it fits
    and always into the volume (a 64-voxel ROI needs a 77-voxel cube, wider
    than that box). Cubes are written to a memory-mapped ``.npy``.
    """
    rows, train_idx = _manifest_sessions(csv_path, manifest_path)
    extract = extract_size(size)
    env = open_lmdb(lmdb_path)
    sides = [
        (region, side, labels)
        for region in regions
        for side, labels in zip(("left", "right"), REGIONS[region], strict=True)
    ]
    sums = {(r, s): np.zeros(3) for r, s, _ in sides}
    counts = {(r, s): 0 for r, s, _ in sides}
    low = high = None
    shape = None
    with env.begin() as txn:
        for row in rows:
            payload = read_payload(txn, row["idx"])
            if payload["original_code"] != row["session"]:
                raise ValueError(f"LMDB/CSV mismatch at {row['idx']}")
            volume = normalize_volume(np.asarray(payload["image"]))
            shape = volume.shape
            brain = np.argwhere(volume > BRAIN_THRESHOLD)
            lo, hi = brain.min(axis=0), brain.max(axis=0)
            low = lo if low is None else np.maximum(low, lo)
            high = hi if high is None else np.minimum(high, hi)
            if "roi" in payload and row["idx"] in train_idx:
                roi = np.asarray(payload["roi"])
                for region, side, labels in sides:
                    voxels = np.argwhere(np.isin(roi, labels))
                    if len(voxels):
                        sums[(region, side)] += voxels.mean(axis=0)
                        counts[(region, side)] += 1
    assert shape is not None and low is not None and high is not None
    centers = {key: sums[key] / max(1, counts[key]) for key in sums}

    def start(center: float, axis: int) -> int:
        first = cube_start(center, extract, int(low[axis]), int(high[axis]))
        return int(min(max(first, 0), shape[axis] - extract))

    starts = {key: [start(centers[key][a], a) for a in range(3)] for key in centers}
    cache_path = Path(cache_path).with_suffix(".npy")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cubes = np.lib.format.open_memmap(
        cache_path,
        mode="w+",
        dtype=np.float16,
        shape=(len(rows), len(sides), extract, extract, extract),
    )
    with env.begin() as txn:
        for i, row in enumerate(rows):
            volume = normalize_volume(np.asarray(read_payload(txn, row["idx"])["image"]))
            for channel, (region, side, _) in enumerate(sides):
                o = starts[(region, side)]
                cube = volume[o[0] : o[0] + extract, o[1] : o[1] + extract, o[2] : o[2] + extract]
                if side == "right":
                    cube = np.flip(cube, axis=LR_AXIS)
                cubes[i, channel] = cube
    cubes.flush()
    meta = {
        "size": size,
        "extract": extract,
        "sessions": len(rows),
        "regions": regions,
        "channels": [
            f"{region} {side}" + (" mirrored left-right" if side == "right" else "")
            for region, side, _ in sides
        ],
        "labels": {region: [list(v) for v in REGIONS[region]] for region in regions},
        "centers_voxel": {f"{r}_{s}": centers[(r, s)].round(2).tolist() for r, s, _ in sides},
        "centroid_sessions": {f"{r}_{s}": counts[(r, s)] for r, s, _ in sides},
        "cube_starts": {f"{r}_{s}": starts[(r, s)] for r, s, _ in sides},
        "shared_brain_box": [low.tolist(), high.tolist()],
        "idx": [row["idx"] for row in rows],
    }
    cache_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def crop_cubes(volume: np.ndarray, starts: dict[str, list[int]], extract: int) -> np.ndarray:
    """Cut a cache's cubes from one normalized MRI at the cache's own ``cube_starts``.

    Channels in cube_starts order; ``*right`` cubes mirrored left-right. Extends a cache
    with new sessions (scripts/1_data/extend_roi_caches.py) and cuts the cubes of new
    scans (scripts/6_deploy/predict_ad.py).
    """
    out = np.empty((len(starts), extract, extract, extract), dtype=np.float16)
    for channel, (key, (a, b, c)) in enumerate(starts.items()):
        cube = volume[a : a + extract, b : b + extract, c : c + extract]
        if cube.shape != (extract,) * 3:
            raise RuntimeError(f"{key} cube leaves the volume: start={(a, b, c)}")
        out[channel] = np.flip(cube, axis=LR_AXIS) if key.endswith("right") else cube
    return out


def load_cube_cache(cache_path: str | Path) -> dict[str, np.ndarray]:
    """LMDB key -> memory-mapped ``(C, E, E, E)`` cube of a cache (``.npy`` + ``.json``)."""
    cubes = np.load(cache_path, mmap_mode="r")
    order = json.loads(Path(cache_path).with_suffix(".json").read_text(encoding="utf-8"))["idx"]
    return {idx: cubes[i] for i, idx in enumerate(order)}
