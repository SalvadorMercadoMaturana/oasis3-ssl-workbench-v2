"""Expanded SSL base: whole-brain sub-cube pairs of the SSL sessions + unlabeled BraTS T1.

    python scripts/1_data/build_wholebrain_ssl_cache.py \
        --manifest campaign_ssl3d_runpod/split_simple40/manifest.csv --out data/roi3d/wbssl40_s32

The pauta T4 suggests dividing the ~5000 3D images into sub-cubes to have more data.
This cache adds, for every training session of the manifest (the SSL pool), the cube
pairs of a grid over the whole brain, and the T1 of the 125 BraTS 2020 *validation*
subjects (released without segmentation, never evaluated: the BraTS analysis uses the
369 training subjects), so that an SSL run can also see tumors.

Same preprocessing as the training caches: OASIS-3 volumes from the LMDB (2 mm MNI,
``normalize_volume``), BraTS as ``build_brats_cache.py`` (RAS, 2 mm block mean,
``normalize_volume``); pairs ``[left cube ending at the midline, mirror-image right cube
flipped left-right]`` cut with ``extract = 38`` voxels around each 32^3 position (as
``hippo_s32``: room for the random crops and rotations, the probe never reads this cache).
OASIS-3 positions come from its own population brain mask (``grid_from_mask``, stride 16,
>= 30 % brain); BraTS uses the positions of ``data/roi3d/brats_grid_s32.json``. Voxels
outside the volume are zero (background).

Output ``<out>.npy`` (pairs x 2 x 38^3, float16) and ``<out>.json`` with ``idx`` (keys
``<session idx>@y<y>z<z>`` and ``<BraTS subject>@y<y>z<z>``), ``groups`` (session idx ->
rows) and ``extra_subjects`` (BraTS subject -> rows), read by
``t5_ssl.data.roi3d.ROI3DDataModule(ssl_extra_cache=...)`` (``++data.ssl_extra_cache``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_brats_cache import BRAIN_THRESHOLD, SIZE, block, grid_from_mask, nifti  # noqa: E402

from t5_ssl.data.cubes import extract_size  # noqa: E402
from t5_ssl.data.lmdb_store import open_lmdb, read_payload  # noqa: E402
from t5_ssl.data.normalization import normalize_volume  # noqa: E402

VALIDATION = "BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData/"
EXTRACT = extract_size(SIZE)  # 38, as hippo_s32
MARGIN = (EXTRACT - SIZE) // 2


def pairs_of(volume: np.ndarray, g: dict) -> list[tuple[str, np.ndarray]]:
    """``(position, (2, 38, 38, 38))`` pairs of a volume; outside the volume = 0."""
    vp = np.pad(volume, MARGIN)  # padded index = original index + MARGIN
    xl, xr = g["x_start_left"], g["x_start_right"]
    out = []
    for p in g["positions"]:
        y, z = p["y"], p["z"]
        left = vp[xl : xl + EXTRACT, y : y + EXTRACT, z : z + EXTRACT]
        right = vp[xr : xr + EXTRACT, y : y + EXTRACT, z : z + EXTRACT][::-1]
        out.append((f"y{y}z{z}", np.stack([left, right])))
    return out


def oasis_sessions(manifest: Path) -> list[str]:
    with manifest.open(encoding="utf-8") as stream:
        return sorted(
            {
                r["idx"]
                for r in csv.DictReader(stream)
                if r["split"] == "train" and r.get("ssl_skip") != "1"
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lmdb", type=Path, default=REPO / "data/dementia/mni-dataset.lmdb")
    parser.add_argument("--zip", type=Path, default=REPO / "data/brats2020/brats20.zip")
    parser.add_argument("--brats-grid", type=Path, default=REPO / "data/roi3d/brats_grid_s32.json")
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--min-brain", type=float, default=0.3)
    args = parser.parse_args()
    started = time.time()
    sessions = oasis_sessions(args.manifest)
    env = open_lmdb(args.lmdb)

    def oasis_volume(txn, idx: str) -> np.ndarray:
        return normalize_volume(np.asarray(read_payload(txn, idx)["image"]))

    with env.begin() as txn:  # pass 1: population brain mask
        mean = None
        for idx in sessions:
            mask = oasis_volume(txn, idx) > BRAIN_THRESHOLD
            mean = mask.astype(np.float64) if mean is None else mean + mask
    g_oasis = grid_from_mask(mean / len(sessions), args.stride, args.min_brain)
    g_brats = json.loads(args.brats_grid.read_text(encoding="utf-8"))
    with zipfile.ZipFile(args.zip) as zf:
        brats = sorted(
            n for n in zf.namelist() if n.startswith(VALIDATION) and n.endswith("_t1.nii")
        )
    n = len(sessions) * len(g_oasis["positions"]) + len(brats) * len(g_brats["positions"])
    cubes = np.lib.format.open_memmap(
        args.out.with_suffix(".npy"), "w+", np.float16, (n, 2, EXTRACT, EXTRACT, EXTRACT)
    )
    keys: list[str] = []
    groups: dict[str, list[int]] = {}
    extra: dict[str, list[int]] = {}

    def add(owner: dict, name: str, items: list) -> None:
        rows = []
        for pos, pair in items:
            cubes[len(keys)] = pair.astype(np.float16)
            rows.append(len(keys))
            keys.append(f"{name}@{pos}")
        owner[name] = rows

    with env.begin() as txn:  # pass 2: OASIS-3 sub-cubes
        for idx in sessions:
            add(groups, idx, pairs_of(oasis_volume(txn, idx), g_oasis))
    print(
        f"OASIS-3: {len(sessions)} sessions x {len(g_oasis['positions'])} positions, "
        f"{time.time() - started:.0f} s",
        flush=True,
    )
    with zipfile.ZipFile(args.zip) as zf:  # BraTS validation T1, as build_brats_cache
        for name in brats:
            t1 = normalize_volume(block(nifti(zf, name).astype(np.float32), "mean"))
            if list(t1.shape) != g_brats["volume_shape_2mm"]:
                raise ValueError(f"{name}: 2 mm shape {t1.shape}")
            add(extra, name.split("/")[-2], pairs_of(t1, g_brats))
    cubes.flush()
    if len(keys) != n:
        raise RuntimeError(f"wrote {len(keys)} pairs, expected {n}")
    meta = {
        "size": SIZE,
        "extract": EXTRACT,
        "pairs": n,
        "manifest": args.manifest.as_posix(),
        "sources": {
            "oasis3": f"{len(sessions)} training sessions of the manifest (LMDB, 2 mm MNI)",
            "brats": f"{len(brats)} BraTS 2020 validation subjects, T1 (no segmentation)",
        },
        "grid_oasis3": g_oasis,
        "grid_brats": {
            k: g_brats[k] for k in ("mirror_k", "x_start_left", "x_start_right", "positions")
        },
        "channels": [
            "left hemisphere cube ending at the midline",
            "mirror-image right hemisphere cube, flipped left-right",
        ],
        "idx": keys,
        "groups": groups,
        "extra_subjects": extra,
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta) + "\n", encoding="utf-8")
    print(
        f"{n} pairs ({len(sessions)} OASIS-3 sessions, {len(brats)} BraTS subjects) -> "
        f"{args.out.with_suffix('.npy')}, {time.time() - started:.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
