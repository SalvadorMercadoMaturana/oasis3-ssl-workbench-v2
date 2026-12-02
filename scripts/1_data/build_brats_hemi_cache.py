"""BraTS 2020 whole brain as hemisphere pairs (the hemibrain48 format), four MRI sequences.

    python scripts/1_data/build_brats_hemi_cache.py                  # 369 training + 125 validation
    python scripts/1_data/build_brats_hemi_cache.py --limit 4        # smoke test

Input: the Kaggle copy of BraTS 2020 (``data/brats2020/brats20.zip``, see
``build_brats_cache.py``): skull-stripped, registered to SRI24 at 1 mm (240 x 240 x 155).
Every subject of the training set (369, with expert segmentation and grade) and of the
validation set (125, no labels: SSL-only items) is cut like ``build_hemibrain_cache.py``
cuts OASIS-3:

- RAS orientation, 2 mm voxels by 2 x 2 x 2 block mean (120 x 120 x 77), each sequence
  normalized on its own with ``normalize_volume`` (1-99th percentile of the nonzero voxels
  to [0, 1]), as the T1 of ``build_brats_cache.py``;
- the union brain box of the 369 training T1 (x 21..99, y 9..106, z 0..74 on the 2 mm
  grid) is split at the midline, voxel x = 60 (mirror symmetry of the mean brain mask:
  x <-> 120 - x; the midline voxel itself is dropped, as hemibrain splits between voxels);
  left = x 21..59, right = x 99..61 (mirrored, lateral -> medial in both);
- each 39 x 97 x 74 hemisphere box is smoothed along the downsampled axes and resampled to
  SIZE^3 (about 1.6 x 4.0 x 3.1 mm for SIZE 48, OASIS hemibrain 1.6 x 4.0 x 3.5), centred in
  an extract of round(1.2 * SIZE) filled with 0.

Channels, sequence-major pairs so that ``swap_hemispheres`` (left/right swap of every
pair) works unchanged: [T1 L, T1 R, T1ce L, T1ce R, T2 L, T2 R, FLAIR L, FLAIR R].

Outputs:

- ``data/roi3d/brats_hemi_s48.npy`` (494 x 8 x 58^3, float16) + ``.json`` (``idx`` = the
  BraTS 2020 subject ID, the key of the manifest and of the clinical CSV); registered as
  ``--roi brats_hemi48`` in ``t5_ssl.recipes.ROIS``;
- ``data/brats2020/tumor_hemi_s48.npy`` (369 x 2 x 58^3, uint8): the whole-tumor fraction
  (labels 1, 2, 4) of every voxel of the same two hemisphere cubes, x 255, for the
  occlusion-vs-tumor analysis; ``.json`` with its ``idx``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from t5_ssl.data.normalization import normalize_volume  # noqa: E402

ZIP = REPO / "data/brats2020/brats20.zip"
TRAIN = "BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/"
VALIDATION = "BraTS2020_ValidationData/MICCAI_BraTS2020_ValidationData/"
SEQUENCES = ("t1", "t1ce", "t2", "flair")
# 2 mm grid (120 x 120 x 77): union brain box of the training T1 (> 0.05) and midline.
X0, MID, X1, Y0, Y1, Z0, Z1 = 21, 60, 100, 9, 106, 0, 74
BOX = (MID - X0, Y1 - Y0, Z1 - Z0)  # 39 x 97 x 74


def nifti(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    import nibabel as nib

    img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(zf.read(name)))
    return np.asarray(img.dataobj, dtype=np.float32)


def block_mean(volume: np.ndarray) -> np.ndarray:
    x, y, z = (s // 2 * 2 for s in volume.shape)
    return volume[:x, :y, :z].reshape(x // 2, 2, y // 2, 2, z // 2, 2).mean(axis=(1, 3, 5))


def halves(vol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Left box and right box mirrored left-right (lateral -> medial in both)."""
    return vol[X0:MID, Y0:Y1, Z0:Z1], vol[X1 - 1 : MID : -1, Y0:Y1, Z0:Z1]


def resample(half: np.ndarray, size: int, extract: int) -> np.ndarray:
    zoom = [size / s for s in half.shape]
    sigma = [0.4 / z if z < 1 else 0.0 for z in zoom]
    half = ndimage.gaussian_filter(half, sigma) if any(sigma) else half
    r = ndimage.zoom(half, zoom, order=1, prefilter=False)[:size, :size, :size]
    out = np.zeros((extract,) * 3, np.float32)
    m = (extract - size) // 2
    out[m : m + r.shape[0], m : m + r.shape[1], m : m + r.shape[2]] = r
    return out


def subject_files(zf: zipfile.ZipFile, prefix: str) -> dict[str, dict[str, str]]:
    files: dict[str, dict[str, str]] = {}
    for name in zf.namelist():
        if not (name.startswith(prefix) and name.endswith(".nii")):
            continue
        subject, fname = name.split("/")[-2:]
        kind = (
            fname[len(subject) + 1 : -4] if fname.startswith(subject) else "seg"
        )  # 355: W39_..._Segm.nii
        files.setdefault(subject, {})[kind] = name
    return dict(sorted(files.items()))


_ZF: zipfile.ZipFile | None = None


def work(job: tuple[str, dict[str, str], int]) -> tuple[str, np.ndarray, np.ndarray | None]:
    global _ZF
    if _ZF is None:
        _ZF = zipfile.ZipFile(ZIP)
    subject, files, size = job
    extract = round(1.2 * size)
    cube = np.zeros((2 * len(SEQUENCES), extract, extract, extract), np.float16)
    shape = None
    for s, seq in enumerate(SEQUENCES):
        vol = nifti(_ZF, files[seq])
        shape = shape or vol.shape
        if vol.shape != shape or shape != (240, 240, 155):
            raise ValueError(f"{subject} {seq}: shape {vol.shape}")
        vol = normalize_volume(block_mean(vol))
        for h, half in enumerate(halves(vol)):
            cube[2 * s + h] = np.clip(resample(half, size, extract), 0, 1).astype(np.float16)
    tumor = None
    if "seg" in files:
        seg = (nifti(_ZF, files["seg"]) > 0).astype(np.float32)
        frac = block_mean(seg)
        tumor = np.stack(
            [np.round(255 * np.clip(resample(h, size, extract), 0, 1)) for h in halves(frac)]
        ).astype(np.uint8)
    return subject, cube, tumor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--size", type=int, default=48)
    parser.add_argument("--out", type=Path, default=REPO / "data/roi3d/brats_hemi_s48.npy")
    parser.add_argument(
        "--tumor-out", type=Path, default=REPO / "data/brats2020/tumor_hemi_s48.npy"
    )
    parser.add_argument("--limit", type=int, default=None, help="first N subjects of each set")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    extract = round(1.2 * args.size)
    with zipfile.ZipFile(ZIP) as zf:
        train = subject_files(zf, TRAIN)
        valid = subject_files(zf, VALIDATION)
    if args.limit:
        train = dict(list(train.items())[: args.limit])
        valid = dict(list(valid.items())[: args.limit])
    order = [*train, *valid]
    files = {**train, **valid}
    cubes = np.lib.format.open_memmap(
        args.out,
        mode="w+",
        dtype=np.float16,
        shape=(len(order), 2 * len(SEQUENCES), *(extract,) * 3),
    )
    tumor = np.lib.format.open_memmap(
        args.tumor_out, mode="w+", dtype=np.uint8, shape=(len(train), 2, *(extract,) * 3)
    )
    position = {s: i for i, s in enumerate(order)}
    t0 = time.time()
    with Pool(args.workers) as pool:
        for n, (subject, cube, mask) in enumerate(
            pool.imap_unordered(work, [(s, files[s], args.size) for s in order], chunksize=2)
        ):
            cubes[position[subject]] = cube
            if subject in train:
                tumor[position[subject]] = mask
            if (n + 1) % 25 == 0:
                print(f"  {n + 1}/{len(order)} subjects  {time.time() - t0:.0f}s", flush=True)
    cubes.flush()
    tumor.flush()
    box = [list(s) for s in ((X0, Y0, Z0), (X1, Y1, Z1))]
    voxel = [round(2 * b / args.size, 2) for b in BOX]
    meta = {
        "size": args.size,
        "extract": extract,
        "sessions": len(order),
        "idx": order,
        "kind": "brats_hemibrain",
        "training_subjects": len(train),
        "validation_subjects": len(valid),
        "source_box_xyz_2mm": box,
        "midline_2mm": MID,
        "hemisphere_shape_2mm": list(BOX),
        "voxel_mm": voxel,
        "channels": [f"{q} {h}" for q in SEQUENCES for h in ("left", "right mirrored left-right")],
        "normalization": "normalize_volume per sequence (robust 1-99 percentile of nonzero "
        "voxels -> [0, 1]) on the 2 mm block mean",
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    args.tumor_out.with_suffix(".json").write_text(
        json.dumps(
            {
                "idx": list(train),
                "channels": ["left", "right mirrored"],
                "value": "whole-tumor fraction (labels 1, 2, 4) x 255",
                **{k: meta[k] for k in ("size", "extract", "source_box_xyz_2mm", "midline_2mm")},
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print("saved", args.out, cubes.shape, args.tumor_out, tumor.shape, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
