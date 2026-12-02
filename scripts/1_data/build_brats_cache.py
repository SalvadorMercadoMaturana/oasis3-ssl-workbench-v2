"""BraTS 2020 (training set, 369 gliomas) as cube pairs in the format of the hippocampal caches.

    python scripts/1_data/build_brats_cache.py                     # from data/brats2020/brats20.zip

The zip is the public Kaggle copy of the BraTS 2020 training and validation data
(``awsaf49/brats20-dataset-training-validation``, 4.5 GB): per subject T1, T1ce, T2,
FLAIR and the expert segmentation (1 = necrotic / non-enhancing core, 2 = edema,
4 = enhancing tumor), skull-stripped and registered to SRI24 at 1 mm (240 x 240 x 155);
``name_mapping.csv`` gives the grade (293 HGG, 76 LGG). Only the native **T1** is used:
it is the contrast the encoders were trained on (OASIS-3 T1w).

Preprocessing, as the OASIS-3 cubes (``t5_ssl.data.roi3d``): RAS orientation (axes
left->right, posterior->anterior, inferior->superior), 2 mm voxels by 2 x 2 x 2 block
mean (155 slices -> 154 -> 77), intensities to [0, 1] with ``normalize_volume`` (1-99th
percentile of the nonzero voxels). The segmentation becomes, per 2 mm voxel, the number
of 1 mm voxels (0-8) of each label, so any sum over a region is the tumor volume in mm^3.

Cube pairs: one fixed grid in the shared SRI24 space. Channel 0 is a 32^3 cube (64 mm)
of the left hemisphere that ends at the midline; channel 1 is its mirror image in the
right hemisphere, flipped left-right: the ``[left, right mirrored]`` layout of
``hippo_s32``, so the frozen encoders see the same kind of input at every position of the
brain. Positions run along y and z with ``--stride`` voxels (16 = 32 mm, half a cube); a
position stays when the population-mean brain mask fills at least ``--min-brain`` of it.

Outputs:

- ``data/brats2020/t1_2mm.npy`` (subjects x 120 x 120 x 77, float16) and
  ``seg_2mm.npy`` (subjects x 3 x 120 x 120 x 77, uint8 counts of labels 1, 2, 4);
- ``data/brats2020/subjects.csv``: subject, grade, tumor volumes, brain intensity;
- ``data/roi3d/brats_grid_s32.npy`` + ``.json``: the cube pairs (pairs x 2 x 32^3,
  float16) with ``idx`` = ``<subject>@y<start>z<start>``, for ``scripts/4_evaluate/embed_all.py --cache``;
- ``data/brats2020/pairs.csv``: per pair, subject, grade, position, brain fraction and the
  tumor volume of each label in each hemisphere (mm^3), the labels of the lesion analyses.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from t5_ssl.data.normalization import normalize_volume  # noqa: E402

TRAIN = "BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/"
LABELS = (1, 2, 4)  # necrotic/non-enhancing core, edema, enhancing tumor
SIZE = 32
BRAIN_THRESHOLD = 0.05  # as t5_ssl.data.normalization


def nifti(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    import nibabel as nib

    img = nib.as_closest_canonical(nib.Nifti1Image.from_bytes(zf.read(name)))
    return np.asarray(img.dataobj)


def block(volume: np.ndarray, reduce: str) -> np.ndarray:
    """2 x 2 x 2 blocks (odd trailing slices dropped): mean or sum."""
    x, y, z = (s // 2 * 2 for s in volume.shape)
    v = volume[:x, :y, :z].reshape(x // 2, 2, y // 2, 2, z // 2, 2)
    return v.mean(axis=(1, 3, 5)) if reduce == "mean" else v.sum(axis=(1, 3, 5))


def subject_files(zf: zipfile.ZipFile) -> dict[str, dict[str, str]]:
    files: dict[str, dict[str, str]] = {}
    for name in zf.namelist():
        if not (name.startswith(TRAIN) and name.endswith(".nii")):
            continue
        subject, fname = name.split("/")[-2:]
        kind = (
            fname[len(subject) + 1 : -4] if fname.startswith(subject) else "seg"
        )  # 355: W39_..._Segm.nii
        files.setdefault(subject, {})[kind] = name
    return dict(sorted(files.items()))


def volumes(zf: zipfile.ZipFile, out: Path) -> list[dict]:
    """Pass 1: 2 mm T1 and label counts of every subject (memory-mapped outputs)."""
    files = subject_files(zf)
    grades = {
        r["BraTS_2020_subject_ID"]: r["Grade"]
        for r in csv.DictReader(
            io.TextIOWrapper(zf.open(TRAIN + "name_mapping.csv"), encoding="utf-8-sig")
        )
    }
    subjects = list(files)
    shape = None
    rows = []
    for i, subject in enumerate(subjects):
        t1 = nifti(zf, files[subject]["t1"]).astype(np.float32)
        seg = nifti(zf, files[subject]["seg"])
        if t1.shape != seg.shape:
            raise ValueError(f"{subject}: T1 {t1.shape} vs seg {seg.shape}")
        t1_2mm = normalize_volume(block(t1, "mean"))
        counts = np.stack([block((seg == lab).astype(np.uint8), "sum") for lab in LABELS])
        if shape is None:
            shape = t1_2mm.shape
            vol_t1 = np.lib.format.open_memmap(
                out / "t1_2mm.npy", "w+", np.float16, (len(subjects), *shape)
            )
            vol_seg = np.lib.format.open_memmap(
                out / "seg_2mm.npy", "w+", np.uint8, (len(subjects), 3, *shape)
            )
        if t1_2mm.shape != shape:
            raise ValueError(f"{subject}: 2 mm shape {t1_2mm.shape} != {shape}")
        vol_t1[i] = t1_2mm.astype(np.float16)
        vol_seg[i] = counts.astype(np.uint8)
        brain = t1_2mm > BRAIN_THRESHOLD
        rows.append(
            {
                "subject": subject,
                "grade": grades[subject],
                **{
                    f"vol_{n}_mm3": int((seg == lab).sum())
                    for n, lab in zip(("ncr", "ed", "et"), LABELS, strict=True)
                },
                "tumor_mm3": int((seg > 0).sum()),
                "brain_2mm_voxels": int(brain.sum()),
                "brain_mean": round(float(t1_2mm[brain].mean()), 4),
                "tumor_outside_brain_mm3": int(((seg > 0) & (t1 <= 0)).sum()),
            }
        )
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(subjects)} subjects", flush=True)
    vol_t1.flush()
    vol_seg.flush()
    with (out / "subjects.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def grid(t1: np.ndarray, stride: int, min_brain: float) -> dict:
    """Midline, cube starts and kept positions from the population-mean brain mask."""
    mean = np.zeros(t1.shape[1:], np.float64)
    for v in t1:
        mean += np.asarray(v, np.float32) > BRAIN_THRESHOLD
    return grid_from_mask(mean / len(t1), stride, min_brain)


def grid_from_mask(mean: np.ndarray, stride: int, min_brain: float) -> dict:
    """``grid`` from an already averaged brain mask (fraction of subjects per voxel)."""
    present = np.argwhere(mean > 0.5)
    low, high = present.min(axis=0), present.max(axis=0)
    # Mirror plane: x -> K - x, K = 2 * center of mass of the mean mask (left-right axis).
    k = round(2 * float(np.argwhere(mean > 0.5)[:, 0].mean()))
    x0 = (k + 1) // 2 - SIZE  # left cube [x0, x0 + 32) ends at the midline

    def starts(a: int) -> list[int]:
        s = list(range(int(low[a]), int(high[a]) - SIZE + 2, stride))
        if s[-1] != int(high[a]) - SIZE + 1:
            s.append(int(high[a]) - SIZE + 1)
        return s

    kept = []
    for y in starts(1):
        for z in starts(2):
            left = mean[x0 : x0 + SIZE, y : y + SIZE, z : z + SIZE]
            right = mean[k - x0 - SIZE + 1 : k - x0 + 1, y : y + SIZE, z : z + SIZE]
            fraction = (left.mean() + right.mean()) / 2
            if fraction >= min_brain:
                kept.append(
                    {"y": y, "z": z, "brain_fraction_population": round(float(fraction), 3)}
                )
    return {
        "mirror_k": k,
        "x_start_left": x0,
        "x_start_right": k - x0 - SIZE + 1,
        "brain_box_2mm": [low.tolist(), high.tolist()],
        "stride": stride,
        "min_brain": min_brain,
        "positions": kept,
    }


def pair(volume: np.ndarray, g: dict, y: int, z: int) -> np.ndarray:
    """``(..., 2, 32, 32, 32)``: [left cube, right cube flipped left-right] of a (..., X, Y, Z) array."""
    xl, xr = g["x_start_left"], g["x_start_right"]
    left = volume[..., xl : xl + SIZE, y : y + SIZE, z : z + SIZE]
    right = volume[..., xr : xr + SIZE, y : y + SIZE, z : z + SIZE][..., ::-1, :, :]
    return np.stack([left, right], axis=-4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--zip", type=Path, default=REPO / "data/brats2020/brats20.zip")
    parser.add_argument("--out", type=Path, default=REPO / "data/brats2020")
    parser.add_argument("--cache", type=Path, default=REPO / "data/roi3d/brats_grid_s32")
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--min-brain", type=float, default=0.3)
    parser.add_argument(
        "--skip-volumes", action="store_true", help="reuse t1_2mm.npy / seg_2mm.npy"
    )
    args = parser.parse_args()
    started = time.time()
    if args.skip_volumes:
        with (args.out / "subjects.csv").open(encoding="utf-8") as stream:
            subjects = list(csv.DictReader(stream))
    else:
        with zipfile.ZipFile(args.zip) as zf:
            subjects = volumes(zf, args.out)
        print(f"volumes: {len(subjects)} subjects in {time.time() - started:.0f} s", flush=True)
    t1 = np.load(args.out / "t1_2mm.npy", mmap_mode="r")
    seg = np.load(args.out / "seg_2mm.npy", mmap_mode="r")
    g = grid(t1, args.stride, args.min_brain)
    n = len(subjects) * len(g["positions"])
    cubes = np.lib.format.open_memmap(
        args.cache.with_suffix(".npy"), "w+", np.float16, (n, 2, SIZE, SIZE, SIZE)
    )
    keys, rows = [], []
    for i, s in enumerate(subjects):
        vol, lab = np.asarray(t1[i], np.float32), np.asarray(seg[i])
        for p in g["positions"]:
            j = len(keys)
            cubes[j] = pair(vol, g, p["y"], p["z"]).astype(np.float16)
            counts = (
                pair(lab, g, p["y"], p["z"]).reshape(3, 2, -1).sum(axis=-1)
            )  # label x side, mm^3
            brain = (cubes[j].astype(np.float32) > BRAIN_THRESHOLD).mean()
            key = f"{s['subject']}@y{p['y']}z{p['z']}"
            keys.append(key)
            rows.append(
                {
                    "key": key,
                    "subject": s["subject"],
                    "grade": s["grade"],
                    "y": p["y"],
                    "z": p["z"],
                    "brain_fraction": round(float(brain), 3),
                    "mean_intensity": round(float(cubes[j].astype(np.float32).mean()), 4),
                    **{
                        f"{n_}_{side}_mm3": int(counts[li, si])
                        for li, n_ in enumerate(("ncr", "ed", "et"))
                        for si, side in enumerate(("left", "right"))
                    },
                    "tumor_mm3": int(counts.sum()),
                }
            )
    cubes.flush()
    with (args.out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "size": SIZE,
        "extract": SIZE,
        "sessions": n,
        "subjects": len(subjects),
        "source": "BraTS 2020 training (Kaggle awsaf49/brats20-dataset-training-validation), T1",
        "spacing_mm": 2,
        "volume_shape_2mm": list(t1.shape[1:]),
        **g,
        "channels": [
            "left hemisphere cube ending at the midline",
            "mirror-image right hemisphere cube, flipped left-right",
        ],
        "idx": keys,
    }
    args.cache.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    tumor = sum(r["tumor_mm3"] >= 2000 for r in rows)
    clean = sum(r["tumor_mm3"] == 0 for r in rows)
    print(
        f"grid: {len(g['positions'])} positions (mirror K {g['mirror_k']}, x {g['x_start_left']}/"
        f"{g['x_start_right']}), {n} pairs: {tumor} with >= 2 cm3 of tumor, {clean} without; "
        f"{time.time() - started:.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
