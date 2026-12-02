"""Whole-brain ROI cache in the hippocampal-cube format: one cube per hemisphere.

Each session of data/roi3d/hippo_s32.json (same sessions and order) is read from the LMDB and
normalized like the cubes (normalize_volume: robust [0, 1]). The union tissue box of the
brain2d cache (x 10..86, y 10..106, z 0..84 on the 97x115x97 MNI 2 mm grid) is split at the
midline (x 48 | 49): channel 0 = left hemisphere x 10..48, channel 1 = right hemisphere
x 49..87 mirrored left-right (lateral -> medial in both), as the hippocampal pair. Each
hemisphere box (39 x 97 x 85 voxels) is smoothed along the downsampled axes and resampled to
SIZE^3 (about 1.6 x 4.0 x 3.5 mm for SIZE 48), centred in an extract of round(1.2 * SIZE)
filled with 0 (background), so ROIEval3D's central crop is the whole hemisphere.

    python scripts/1_data/build_hemibrain_cache.py data/roi3d/hemibrain_s48.npy 48

Registered as ``--roi hemibrain48`` in t5_ssl.recipes.ROIS (2026-11-24). The optional third
argument builds only the first N sessions (smoke test).
"""

import json
import pickle
import sys
import time
from pathlib import Path

import lmdb
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from t5_ssl.data.normalization import normalize_volume  # noqa: E402

out_path, size = Path(sys.argv[1]), int(sys.argv[2])
extract = round(1.2 * size)
margin = (extract - size) // 2
X0, MID, X1, Y0, Y1, Z0, Z1 = 10, 49, 88, 10, 107, 0, 85
meta_in = json.loads((ROOT / "data/roi3d/hippo_s32.json").read_text(encoding="utf-8"))
idx = meta_in["idx"][: int(sys.argv[3])] if len(sys.argv) > 3 else meta_in["idx"]
shape = (MID - X0, Y1 - Y0, Z1 - Z0)
zoom = [size / s for s in shape]
sigma = [0.4 / z if z < 1 else 0.0 for z in zoom]
cubes = np.lib.format.open_memmap(
    out_path, mode="w+", dtype=np.float16, shape=(len(idx), 2, extract, extract, extract)
)
env = lmdb.open(
    str(ROOT / "data/dementia/mni-dataset.lmdb"), readonly=True, lock=False, readahead=False
)
t0 = time.time()
with env.begin() as txn:
    for i, key in enumerate(idx):
        vol = normalize_volume(np.asarray(pickle.loads(txn.get(key.encode("ascii")))["image"]))
        halves = (vol[X0:MID, Y0:Y1, Z0:Z1], vol[X1 - 1 : MID - 1 : -1, Y0:Y1, Z0:Z1])
        for c, h in enumerate(halves):
            h = ndimage.gaussian_filter(h, sigma) if any(sigma) else h
            r = ndimage.zoom(h, zoom, order=1, prefilter=False)[:size, :size, :size]
            block = np.zeros((extract,) * 3, np.float32)
            block[
                margin : margin + r.shape[0],
                margin : margin + r.shape[1],
                margin : margin + r.shape[2],
            ] = r
            cubes[i, c] = np.clip(block, 0, 1)
        if i % 250 == 0:
            print(i, f"{time.time() - t0:.0f}s", flush=True)
cubes.flush()
meta = {
    "size": size,
    "extract": extract,
    "sessions": len(idx),
    "idx": idx,
    "kind": "hemibrain",
    "source_box_xyz": [[X0, Y0, Z0], [X1, Y1, Z1]],
    "midline": [MID - 1, MID],
    "hemisphere_shape_2mm": list(shape),
    "voxel_mm": [round(2 / z, 2) for z in zoom],
    "channels": ["left hemisphere", "right hemisphere mirrored left-right"],
    "normalization": "normalize_volume (robust 1-99 percentile of nonzero voxels -> [0, 1])",
}
out_path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
print("saved", out_path, cubes.shape, f"{time.time() - t0:.0f}s")
