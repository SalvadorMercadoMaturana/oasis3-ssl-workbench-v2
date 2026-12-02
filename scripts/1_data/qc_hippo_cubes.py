"""QC of the hippocampal cubes: does every session's cube actually show its hippocampus?

The cubes of ``data/roi3d/hippo_s32`` sit at fixed positions of the 2 mm MNI grid (the
population-mean hippocampal centroid). A session whose registration failed or whose head is
shifted would put something else in the cube. For every session of the given manifests this
reads the LMDB volume and checks, per hemisphere:

- with the session's own FreeSurfer aseg (``roi``, labels 17 / 53, same grid): the fraction of
  hippocampal voxels inside the evaluated (central 32^3) cube, inside the cached 38^3 extract,
  and the offset of the hippocampal centroid from the cube centre (mm);
- without labels too: the Pearson correlation of the evaluated cube with the population median
  cube of the cache, and of the whole brain with the median brain (a failed registration has a
  low whole-brain correlation, e.g. session 002570, 0.25);
- that the cached cube equals the crop of the LMDB volume (what the training reads is what the
  QC looked at).

Flags (fixed before looking at the result): hippocampus inside the evaluated cube < 90 %,
centroid offset > 8 mm, cube correlation < 0.5 or robust z < -5, brain correlation < 0.7, or a
cache mismatch. Flagged sessions get a PNG with the three central slices of each cube.

    python scripts/1_data/qc_hippo_cubes.py OUT_DIR MANIFEST [MANIFEST ...]

Writes OUT_DIR/qc_sessions.csv (one row per session), OUT_DIR/summary.json and
OUT_DIR/flagged/<idx>.png. numpy + lmdb + matplotlib only.
"""

import csv
import json
import pickle
import sys
from pathlib import Path

import lmdb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from t5_ssl.data.normalization import normalize_volume  # noqa: E402

CACHE = ROOT / "data/roi3d/hippo_s32"
LMDB = ROOT / "data/dementia/mni-dataset.lmdb"
LABELS = {"left": 17, "right": 53}
VOXEL_MM = 2.0
FLAGS = {
    "inside_min": 0.90,
    "offset_max_mm": 8.0,
    "cube_corr_min": 0.5,
    "cube_z_min": -5.0,
    "brain_corr_min": 0.7,
}


def corr(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    return float(a @ b / max(np.sqrt((a @ a) * (b @ b)), 1e-12))


def robust_z(values):
    values = np.asarray(values, dtype=float)
    med = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - med)) * 1.4826
    return (values - med) / max(mad, 1e-9)


def main() -> None:
    out = Path(sys.argv[1])
    manifests = [Path(m) for m in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(CACHE.with_suffix(".json").read_text(encoding="utf-8"))
    cubes = np.load(CACHE.with_suffix(".npy"), mmap_mode="r")
    row_of = {k: i for i, k in enumerate(meta["idx"])}
    size, extract = meta["size"], meta["extract"]
    margin = (extract - size) // 2
    starts = meta["cube_starts"]

    sessions: dict[str, dict] = {}
    for m in manifests:
        with m.open(encoding="utf-8") as stream:
            for r in csv.DictReader(stream):
                s = sessions.setdefault(
                    r["idx"],
                    {
                        "idx": r["idx"],
                        "session": r["session"],
                        "subject": r["subject"],
                        "group": r["group"],
                        "uses": set(),
                    },
                )
                s["uses"].add(f"{m.parent.name}:{r['split']}")
    missing = [k for k in sessions if k not in row_of]
    if missing:
        raise SystemExit(f"{len(missing)} manifest sessions are not in the cache: {missing[:5]}")
    keys = sorted(sessions, key=lambda k: row_of[k])
    print(f"{len(keys)} sessions from {len(manifests)} manifests", flush=True)

    # Population median cube per channel (evaluated core) from the cache itself.
    core = (
        slice(None),
        slice(None),
        slice(margin, margin + size),
        slice(margin, margin + size),
        slice(margin, margin + size),
    )
    sample = np.asarray(cubes[[row_of[k] for k in keys]][core], dtype=np.float32)
    median_cube = np.median(sample, axis=0)

    env = lmdb.open(str(LMDB), readonly=True, lock=False, readahead=False)
    brain_sum = None
    rows = []
    with env.begin() as txn:
        for n, k in enumerate(keys):
            payload = pickle.loads(txn.get(k.encode("ascii")))
            if payload["original_code"] != sessions[k]["session"]:
                raise SystemExit(f"LMDB/manifest mismatch at {k}")
            volume = normalize_volume(payload["image"])
            brain_sum = volume.copy() if brain_sum is None else brain_sum + volume
            cached = np.asarray(cubes[row_of[k]], dtype=np.float32)
            rec = {
                **{f: sessions[k][f] for f in ("idx", "session", "subject", "group")},
                "uses": " ".join(sorted(sessions[k]["uses"])),
                "has_roi": bool(payload.get("has_roi") and "roi" in payload),
            }
            mismatch = 0.0
            for ch, side in enumerate(("left", "right")):
                a, b, c = starts[side]
                crop = volume[a : a + extract, b : b + extract, c : c + extract]
                if side == "right":
                    crop = np.flip(crop, axis=0)
                mismatch = max(mismatch, float(np.abs(crop - cached[ch]).max()))
                rec[f"{side}_cube_corr"] = corr(cached[ch][core[2:]], median_cube[ch])
                if rec["has_roi"]:
                    hip = np.argwhere(np.asarray(payload["roi"]) == LABELS[side])
                    lo = np.array([a, b, c]) + margin
                    inside = ((hip >= lo) & (hip < lo + size)).all(axis=1)
                    inside_ext = ((hip >= lo - margin) & (hip < lo - margin + extract)).all(axis=1)
                    centre = lo + (size - 1) / 2
                    rec[f"{side}_hippo_voxels"] = len(hip)
                    rec[f"{side}_inside"] = float(inside.mean()) if len(hip) else float("nan")
                    rec[f"{side}_inside_extract"] = (
                        float(inside_ext.mean()) if len(hip) else float("nan")
                    )
                    rec[f"{side}_offset_mm"] = (
                        float(np.linalg.norm(hip.mean(0) - centre)) * VOXEL_MM
                        if len(hip)
                        else float("nan")
                    )
            rec["cache_max_abs_diff"] = mismatch  # float16 cache: ~5e-4 at most
            rows.append(rec)  # brain correlation in a second pass (keeps RAM low)
            if n % 200 == 0:
                print(f"  {n}/{len(keys)}", flush=True)
        mean_brain = brain_sum / len(keys)
        for rec in rows:
            payload = pickle.loads(txn.get(rec["idx"].encode("ascii")))
            rec["brain_corr"] = corr(
                normalize_volume(payload["image"])[::2, ::2, ::2], mean_brain[::2, ::2, ::2]
            )
    recs = rows
    for side in ("left", "right"):
        z = robust_z([r[f"{side}_cube_corr"] for r in recs])
        for r, v in zip(recs, z):
            r[f"{side}_cube_z"] = float(v)

    def reasons(r):
        why = []
        for side in ("left", "right"):
            if r["has_roi"] and r.get(f"{side}_hippo_voxels", 0):
                if r[f"{side}_inside"] < FLAGS["inside_min"]:
                    why.append(f"{side} hippocampus {r[f'{side}_inside']:.0%} inside")
                if r[f"{side}_offset_mm"] > FLAGS["offset_max_mm"]:
                    why.append(f"{side} centroid {r[f'{side}_offset_mm']:.1f} mm off")
            elif r["has_roi"]:
                why.append(f"{side} no hippocampal label")
            if r[f"{side}_cube_corr"] < FLAGS["cube_corr_min"]:
                why.append(f"{side} cube corr {r[f'{side}_cube_corr']:.2f}")
            if r[f"{side}_cube_z"] < FLAGS["cube_z_min"]:
                why.append(f"{side} cube z {r[f'{side}_cube_z']:.1f}")
        if r["brain_corr"] < FLAGS["brain_corr_min"]:
            why.append(f"brain corr {r['brain_corr']:.2f}")
        if r["cache_max_abs_diff"] > 1e-2:
            why.append(f"cache differs from LMDB ({r['cache_max_abs_diff']:.3f})")
        return why

    for r in recs:
        r["flags"] = "; ".join(reasons(r))
    fields = list(dict.fromkeys(f for r in recs for f in r))
    with (out / "qc_sessions.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(recs)

    flagged = [r for r in recs if r["flags"]]
    with_roi = [r for r in recs if r["has_roi"]]

    def q(field, rs=with_roi):
        v = np.array([r[field] for r in rs if field in r and np.isfinite(r[field])])
        return {p: round(float(np.percentile(v, p)), 4) for p in (0, 1, 5, 50, 95, 99, 100)}

    summary = {
        "sessions": len(recs),
        "with_roi": len(with_roi),
        "flags": FLAGS,
        "cache_max_abs_diff": max(r["cache_max_abs_diff"] for r in recs),
        "percentiles": {
            f: q(f)
            for f in (
                "left_inside",
                "right_inside",
                "left_inside_extract",
                "right_inside_extract",
                "left_offset_mm",
                "right_offset_mm",
            )
        }
        | {f: q(f, recs) for f in ("left_cube_corr", "right_cube_corr", "brain_corr")},
        "flagged": [
            {k: r[k] for k in ("idx", "session", "group", "uses", "flags")} for r in flagged
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "flagged"}, indent=1))
    print(f"FLAGGED {len(flagged)} / {len(recs)}")
    for r in flagged:
        print(f"  {r['idx']} {r['session']} {r['group']} [{r['uses']}]: {r['flags']}")

    if flagged:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        (out / "flagged").mkdir(exist_ok=True)
        for r in flagged:
            cube = np.asarray(cubes[row_of[r["idx"]]], dtype=np.float32)
            fig, axes = plt.subplots(3, 3, figsize=(7, 7))
            for row, (img, title) in enumerate(
                [(cube[0], "left"), (cube[1], "right mirrored"), (median_cube[0], "median left")]
            ):
                if img.shape[0] != extract:
                    img = np.pad(img, margin)
                for col in range(3):
                    sl = np.take(img, extract // 2, axis=col)
                    axes[row, col].imshow(sl.T, origin="lower", cmap="gray", vmin=0, vmax=1)
                    axes[row, col].set_title(f"{title} ax{col}", fontsize=7)
                    axes[row, col].axis("off")
            fig.suptitle(f"{r['idx']} {r['session']}\n{r['flags']}", fontsize=7)
            fig.tight_layout()
            fig.savefig(out / "flagged" / f"{r['idx']}.png", dpi=80)
            plt.close(fig)


if __name__ == "__main__":
    main()
