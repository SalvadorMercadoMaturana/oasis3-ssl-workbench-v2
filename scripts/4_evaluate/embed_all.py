#!/usr/bin/env python
"""Embed every session of a cube cache with frozen encoders (CPU is enough: ~1 min each).

    python scripts/4_evaluate/embed_all.py --out DIR NAME=SPEC [NAME=SPEC ...]

``SPEC`` is one of:

- a run directory (or its ``encoder.pt``) exported by ``train.py --export-encoder`` or
  ``scripts/3_train/train_supervised.py --export-encoder``;
- ``init:<run dir>`` of a ``train.py --init-only`` run: the pretrained encoder SSL starts
  from ("sin SSL"), rebuilt from the run's overrides;
- ``random:<run dir>``: the same architecture with random weights (``--random-seed``), the
  control for what the probe reads from an encoder that learned nothing.

The default cache ``data/roi3d/hippo_s32.npy`` holds every OASIS-3 session plus the
external cohorts (ADNI, BRAINLAT, LIFESPAN; ``study_name`` in data/dementia/mni-dataset.csv),
cut like the training caches (``data/roi3d40`` is a subset of it); ``--cache`` takes any
cache of the same format, e.g. ``data/roi3d/brats_grid_s32.npy`` (BraTS cube pairs from
``scripts/1_data/build_brats_cache.py``). Each session goes
through the probe's clean central cube (``ROIEval3D``). ``DIR/NAME.npz`` holds ``x``
(sessions x features, float32) and ``idx`` (cache keys); a supervised export also gets
``logit`` (its linear head) and ``p`` (its Platt calibration), so it scores other cohorts
end to end. When the run has training-time embeddings (``embeddings.npz``), the primary
sessions of its CV and test subjects are compared with them (minimum cosine).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "scripts/4_evaluate", REPO / "src", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def run_dir(path: str) -> Path:
    p = (REPO / path) if not Path(path).is_absolute() else Path(path)
    if p.name == "encoder.pt":
        return p.parent
    found = [r.parent for r in p.glob("**/result.json")]
    if len(found) != 1:
        raise ValueError(f"{p}: expected one run (result.json), found {len(found)}")
    return found[0]


def build(spec: str, random_seed: int):
    """(encoder, cfg, run dir, extras) for a SPEC."""
    import torch
    import train as entry
    from reeval_deploy import load_encoder

    from t5_ssl.train import build_backbone

    kind, _, rest = (
        spec.partition(":") if spec.startswith(("init:", "random:")) else ("", "", spec)
    )
    exp = run_dir(rest)
    if not kind:
        encoder, cfg = load_encoder(exp / "encoder.pt")
        saved = torch.load(exp / "encoder.pt", map_location="cpu", weights_only=False)
        return encoder, cfg, exp, {k: saved[k] for k in ("head", "calibration") if k in saved}
    result = json.loads((exp / "result.json").read_text(encoding="utf-8"))
    cfg = entry.compose(
        [o for o in result["overrides"] if not o.startswith(("++log_root", "++run_name"))]
    )
    if kind == "random":
        cfg.model.backbone.pretrained = False
        torch.manual_seed(random_seed)
    return build_backbone(cfg).eval(), cfg, exp, {}


def embed(encoder, cubes, roi: int, batch: int = 64) -> np.ndarray:
    import torch

    from t5_ssl.data.views3d import ROIEval3D

    clean = ROIEval3D(roi)
    out = []
    with torch.inference_mode():
        for start in range(0, len(cubes), batch):
            x = torch.stack(
                [
                    clean(torch.from_numpy(np.asarray(c, np.float32)))
                    for c in cubes[start : start + batch]
                ]
            )
            out.append(encoder(x).float().numpy())
    return np.concatenate(out)


def check(exp: Path, cfg, x: np.ndarray, row: dict[str, int]) -> str:
    """Minimum cosine against the run's training-time embeddings of its primary sessions."""
    path = exp / "embeddings.npz"
    if not path.is_file():
        return "no training-time embeddings"
    manifest = REPO / cfg.data.manifest_path
    with manifest.open(encoding="utf-8") as stream:
        primary = {r["subject"]: r["idx"] for r in csv.DictReader(stream) if r["primary"] == "1"}
    if any(idx not in row for idx in primary.values()):
        return "the cache does not hold the run's sessions (another dataset): no check"
    z = np.load(path, allow_pickle=True)
    parts = []
    for split in ("cv", "test"):
        ref = z[f"{split}_x"]
        ours = x[[row[primary[str(s)]] for s in z[f"{split}_subjects"]]]
        cos = np.sum(ours * ref, 1) / (np.linalg.norm(ours, axis=1) * np.linalg.norm(ref, axis=1))
        parts.append(f"{split} min cosine {cos.min():.5f}")
    return ", ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=REPO / "data/roi3d/hippo_s32.npy")
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("specs", nargs="+", metavar="NAME=SPEC")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    keys = json.loads(args.cache.with_suffix(".json").read_text(encoding="utf-8"))["idx"]
    row = {k: i for i, k in enumerate(keys)}
    cubes = np.load(args.cache, mmap_mode="r")
    for item in args.specs:
        name, spec = item.split("=", 1)
        target = args.out / f"{name}.npz"
        if target.is_file() and not args.overwrite:
            print(f"{name}: exists, skipped", flush=True)
            continue
        started = time.time()
        encoder, cfg, exp, extras = build(spec, args.random_seed)
        x = embed(encoder, cubes, int(cfg.data.roi_size))
        doc = {
            "x": x.astype(np.float32),
            "idx": np.array(keys),
            "meta": json.dumps({"spec": spec, "run": exp.relative_to(REPO).as_posix()}),
        }
        note = ""
        if "head" in extras:
            w, b = extras["head"]["weight"].numpy()[0], float(extras["head"]["bias"].numpy()[0])
            logit = x @ w + b
            c = extras["calibration"]
            doc["logit"] = logit.astype(np.float32)
            doc["p"] = (1 / (1 + np.exp(-(c["a"] * (logit - c["mu"]) / c["sd"] + c["b"])))).astype(
                np.float32
            )
            note = " + supervised head"
        np.savez_compressed(target, **doc)
        print(
            f"{name}: {x.shape}{note} in {time.time() - started:.0f} s; {check(exp, cfg, x, row)}",
            flush=True,
        )
        del encoder


if __name__ == "__main__":
    main()
