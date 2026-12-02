#!/usr/bin/env python
"""Few-label fine-tuning (LP-FT) from a run's exported encoder, scored on the OASIS3 test.

    python scripts/4_evaluate/low_label_finetune.py --run RUN_DIR --fold K --out OUT.json \
        [--manifest campaign_ssl3d_runpod/split_qc/fold<K>/manifest.csv] [--wait 7200] \
        [--bn-from-pretrained]

The clinical scenario: a site labels only ``n`` AD and ``n`` HC subjects. For every budget
``n`` (0 = the whole labeled pool) and draw, the labeled subjects are drawn from the fold's
probe pool (train + val, the ``cv`` rows of ``embeddings.npz``) with the seed rule of the
frozen-probe analysis (``default_rng(100_000 * fold + 1000 * n + draw)``), so both read the
same subjects. Then, for each encoder learning rate in ``--lrs``:

1. LP: the protocol-v2 probe (standardization + logistic regression, C by inner log-loss)
   on the frozen features.
2. FT: encoder + that probe as a linear head, trained end to end with balanced BCE
   (AdamW, head at 10x the encoder lr, cosine decay, ``min(300, max(50, 20 epochs))``
   steps, batch 16, no augmentation, no validation: a fixed recipe set before any result).
   BatchNorm stays in eval mode with the encoder's own statistics (re-estimating them on
   our cubes alone costs MedicalNet 0.04 AUROC, see campaign_ssl3d_runpod/medicalnet/dinov2_bn).

Scores: AUROC on the fold's representative test, its age-matched subset and the
age-conditional AUROC (AD-HC pairs <= 3 years apart). The frozen features are recomputed
and checked against ``embeddings.npz`` before anything is trained.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from t5_ssl.evaluation import protocol_v2 as pp  # noqa: E402


def cubes_for(cache: Path, keys: list[str], roi: int):
    """Central ``roi`` cubes (unaugmented probe input) of the sessions ``keys``, float32."""
    import torch

    from t5_ssl.data.views3d import ROIEval3D

    order = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))["idx"]
    row = {k: i for i, k in enumerate(order)}
    array = np.load(cache, mmap_mode="r")
    clean = ROIEval3D(roi)
    return torch.stack(
        [clean(torch.from_numpy(np.asarray(array[row[k]], dtype=np.float32))) for k in keys]
    )


def embed(encoder, x, device, chunk: int = 64) -> np.ndarray:
    import torch

    encoder.eval()
    out = []
    with torch.inference_mode():
        for s in range(0, len(x), chunk):
            out.append(encoder(x[s : s + chunk].to(device)).float().cpu().numpy())
    return np.concatenate(out)


def scores(encoder, head, mu, sd, x, device) -> np.ndarray:
    import torch

    encoder.eval()
    out = []
    with torch.inference_mode():
        for s in range(0, len(x), 64):
            z = (encoder(x[s : s + 64].to(device)).float() - mu) / sd
            out.append(head(z).squeeze(1).float().cpu().numpy())
    return np.concatenate(out)


def fine_tune(base, probe, x_lab, y_lab, lr: float, device, seed: int, batch: int = 16):
    """LP-FT: the logistic probe becomes the head; encoder BN in eval mode throughout."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    encoder = copy.deepcopy(base).to(device)
    scaler, lr_model = probe[0], probe[-1]
    mu = torch.tensor(scaler.mean_, dtype=torch.float32, device=device)
    sd = torch.tensor(scaler.scale_, dtype=torch.float32, device=device)
    head = nn.Linear(len(scaler.mean_), 1).to(device)
    with torch.no_grad():
        head.weight.copy_(torch.tensor(lr_model.coef_, dtype=torch.float32))
        head.bias.copy_(torch.tensor(lr_model.intercept_, dtype=torch.float32))
    for p in encoder.parameters():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(encoder.parameters()), "lr": lr},
            {"params": list(head.parameters()), "lr": 10 * lr},
        ],
        weight_decay=0.01,
    )
    n = len(y_lab)
    b = min(batch, n)
    steps = min(300, max(50, 20 * math.ceil(n / b)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda t: 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps))
    )
    pos_weight = torch.tensor(
        [(y_lab == 0).sum() / max(1, (y_lab == 1).sum())], dtype=torch.float32, device=device
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    y_t = torch.tensor(y_lab, dtype=torch.float32)
    order: list[int] = []
    for _ in range(steps):
        encoder.eval()  # BatchNorm keeps the encoder's statistics (no dropout in these CNNs)
        if len(order) < b:
            order += list(rng.permutation(n))
        idx, order = order[:b], order[b:]
        xb, yb = x_lab[idx].to(device), y_t[idx].to(device)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            z = (encoder(xb).float() - mu) / sd
            loss = loss_fn(head(z).squeeze(1).float(), yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        sched.step()
    return encoder, head, mu, sd, steps, float(loss.detach())


def metrics(y: np.ndarray, s: np.ndarray, age: np.ndarray, matched: np.ndarray) -> dict:
    return {
        "auc": pp.auc(y, s),
        "auc_age": pp.auc_age(y, s, age),
        "auc_matched": pp.auc(y[matched], s[matched]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--run", type=Path, required=True, help="run dir with encoder.pt + embeddings.npz"
    )
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budgets", type=int, nargs="+", default=[5, 10, 20, 40, 80, 0])
    ap.add_argument("--draws", type=int, nargs="+", default=[10, 10, 10, 5, 5, 1])
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 1e-4])
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait for encoder.pt")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N fits only")
    ap.add_argument(
        "--bn-from-pretrained",
        action="store_true",
        help="BatchNorm buffers from the pretrained backbone (fp16 exports before 2026-11-27, frozen-BN runs only)",
    )
    args = ap.parse_args()
    assert len(args.budgets) == len(args.draws)
    import torch
    from reeval_deploy import load_encoder

    deadline = time.time() + args.wait
    while not (args.run / "encoder.pt").is_file() or not (args.run / "embeddings.npz").is_file():
        if time.time() > deadline:
            raise FileNotFoundError(f"{args.run}/encoder.pt")
        time.sleep(30)
    time.sleep(5)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base, cfg = load_encoder(args.run / "encoder.pt", args.bn_from_pretrained)
    base = base.float().to(device)
    manifest = (
        args.manifest or ROOT / f"campaign_ssl3d_runpod/split_qc/fold{args.fold}/manifest.csv"
    )
    with manifest.open(encoding="utf-8") as stream:
        prim = {r["subject"]: r["idx"] for r in csv.DictReader(stream) if r["primary"] == "1"}
    e = np.load(args.run / "embeddings.npz", allow_pickle=True)
    roi = int(cfg.data.roi_size)
    cache = ROOT / cfg.data.cache_path
    sets = {}
    for part in ("cv", "test"):
        subjects = [str(s) for s in e[f"{part}_subjects"]]
        x = cubes_for(cache, [prim[s] for s in subjects], roi)
        sets[part] = {
            "subjects": subjects,
            "y": np.asarray(e[f"{part}_y"]).astype(int),
            "x": x,
            "f": embed(base, x, device),
        }
        ref = e[f"{part}_x"]
        gap = np.abs(sets[part]["f"] - ref).max() / (np.abs(ref).max() + 1e-8)
        print(
            f"{part}: {len(subjects)} subjects, max rel. gap to embeddings.npz {gap:.2e}",
            flush=True,
        )
        if gap > 2e-2:
            raise RuntimeError(f"{part}: features differ from embeddings.npz ({gap:.3f})")
    ages = pp.session_ages(manifest)
    t = sets["test"]
    t_age = np.array([ages[s] for s in t["subjects"]])
    t_match = pp.age_matched_subset(t["subjects"], t["y"], ages)
    cv_y = sets["cv"]["y"]
    out = {
        "run": str(args.run),
        "fold": args.fold,
        "lrs": args.lrs,
        "test_subjects": t["subjects"],
        "test_y": t["y"].tolist(),
        "test_matched": t_match.tolist(),
        "fits": [],
    }
    fits = 0
    t0 = time.time()
    for n, draws in zip(args.budgets, args.draws, strict=True):
        for d in range(draws):
            if n:
                rng = np.random.default_rng(100_000 * args.fold + 1000 * n + d)
                pick = np.concatenate(
                    [rng.choice(np.flatnonzero(cv_y == c), n, replace=False) for c in (0, 1)]
                )
            else:
                pick = np.arange(len(cv_y))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                probe = pp.make_probe().fit(sets["cv"]["f"][pick], cv_y[pick])
            fit = {"n": n, "draw": d, "C": pp.chosen_c(probe)}
            lp_t = probe.decision_function(t["f"])
            fit["lp"] = {"test": metrics(t["y"], lp_t, t_age, t_match), "test_s": lp_t.tolist()}
            for lr in args.lrs:
                enc, head, mu, sd, steps, last = fine_tune(
                    base, probe, sets["cv"]["x"][pick], cv_y[pick], lr, device, seed=1000 * n + d
                )
                ft_t = scores(enc, head, mu, sd, t["x"], device)
                fit[f"ft_{lr:g}"] = {
                    "test": metrics(t["y"], ft_t, t_age, t_match),
                    "steps": steps,
                    "last_loss": last,
                    "test_s": ft_t.tolist(),
                }
                del enc, head
            out["fits"].append(fit)
            fits += 1
            row = " ".join(
                f"{k}: matched {v['test']['auc_matched']:.3f} rep {v['test']['auc']:.3f}"
                for k, v in fit.items()
                if isinstance(v, dict)
            )
            print(f"n={n} d={d} ({time.time() - t0:.0f}s) {row}", flush=True)
            if args.limit and fits >= args.limit:
                break
        if args.limit and fits >= args.limit:
            break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out), encoding="utf-8")
    print(f"wrote {args.out} ({fits} draws, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
