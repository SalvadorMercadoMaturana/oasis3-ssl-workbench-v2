#!/usr/bin/env python
"""Job lines for cloud/queue_runner.py: fine-tuning, no-ImageNet baselines, label budgets (2026-12-03).

    python scripts/3_train/jobs_finetune.py > jobs.txt            # every group below
    python scripts/3_train/jobs_finetune.py --groups S F R         # some groups only

All on split_simple40 like the poster's SSL models (P_rot, P_byol, P_vicreg, A_geoph: ConvNeXt-T
3D, ``geo_photo``, 100 epochs, seeds 1-3) and the supervised baseline ``P_sup``
(train_supervised.py, lr 1e-4 / head 1e-3, ``--select last``, 100 epochs, split_simple40L for
the representative CV). Only the starting weights or the labels change:

- ``S``: the four SSL methods from **random weights** (``model.backbone.pretrained=false``),
  each method's own line otherwise identical -> ``S_rot``, ``S_byol``, ``S_vicreg``, ``S_dino``.
- ``F``: **fine-tuning** of the ImageNet-start SSL encoders: ``P_sup``'s line plus
  ``--init-encoder`` (the exported ``encoder.pt`` of P_rot/P_byol/P_vicreg/A_geoph, seed k
  from seed k) -> ``F_rot``, ``F_byol``, ``F_vicreg``, ``F_dino``.
- ``R``: the supervised baseline from random weights -> ``R_sup``.
- ``G``: fine-tuning of the random-start SSL encoders (``S_*``, waits for them) -> ``G_*``.
- ``B``: **label budgets**: 10, 20, 30, 50 and 100 % of the 240 labeled train+val subjects
  (``protocol_v2.label_subset``, draw = seed), one model per fraction, at least 300 steps,
  scored on the test, for every start: ImageNet (``B_sup``), each ImageNet SSL (``B_frot``...),
  random (``B_rsup``) and each random-start SSL (``B_grot``...).

The frozen-probe side of the label budgets runs on CPU
(scripts/4_evaluate/label_budget_probes.py). Encoders to fine-tune are read from
``--init-root`` (the local P_*/A_geoph encoders uploaded as ``<root>/<tag>/encoder.pt``) and
``--out`` (the S_* runs of this queue).
"""

from __future__ import annotations

import argparse

CACHE = "data/roi3d40/hippo_s32.npy"
SSL_MANIFEST = "campaign_ssl3d_runpod/split_simple40/manifest.csv"
SUP_MANIFEST = "campaign_ssl3d_runpod/split_simple40L/manifest.csv"
SCRATCH = "--set model.backbone.pretrained=false"
# key: (train.py model, variant, batch size, tag prefix of the ImageNet-start SSL runs)
METHODS = {
    "rot": ("pretext", "rot24_h2048", 16, "P_rot"),
    "byol": ("byol", "wide_dproj0.1", 16, "P_byol"),
    "vicreg": ("vicreg", "campaign_augval", 16, "P_vicreg"),
    "dino": ("dinov2", "b64_k256", 64, "A_geoph"),
}
FRACTIONS = "0.1 0.2 0.3 0.5 1.0"


def ssl_line(method: str, seed: int, out: str) -> str:
    model, variant, batch, _ = METHODS[method]
    return (
        f"S_{method}_s{seed} --model {model} --variant {variant} --backbone convnext_tiny "
        f"--batch-size {batch} --seed {seed} --tag S_{method}_s{seed} --epochs 100 "
        f"--probe-every 50 --workers 2 --export-encoder --aug-recipe geo_photo --roi 32 "
        f"--out-root {out} --no-checkpoints --oom-retries 0 --save-embeddings "
        f"--set ++data.probe_primary_only=true --set data.cache_path={CACHE} "
        f"--set data.manifest_path={SSL_MANIFEST} {SCRATCH}"
    )


def sup_line(name: str, seed: int, out: str, extra: str = "") -> str:
    return (
        f"{name} script:scripts/3_train/train_supervised.py --model vicreg --aug-recipe geo_photo "
        f"--backbone convnext_tiny --roi 32 --workers 2 --out-root {out} "
        f"--set data.cache_path={CACHE} --set data.manifest_path={SUP_MANIFEST} "
        f"--epochs 100 --select last --lr 1e-4 --head-lr 1e-3 --seed {seed} --tag {name} {extra}"
    ).rstrip()


def init_imagenet_ssl(method: str, seed: int, init_root: str) -> str:
    return f"--init-encoder {init_root}/{METHODS[method][3]}_s{seed}/encoder.pt"


def init_scratch_ssl(method: str, seed: int, out: str) -> str:
    """Return the S_* run directory option: train_supervised.py waits for its encoder.pt."""
    return f"--init-encoder {out}/S_{method}_s{seed} --init-wait 21600 {SCRATCH}"


def lines(args: argparse.Namespace) -> list[str]:
    seeds, out, root = args.seeds, args.out, args.init_root
    budget = f"--label-fractions {FRACTIONS} --min-steps 300"
    groups: dict[str, list[str]] = {
        "S": [
            ssl_line(m, s, out)
            for m in ("dino", *[k for k in METHODS if k != "dino"])
            for s in seeds
        ],
        "F": [
            sup_line(f"F_{m}_s{s}", s, out, f"--export-encoder {init_imagenet_ssl(m, s, root)}")
            for m in METHODS
            for s in seeds
        ],
        "R": [sup_line(f"R_sup_s{s}", s, out, f"--export-encoder {SCRATCH}") for s in seeds],
        "B": [sup_line(f"B_sup_s{s}", s, out, budget) for s in seeds]
        + [
            sup_line(f"B_f{m}_s{s}", s, out, f"{budget} {init_imagenet_ssl(m, s, root)}")
            for m in METHODS
            for s in seeds
        ],
        "G": [
            sup_line(f"G_{m}_s{s}", s, out, f"--export-encoder {init_scratch_ssl(m, s, out)}")
            for m in METHODS
            for s in seeds
        ],
        "BR": [sup_line(f"B_rsup_s{s}", s, out, f"{budget} {SCRATCH}") for s in seeds]
        + [
            sup_line(f"B_g{m}_s{s}", s, out, f"{budget} {init_scratch_ssl(m, s, out)}")
            for m in METHODS
            for s in seeds
        ],
    }
    return [line for g in args.groups for line in groups[g]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--groups",
        nargs="+",
        default=["S", "F", "R", "B", "G", "BR"],
        choices=["S", "F", "R", "B", "G", "BR"],
        help="in queue order; G and BR wait for the S encoders",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--out", default="/root/runs")
    ap.add_argument("--init-root", default="/root/init")
    args = ap.parse_args()
    print("\n".join(lines(args)))


if __name__ == "__main__":
    main()
