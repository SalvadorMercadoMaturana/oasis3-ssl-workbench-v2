"""``train.py --export-encoder``: fp16 weights, fp32 BatchNorm statistics."""

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train as entry


def test_export_keeps_large_batchnorm_statistics_finite(tmp_path):
    encoder = nn.Sequential(nn.Conv3d(1, 4, 3), nn.BatchNorm3d(4))
    encoder[1].running_var.fill_(1.2e6)  # MedicalNet's first BN: beyond fp16 (65504)
    args = argparse.Namespace(export_encoder=True)
    entry.save_artifacts(tmp_path, args, ["x=1"], None, encoder, "backbone")
    state = torch.load(tmp_path / "encoder.pt", weights_only=False)["state"]
    assert state["1.running_var"].dtype == torch.float32
    assert torch.equal(state["1.running_var"], encoder[1].running_var)
    assert state["0.weight"].dtype == torch.float16
    assert state["1.num_batches_tracked"].dtype == torch.int64
