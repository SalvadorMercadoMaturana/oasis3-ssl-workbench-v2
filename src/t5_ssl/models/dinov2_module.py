"""DINOv2 student/teacher training on global and local MRI views (2D slices or 3D volumes)."""

from __future__ import annotations

import copy
import math
import random
from typing import Any

import torch
from torch import nn

from t5_ssl.losses.dinov2 import DINOv2Loss
from t5_ssl.models.masking import sample_masks
from t5_ssl.models.ssl_module import SSLLightningModule, disable_stochastic_depth


class DINOv2LightningModule(SSLLightningModule):
    """Distill CLS and masked patch tokens from an EMA ViT teacher.

    The student sees the two global views with iBOT block masks (DINOv2 rule:
    ``mask_probability`` of the images masked, ratios in ``mask_ratio_min_max``)
    and the local crops unmasked; the teacher sees the global views unmasked.
    ``projector`` and ``patch_head`` are separate DINO heads (untied, as in
    DINOv2). The prototype layers stay frozen for ``freeze_last_layer_epochs``,
    weight decay skips biases/norms/LayerScale and can follow a cosine schedule
    up to ``weight_decay_end``, and the teacher runs without stochastic depth.
    """

    def __init__(
        self,
        *,
        backbone: nn.Module,
        projector: nn.Module,
        patch_head: nn.Module,
        loss_fn: DINOv2Loss,
        mask_probability: float = 0.5,
        mask_ratio_min_max: tuple[float, float] = (0.1, 0.5),
        min_mask_block: int = 4,
        ema_base: float = 0.992,
        teacher_temp_final: float | None = None,
        teacher_temp_warmup_epochs: int = 30,
        freeze_last_layer_epochs: int = 1,
        weight_decay_end: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(backbone=backbone, projector=projector, loss_fn=loss_fn, **kwargs)
        low, high = (float(v) for v in mask_ratio_min_max)
        if not 0 <= mask_probability <= 1:
            raise ValueError("mask_probability must be in [0, 1].")
        if not 0 < low <= high < 1:
            raise ValueError("mask_ratio_min_max must satisfy 0 < min <= max < 1.")
        if not 0 <= ema_base < 1:
            raise ValueError("ema_base must be in [0, 1).")
        self.patch_head = patch_head
        # set by enable_longitudinal; an instance attribute (a class one would shadow the
        # registered nn.Parameter, which nn.Module only finds after normal lookup fails)
        self.long_tau: nn.Parameter | None = None
        self.teacher_backbone = copy.deepcopy(backbone).requires_grad_(False)
        self.teacher_projector = copy.deepcopy(projector).requires_grad_(False)
        self.teacher_patch_head = copy.deepcopy(patch_head).requires_grad_(False)
        disable_stochastic_depth(self.teacher_backbone)  # the teacher never drops paths
        # CNN backbones have no patch tokens: no iBOT term, CLS (pooled) distillation only.
        self.has_tokens = hasattr(backbone, "forward_tokens")
        self.mask_probability = float(mask_probability)
        self.mask_ratio_min_max = (low, high)
        self.min_mask_block = int(min_mask_block)
        self.ema_base = ema_base
        self.freeze_last_layer_epochs = int(freeze_last_layer_epochs)
        self.weight_decay_end = weight_decay_end
        # Teacher temperature rises linearly from its initial value to
        # `teacher_temp_final` over `teacher_temp_warmup_epochs`, then holds —
        # the DINO/DINOv2 schedule (0.04 -> 0.07).
        self.teacher_temp_start = float(loss_fn.teacher_temp)
        self.teacher_temp_final = (
            float(teacher_temp_final)
            if teacher_temp_final is not None
            else self.teacher_temp_start
        )
        self.teacher_temp_warmup_epochs = max(1, int(teacher_temp_warmup_epochs))

    # Continued pretraining from a strong start (2026-11-27, set by train.py from
    # ``model.backbone_lr_mult`` / ``model.backbone_freeze_epochs``): the student encoder can
    # learn at a fraction of the heads' learning rate, and stay frozen during the first
    # epochs while the randomly initialised heads adapt to it (its gradients are dropped,
    # so AdamW skips it and the EMA teacher stays at the start). The defaults change nothing.
    backbone_lr_mult: float = 1.0
    backbone_freeze_epochs: int = 0
    # Longitudinal self-supervision (LSSL, Zhao et al., MedIA 2021), added 2026-11-27: for
    # two sessions of a subject (data.pair_min_days apart), the change of the student
    # encoder's embedding from the earlier to the later one is aligned with a learned global
    # direction tau: loss = weight * mean(1 - cos(z_later - z_earlier, tau)). Only the scan
    # order is used (no diagnosis, no age). Off unless ``enable_longitudinal`` is called.
    longitudinal_weight: float = 0.0

    def enable_longitudinal(self, weight: float, dim: int) -> None:
        """Turn on the longitudinal term with a fresh direction ``tau`` of size ``dim``."""
        if weight <= 0:
            raise ValueError("longitudinal weight must be positive")
        self.longitudinal_weight = float(weight)
        generator = torch.Generator().manual_seed(0)
        self.long_tau = nn.Parameter(torch.randn(dim, generator=generator) / math.sqrt(dim))

    # ------------------------------------------------------------ optimization
    def trainable_parameters(self) -> list[nn.Parameter]:
        """Optimize student encoder and both heads only (and tau, when longitudinal)."""
        extra = [self.long_tau] if self.long_tau is not None else []
        return super().trainable_parameters() + list(self.patch_head.parameters()) + extra

    def optimizer_param_groups(self) -> list[dict[str, Any]]:
        """As DINO: no weight decay on biases, norms and LayerScale (1-D parameters).

        With ``backbone_lr_mult`` != 1 the student encoder gets its own pair of groups at
        ``lr * backbone_lr_mult`` (the scheduler scales every group by the same factor).
        """
        if self.backbone_lr_mult <= 0:
            raise ValueError("backbone_lr_mult must be positive.")
        params = self.trainable_parameters()
        if self.backbone_lr_mult == 1.0:
            parts: list[tuple[list[nn.Parameter], dict[str, Any]]] = [(params, {})]
        else:
            encoder = {id(p) for p in self.backbone.parameters()}
            parts = [
                ([p for p in params if id(p) not in encoder], {}),
                ([p for p in params if id(p) in encoder], {"lr": self.lr * self.backbone_lr_mult}),
            ]
        groups = []
        for part, extra in parts:
            groups += [
                {
                    "params": [p for p in part if p.ndim > 1],
                    "weight_decay": self.weight_decay,
                    "regularized": True,
                    **extra,
                },
                {"params": [p for p in part if p.ndim <= 1], "weight_decay": 0.0, **extra},
            ]
        return groups

    def on_train_epoch_start(self) -> None:
        """Advance the teacher-temperature warmup before this epoch's batches."""
        progress = min(1.0, self.current_epoch / self.teacher_temp_warmup_epochs)
        self.loss_fn.teacher_temp = (
            self.teacher_temp_start
            + (self.teacher_temp_final - self.teacher_temp_start) * progress
        )
        self.log("train/teacher_temp", self.loss_fn.teacher_temp, on_step=False, on_epoch=True)

    def on_train_batch_start(self, batch: Any, batch_idx: int) -> None:
        """Cosine weight-decay schedule from ``weight_decay`` to ``weight_decay_end``."""
        if self.weight_decay_end is None:
            return
        progress = min(1.0, self.global_step / max(1, self.trainer.estimated_stepping_batches))
        decay = self.weight_decay_end + 0.5 * (self.weight_decay - self.weight_decay_end) * (
            1 + math.cos(math.pi * progress)
        )
        optimizers = self.optimizers(use_pl_optimizer=False)
        for optimizer in optimizers if isinstance(optimizers, list) else [optimizers]:
            for group in optimizer.param_groups:
                if group.get("regularized"):
                    group["weight_decay"] = decay
        self.log("train/weight_decay", decay, on_step=False, on_epoch=True)

    def on_after_backward(self) -> None:
        """Freeze the prototype layers early (as in DINO) and the student encoder at first.

        The prototypes stay frozen for ``freeze_last_layer_epochs``, the student encoder for
        ``backbone_freeze_epochs``.
        """
        if self.current_epoch < self.backbone_freeze_epochs:
            for parameter in self.backbone.parameters():
                parameter.grad = None
        if self.current_epoch >= self.freeze_last_layer_epochs:
            return
        for head in (self.projector, self.patch_head):
            for parameter in getattr(head, "last_layer_parameters", list)():
                parameter.grad = None

    # ------------------------------------------------------------ objective
    def _masks(
        self,
        batch_size: int,
        grid: tuple[int, ...],
        stage: str,
        batch_idx: int,
        view: int,
        device: torch.device,
    ) -> torch.Tensor:
        if stage == "train":
            rng = random.Random(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        else:  # the same validation masks every epoch
            rng = random.Random(10_007 * batch_idx + view)
        masks = sample_masks(
            batch_size,
            grid,
            self.mask_probability,
            self.mask_ratio_min_max,
            rng,
            min_block=self.min_mask_block,
        )
        return masks.to(device)

    def _step(self, batch: dict[str, Any], stage: str, batch_idx: int = 0) -> torch.Tensor:
        images = batch["image"]
        if not isinstance(images, list | tuple) or len(images) < 2:
            raise ValueError("DINOv2 requires two global views.")
        globals_, locals_ = images[:2], images[2:]
        if not self.has_tokens:
            return self._cls_step(globals_, locals_, stage)
        student_cls, backbone_cls, student_patches, patch_weights, masks = [], [], [], [], []
        for view, image in enumerate(globals_):
            # Spatial dims after (B, C): (H, W) for slices, (D, H, W) for volumes.
            grid = tuple(side // self.backbone.patch_size for side in image.shape[2:])
            mask = self._masks(image.shape[0], grid, stage, batch_idx, view, image.device)
            cls, patches = self.backbone.forward_tokens(image, mask=mask)
            backbone_cls.append(cls)
            student_cls.append(self.projector(cls))
            student_patches.append(self.patch_head(patches[mask]))
            per_image = mask.sum(dim=1, keepdim=True).clamp_min(1).float()
            patch_weights.append((1.0 / per_image).expand_as(mask)[mask])
            masks.append(mask)
        for image in locals_:
            cls, _ = self.backbone.forward_tokens(image)
            student_cls.append(self.projector(cls))
        teacher_cls, teacher_patches = [], []
        with torch.no_grad():
            for image, mask in zip(globals_, masks, strict=True):
                cls, patches = self.teacher_backbone.forward_tokens(image)
                teacher_cls.append(self.teacher_projector(cls))
                teacher_patches.append(self.teacher_patch_head(patches[mask]))
        return self._loss(
            student_cls,
            teacher_cls,
            student_patches,
            teacher_patches,
            patch_weights,
            backbone_cls,
            stage,
        )

    def _cls_step(
        self, globals_: list[torch.Tensor], locals_: list[torch.Tensor], stage: str
    ) -> torch.Tensor:
        """CNN backbones: the pooled embedding plays the CLS token; empty iBOT terms."""
        backbone_cls = [self.backbone(image) for image in globals_]
        student_cls = [self.projector(cls) for cls in backbone_cls]
        student_cls += [self.projector(self.backbone(image)) for image in locals_]
        with torch.no_grad():
            teacher_cls = [
                self.teacher_projector(self.teacher_backbone(image)) for image in globals_
            ]
        empty = student_cls[0].new_zeros((0, student_cls[0].shape[1]))
        return self._loss(
            student_cls, teacher_cls, [empty], [empty], [empty[:, 0]], backbone_cls, stage
        )

    def _loss(
        self,
        student_cls: list[torch.Tensor],
        teacher_cls: list[torch.Tensor],
        student_patches: list[torch.Tensor],
        teacher_patches: list[torch.Tensor],
        patch_weights: list[torch.Tensor],
        backbone_cls: list[torch.Tensor],
        stage: str,
    ) -> torch.Tensor:
        loss, metrics = self.loss_fn(
            student_cls,
            teacher_cls,
            student_patches,
            teacher_patches,
            patch_weights,
            backbone_cls,
            update_center=stage == "train",
        )
        self.log(
            f"{stage}/loss",
            loss,
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        for name, value in metrics.items():
            self.log(f"{stage}/{name}", value, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        """Update student from two masked global and the local crops (+ longitudinal term)."""
        loss = self._step(batch, "train", batch_idx)
        if self.longitudinal_weight > 0:
            loss = loss + self.longitudinal_weight * self._longitudinal_loss(batch)
        return loss

    def _longitudinal_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        """``mean(1 - cos(g(later) - g(earlier), tau))`` over the batch's pairs.

        Every row carries a pair (``ROI3DDataset``), so the input shape is fixed: with
        cudnn.benchmark a new shape would re-tune every 3D conv.
        """
        if self.long_tau is None or "long_a" not in batch:
            raise RuntimeError(
                "longitudinal term needs enable_longitudinal and data.pair_min_days"
            )
        pair = torch.cat([batch["long_a"], batch["long_b"]])
        earlier, later = self.backbone(pair).float().chunk(2)
        cos = nn.functional.cosine_similarity(later - earlier, self.long_tau.float()[None], dim=1)
        self.log("train/long_cos", cos.mean(), on_step=False, on_epoch=True, prog_bar=True)
        return (1.0 - cos).mean()

    def validation_step(
        self, batch: dict[str, Any], batch_idx: int, dataloader_idx: int = 0
    ) -> torch.Tensor:
        """Measure the objective with fixed masks and without EMA updates."""
        return self._step(batch, "val", batch_idx)

    @torch.no_grad()
    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        """Track the student after the optimizer step with cosine EMA momentum."""
        if not self._optimizer_stepped():  # gradient accumulation: no step, no EMA
            return
        total_steps = max(1, self.trainer.estimated_stepping_batches)
        progress = min(1.0, self.global_step / total_steps)
        momentum = 1 - (1 - self.ema_base) * (math.cos(math.pi * progress) + 1) / 2
        self._ema_update(
            [
                (self.backbone, self.teacher_backbone),
                (self.projector, self.teacher_projector),
                (self.patch_head, self.teacher_patch_head),
            ],
            momentum,
        )
