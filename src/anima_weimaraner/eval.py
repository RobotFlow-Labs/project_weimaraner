"""Evaluation helpers for WEIMARANER."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from anima_weimaraner.metrics import FusionMetrics, evaluate_metrics
from anima_weimaraner.models import CAWMMambaBackbone

logger = logging.getLogger("anima_weimaraner.eval")


@dataclass
class EvalResult:
    mae: float
    psnr: float = 0.0
    ssim: float = 0.0

    @classmethod
    def from_metrics(cls, m: FusionMetrics) -> EvalResult:
        return cls(mae=m.mae, psnr=m.psnr, ssim=m.ssim)


@torch.inference_mode()
def evaluate_synthetic(
    model: CAWMMambaBackbone,
    visible: torch.Tensor,
    infrared: torch.Tensor,
    target: torch.Tensor,
    torch_device: str = "cpu",
) -> EvalResult:
    model.eval()
    vis = visible.to(torch_device)
    ir = infrared.to(torch_device)
    gt = target.to(torch_device)

    out = model(vis, ir)
    metrics = evaluate_metrics(out.fused_image, gt)
    return EvalResult.from_metrics(metrics)


@torch.inference_mode()
def evaluate_dataset(
    model: CAWMMambaBackbone,
    loader: torch.utils.data.DataLoader,
    device: str = "cpu",
) -> EvalResult:
    """Evaluate model on a full dataset, returning averaged metrics."""
    model.eval()
    total_mae = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    n = 0

    for batch in loader:
        vis = batch["visible"].to(device)
        ir = batch["infrared"].to(device)
        target = batch["target"].to(device)

        out = model(vis, ir)
        metrics = evaluate_metrics(out.fused_image, target)
        total_mae += metrics.mae
        total_psnr += metrics.psnr
        total_ssim += metrics.ssim
        n += 1

    if n == 0:
        return EvalResult(mae=float("inf"))

    return EvalResult(
        mae=total_mae / n,
        psnr=total_psnr / n,
        ssim=total_ssim / n,
    )
