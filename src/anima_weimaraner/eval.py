"""Evaluation helpers for WEIMARANER."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from anima_weimaraner.models import CAWMMambaBackbone


@dataclass
class EvalResult:
    mae: float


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
    mae = F.l1_loss(out.fused_image, gt).detach().cpu().item()
    return EvalResult(mae=float(mae))
