"""Initial training entrypoints for WEIMARANER."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from anima_weimaraner.models import CAWMMambaBackbone


@dataclass
class TrainStepResult:
    loss: float


def synthetic_batch(batch_size: int = 2, image_size: int = 256) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    visible = torch.rand(batch_size, 3, image_size, image_size)
    infrared = torch.rand(batch_size, 3, image_size, image_size)
    pseudo_target = torch.max(visible, infrared)
    return visible, infrared, pseudo_target


def train_one_step(
    model: CAWMMambaBackbone,
    optimizer: torch.optim.Optimizer,
    visible: torch.Tensor,
    infrared: torch.Tensor,
    target: torch.Tensor,
    torch_device: str = "cpu",
) -> TrainStepResult:
    model.train()
    vis = visible.to(torch_device)
    ir = infrared.to(torch_device)
    gt = target.to(torch_device)

    out = model(vis, ir)
    loss = F.l1_loss(out.fused_image, gt)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return TrainStepResult(loss=float(loss.detach().cpu().item()))
