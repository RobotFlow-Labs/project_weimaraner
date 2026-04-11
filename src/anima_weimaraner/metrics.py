"""Image quality metrics for fusion evaluation: MAE, PSNR, SSIM."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class FusionMetrics:
    mae: float
    psnr: float
    ssim: float

    def to_dict(self) -> dict[str, float]:
        return {"mae": self.mae, "psnr": self.psnr, "ssim": self.ssim}


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean Absolute Error between [0,1] images."""
    return F.l1_loss(pred, target).item()


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio."""
    mse = F.mse_loss(pred, target).item()
    if mse < 1e-10:
        return float("inf")
    return 10.0 * math.log10(max_val**2 / mse)


def _gaussian_kernel(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Create 2D Gaussian kernel for SSIM computation."""
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    kernel = g.unsqueeze(1) * g.unsqueeze(0)
    return kernel.unsqueeze(0).unsqueeze(0)


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    c1: float = 0.01**2,
    c2: float = 0.03**2,
) -> float:
    """Structural Similarity Index between [0,1] BCHW tensors."""
    if pred.ndim != 4:
        raise ValueError(f"Expected BCHW tensor, got shape {pred.shape}")

    channels = pred.shape[1]
    kernel = _gaussian_kernel(window_size).to(pred.device, pred.dtype)
    kernel = kernel.expand(channels, -1, -1, -1)

    pad = window_size // 2

    mu_x = F.conv2d(pred, kernel, padding=pad, groups=channels)
    mu_y = F.conv2d(target, kernel, padding=pad, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(pred * pred, kernel, padding=pad, groups=channels) - mu_x_sq
    sigma_y_sq = F.conv2d(target * target, kernel, padding=pad, groups=channels) - mu_y_sq
    sigma_xy = F.conv2d(pred * target, kernel, padding=pad, groups=channels) - mu_xy

    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)

    ssim_map = numerator / denominator
    return ssim_map.mean().item()


@torch.inference_mode()
def evaluate_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> FusionMetrics:
    """Compute all fusion quality metrics."""
    return FusionMetrics(
        mae=compute_mae(pred, target),
        psnr=compute_psnr(pred, target),
        ssim=compute_ssim(pred, target),
    )
