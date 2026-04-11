"""Tests for fusion quality metrics."""

import torch

from anima_weimaraner.metrics import compute_mae, compute_psnr, compute_ssim, evaluate_metrics


def test_mae_identical():
    x = torch.rand(1, 3, 64, 64)
    assert compute_mae(x, x) < 1e-6


def test_mae_different():
    x = torch.zeros(1, 3, 64, 64)
    y = torch.ones(1, 3, 64, 64)
    assert abs(compute_mae(x, y) - 1.0) < 1e-5


def test_psnr_identical():
    x = torch.rand(1, 3, 64, 64)
    psnr = compute_psnr(x, x)
    assert psnr == float("inf")


def test_psnr_range():
    x = torch.rand(1, 3, 64, 64)
    y = x + torch.randn_like(x) * 0.1
    y = y.clamp(0, 1)
    psnr = compute_psnr(x, y)
    assert 10 < psnr < 50


def test_ssim_identical():
    x = torch.rand(1, 3, 64, 64)
    ssim = compute_ssim(x, x)
    assert ssim > 0.99


def test_ssim_different():
    x = torch.zeros(1, 3, 64, 64) + 0.3
    y = torch.ones(1, 3, 64, 64) * 0.7
    ssim = compute_ssim(x, y)
    assert ssim < 0.5


def test_evaluate_metrics_returns_all():
    x = torch.rand(1, 3, 64, 64)
    y = x + torch.randn_like(x) * 0.05
    y = y.clamp(0, 1)
    m = evaluate_metrics(x, y)
    assert m.mae >= 0
    assert m.psnr > 0
    assert 0 <= m.ssim <= 1
    d = m.to_dict()
    assert "mae" in d and "psnr" in d and "ssim" in d
