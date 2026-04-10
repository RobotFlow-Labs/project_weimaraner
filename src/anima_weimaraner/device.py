"""Dual compute device utilities (MLX + CUDA + CPU)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal

Backend = Literal["auto", "mlx", "cuda", "cpu"]
ResolvedBackend = Literal["mlx", "cuda", "cpu"]


@dataclass(frozen=True)
class DeviceContext:
    backend: ResolvedBackend
    torch_device: str


def _mlx_available() -> bool:
    try:
        import mlx.core as _mx  # noqa: F401

        return True
    except Exception:
        return False


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_backend(requested: Backend | None = None) -> ResolvedBackend:
    req = requested or os.environ.get("ANIMA_BACKEND", "auto")
    if req not in {"auto", "mlx", "cuda", "cpu"}:
        raise ValueError(f"Unsupported backend '{req}'. Expected mlx|cuda|cpu|auto")

    if req == "auto":
        if _mlx_available():
            return "mlx"
        if _cuda_available():
            return "cuda"
        return "cpu"

    if req == "mlx" and not _mlx_available():
        raise RuntimeError("Requested MLX backend, but MLX is not available")
    if req == "cuda" and not _cuda_available():
        raise RuntimeError("Requested CUDA backend, but CUDA is not available")
    return req  # type: ignore[return-value]


def get_context(requested: Backend | None = None) -> DeviceContext:
    backend = resolve_backend(requested)
    if backend == "cuda":
        return DeviceContext(backend=backend, torch_device="cuda")
    return DeviceContext(backend=backend, torch_device="cpu")


def get_backend(requested: Backend | None = None) -> ResolvedBackend:
    return get_context(requested).backend


def parity_tolerance(dtype: str) -> float:
    if dtype == "fp32":
        return 1e-4
    if dtype == "fp16":
        return 1e-2
    raise ValueError(f"Unsupported dtype '{dtype}'. Expected fp32 or fp16")


def torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False
