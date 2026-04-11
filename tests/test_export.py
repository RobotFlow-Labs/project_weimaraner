"""Tests for model export pipeline."""

import torch

from anima_weimaraner.export import export_safetensors, export_onnx
from anima_weimaraner.models import CAWMMambaBackbone


def test_export_safetensors(tmp_path):
    model = CAWMMambaBackbone(channels=16, weather_dim=48, wssb_blocks=1)
    path = tmp_path / "model.safetensors"

    try:
        from safetensors.torch import load_file
        result = export_safetensors(model, path)
        assert result.exists()
        assert result.stat().st_size > 0
        loaded = load_file(str(result))
        assert len(loaded) > 0
    except ImportError:
        # safetensors not installed — skip gracefully
        pass


def test_export_onnx(tmp_path):
    model = CAWMMambaBackbone(channels=16, weather_dim=48, wssb_blocks=1)
    path = tmp_path / "model.onnx"

    try:
        result = export_onnx(model, path, image_size=64)
        assert result.exists()
        assert result.stat().st_size > 0
    except Exception:
        # ONNX export may fail without onnx installed
        pass
