"""Model export pipeline: pth -> safetensors -> ONNX.

TensorRT export is deferred to post-training phase (requires actual checkpoint).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import torch

from anima_weimaraner.models import CAWMMambaBackbone

logger = logging.getLogger("anima_weimaraner.export")


def export_safetensors(model: CAWMMambaBackbone, output_path: str | Path) -> Path:
    """Export model weights as safetensors format."""
    try:
        from safetensors.torch import save_file
    except ImportError:
        raise RuntimeError("safetensors not installed. Run: uv pip install safetensors")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {k: v.contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(state, str(path))
    logger.info("Saved safetensors: %s (%.2fMB)", path, path.stat().st_size / 1e6)
    return path


def export_onnx(
    model: CAWMMambaBackbone,
    output_path: str | Path,
    image_size: int = 256,
    opset_version: int = 17,
) -> Path:
    """Export model to ONNX format."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model.eval().cpu()
    vis_dummy = torch.randn(1, 3, image_size, image_size)
    ir_dummy = torch.randn(1, 3, image_size, image_size)

    torch.onnx.export(
        model,
        (vis_dummy, ir_dummy),
        str(path),
        opset_version=opset_version,
        input_names=["visible", "infrared"],
        output_names=["fused_image", "weather_embedding"],
        dynamic_axes={
            "visible": {0: "batch", 2: "height", 3: "width"},
            "infrared": {0: "batch", 2: "height", 3: "width"},
            "fused_image": {0: "batch", 2: "height", 3: "width"},
        },
    )
    logger.info("Saved ONNX: %s (%.2fMB)", path, path.stat().st_size / 1e6)
    return path


def export_all(
    checkpoint_path: str | Path,
    export_dir: str | Path,
    image_size: int = 256,
) -> dict[str, str]:
    """Run full export pipeline from checkpoint."""
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})

    model = CAWMMambaBackbone(
        channels=cfg.get("fusion_channels", 64),
        weather_dim=cfg.get("weather_embedding_dim", 48),
        wssb_blocks=cfg.get("wssb_blocks", 4),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    outputs: dict[str, str] = {}

    # 1. pth (copy original)
    pth_path = export_dir / "model.pth"
    torch.save(ckpt, pth_path)
    outputs["pth"] = str(pth_path)

    # 2. safetensors
    st_path = export_dir / "model.safetensors"
    export_safetensors(model, st_path)
    outputs["safetensors"] = str(st_path)

    # 3. ONNX
    onnx_path = export_dir / "model.onnx"
    export_onnx(model, onnx_path, image_size=image_size)
    outputs["onnx"] = str(onnx_path)

    # Save manifest
    manifest = {
        "module": "project_weimaraner",
        "exports": outputs,
        "source_checkpoint": str(checkpoint_path),
        "image_size": image_size,
        "exported_at": datetime.now().isoformat(),
        "val_loss": ckpt.get("val_loss"),
        "epoch": ckpt.get("epoch"),
    }
    (export_dir / "export_manifest.json").write_text(json.dumps(manifest, indent=2))

    logger.info("Export complete: %s", list(outputs.keys()))
    return outputs
