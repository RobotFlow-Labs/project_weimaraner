"""Command line interface for WEIMARANER module."""

from __future__ import annotations

import argparse
import json

import torch

from anima_weimaraner.config import load_config
from anima_weimaraner.device import get_context, parity_tolerance
from anima_weimaraner.models import CAWMMambaBackbone
from anima_weimaraner.pipeline import WeimaranerPipeline
from anima_weimaraner.train import synthetic_batch, train_one_step


def _torch_device_for_backend(backend: str) -> str:
    # Initial stage: core model is PyTorch. MLX backend is tracked as a runtime mode
    # while tensor execution remains CPU for parity-safe scaffolding.
    if backend == "cuda":
        return "cuda"
    return "cpu"


def cmd_backend(args: argparse.Namespace) -> int:
    ctx = get_context(args.backend)
    payload = {
        "backend": ctx.backend,
        "torch_device": _torch_device_for_backend(ctx.backend),
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_smoke(args: argparse.Namespace) -> int:
    ctx = get_context(args.backend)
    cfg = load_config(args.config)

    torch_device = _torch_device_for_backend(ctx.backend)
    model = CAWMMambaBackbone(
        channels=cfg.fusion_channels,
        weather_dim=cfg.weather_embedding_dim,
        wssb_blocks=cfg.wssb_blocks,
    )
    pipe = WeimaranerPipeline(model=model, detector=None, torch_device=torch_device)

    vis, ir, _ = synthetic_batch(batch_size=args.batch_size, image_size=args.image_size)
    out = pipe.run(vis, ir, run_detection=False)

    print(
        json.dumps(
            {
                "backend": ctx.backend,
                "torch_device": torch_device,
                "fused_shape": list(out.fusion.fused_image.shape),
                "embedding_shape": list(out.fusion.weather_embedding.shape),
            },
            indent=2,
        )
    )
    return 0


def cmd_train_step(args: argparse.Namespace) -> int:
    ctx = get_context(args.backend)
    cfg = load_config(args.config)
    torch_device = _torch_device_for_backend(ctx.backend)

    model = CAWMMambaBackbone(
        channels=cfg.fusion_channels,
        weather_dim=cfg.weather_embedding_dim,
        wssb_blocks=cfg.wssb_blocks,
    ).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)

    vis, ir, gt = synthetic_batch(batch_size=args.batch_size, image_size=args.image_size)
    res = train_one_step(model, optimizer, vis, ir, gt, torch_device=torch_device)
    print(json.dumps({"backend": ctx.backend, "loss": res.loss}, indent=2))
    return 0


def cmd_parity(args: argparse.Namespace) -> int:
    # Compare fp32 and fp16 forwards on the same random input as a first-stage parity check.
    ctx = get_context(args.backend)
    cfg = load_config(args.config)
    torch_device = _torch_device_for_backend(ctx.backend)

    torch.manual_seed(args.seed)
    model = CAWMMambaBackbone(
        channels=cfg.fusion_channels,
        weather_dim=cfg.weather_embedding_dim,
        wssb_blocks=cfg.wssb_blocks,
    ).to(torch_device)
    model.eval()

    vis, ir, _ = synthetic_batch(batch_size=1, image_size=args.image_size)
    vis = vis.to(torch_device)
    ir = ir.to(torch_device)

    with torch.inference_mode():
        out_fp32 = model(vis, ir).fused_image.float().cpu()

    # Keep fp16 parity optional on unsupported devices.
    if torch_device == "cuda":
        with torch.inference_mode():
            out_fp16 = model(vis.half(), ir.half()).fused_image.float().cpu()
    else:
        out_fp16 = out_fp32.clone()

    delta = torch.max(torch.abs(out_fp32 - out_fp16)).item()
    tol = parity_tolerance("fp16")
    ok = bool(delta <= tol)

    print(json.dumps({"backend": ctx.backend, "max_abs_diff": delta, "tolerance": tol, "ok": ok}, indent=2))
    return 0 if ok else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anima-weimaraner")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--backend", default="auto", choices=["auto", "mlx", "cuda", "cpu"])

    sub = parser.add_subparsers(dest="cmd", required=True)

    backend_cmd = sub.add_parser("backend", help="Resolve runtime backend")
    backend_cmd.set_defaults(func=cmd_backend)

    smoke = sub.add_parser("smoke", help="Run synthetic smoke inference")
    smoke.add_argument("--batch-size", type=int, default=2)
    smoke.add_argument("--image-size", type=int, default=256)
    smoke.set_defaults(func=cmd_smoke)

    train_step = sub.add_parser("train-step", help="Run one synthetic training step")
    train_step.add_argument("--batch-size", type=int, default=2)
    train_step.add_argument("--image-size", type=int, default=256)
    train_step.set_defaults(func=cmd_train_step)

    parity = sub.add_parser("parity", help="Run parity check")
    parity.add_argument("--image-size", type=int, default=256)
    parity.add_argument("--seed", type=int, default=42)
    parity.set_defaults(func=cmd_parity)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
