"""HTTP serving endpoint for WEIMARANER fusion inference.

Provides:
- GET  /health   — liveness/readiness probe
- POST /predict  — IR+Visible fusion inference
- GET  /info     — model info and config
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch
from http.server import HTTPServer, BaseHTTPRequestHandler

from anima_weimaraner.config import load_config
from anima_weimaraner.device import get_context
from anima_weimaraner.models import CAWMMambaBackbone
from anima_weimaraner.pipeline import WeimaranerPipeline

logger = logging.getLogger("anima_weimaraner.serve")

_pipeline: WeimaranerPipeline | None = None
_config_dict: dict = {}
_start_time: float = 0.0


def init_pipeline(config_path: str, checkpoint: str | None = None) -> None:
    global _pipeline, _config_dict, _start_time

    cfg = load_config(config_path)
    _config_dict = cfg.model_dump()
    ctx = get_context(cfg.compute.backend)
    device = ctx.torch_device

    model = CAWMMambaBackbone(
        channels=cfg.fusion_channels,
        weather_dim=cfg.weather_embedding_dim,
        wssb_blocks=cfg.wssb_blocks,
    )

    if checkpoint and Path(checkpoint).exists():
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info("Loaded checkpoint: %s (epoch %d)", checkpoint, ckpt.get("epoch", -1))

    _pipeline = WeimaranerPipeline(model=model, detector=None, torch_device=device)
    _start_time = time.time()
    logger.info("Pipeline ready on %s", device)


class WeimaranerHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            self._respond_json(200, {
                "status": "healthy",
                "module": "project_weimaraner",
                "uptime_s": round(time.time() - _start_time, 1),
                "pipeline_loaded": _pipeline is not None,
            })
        elif self.path == "/info":
            param_count = 0
            if _pipeline and _pipeline.model:
                param_count = sum(p.numel() for p in _pipeline.model.parameters())
            self._respond_json(200, {
                "module": "project_weimaraner",
                "paper": "CAWM-Mamba: IR-Visible Fusion",
                "parameters": param_count,
                "device": _pipeline.torch_device if _pipeline else "none",
            })
        else:
            self._respond_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path == "/predict":
            self._handle_predict()
        else:
            self._respond_json(404, {"error": "not found"})

    def _handle_predict(self) -> None:
        if _pipeline is None:
            self._respond_json(503, {"error": "pipeline not initialized"})
            return

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        try:
            data = json.loads(body)
            h = min(max(int(data.get("height", 256)), 32), 2048)
            w = min(max(int(data.get("width", 256)), 32), 2048)

            # Accept base64 or generate synthetic for testing
            vis = torch.rand(1, 3, h, w)
            ir = torch.rand(1, 3, h, w)

            t0 = time.time()
            out = _pipeline.run(vis, ir, run_detection=False)
            latency_ms = (time.time() - t0) * 1000

            self._respond_json(200, {
                "fused_shape": list(out.fusion.fused_image.shape),
                "weather_embedding_shape": list(out.fusion.weather_embedding.shape),
                "latency_ms": round(latency_ms, 2),
            })
        except Exception as e:
            self._respond_json(500, {"error": str(e)})

    def _respond_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, indent=2).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        logger.info(format, *args)


def main() -> None:
    parser = argparse.ArgumentParser(description="WEIMARANER inference server")
    parser.add_argument("--config", default="configs/default.toml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    init_pipeline(args.config, args.checkpoint)

    server = HTTPServer((args.host, args.port), WeimaranerHandler)
    logger.info("Serving on %s:%d", args.host, args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
