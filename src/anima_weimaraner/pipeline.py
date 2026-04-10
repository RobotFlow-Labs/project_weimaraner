"""End-to-end fusion + detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from anima_weimaraner.models import CAWMMambaBackbone, FusionOutput
from anima_weimaraner.yolo26_adapter import DetectionResult, YOLO26Adapter


@dataclass
class PipelineOutput:
    fusion: FusionOutput
    detections: list[DetectionResult] | None


class WeimaranerPipeline:
    def __init__(
        self,
        model: CAWMMambaBackbone | None = None,
        detector: YOLO26Adapter | None = None,
        torch_device: str = "cpu",
    ) -> None:
        self.model = (model or CAWMMambaBackbone()).to(torch_device)
        self.model.eval()
        self.detector = detector
        self.torch_device = torch_device

    @torch.inference_mode()
    def run(
        self,
        visible: torch.Tensor,
        infrared: torch.Tensor,
        run_detection: bool = False,
    ) -> PipelineOutput:
        vis = visible.to(self.torch_device)
        ir = infrared.to(self.torch_device)

        fusion = self.model(vis, ir)
        detections = None
        if run_detection:
            if self.detector is None:
                raise RuntimeError("run_detection=True but YOLO26 detector is not configured")
            detections = self.detector.predict(fusion.fused_image)

        return PipelineOutput(fusion=fusion, detections=detections)
