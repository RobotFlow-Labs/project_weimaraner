"""YOLO26 integration adapter.

YOLO26 is treated as the latest mandated detector baseline for this wave.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class DetectionResult:
    boxes: np.ndarray
    scores: np.ndarray
    classes: np.ndarray


class YOLO26Adapter:
    def __init__(self, model_path: str = "yolo26m.pt", imgsz: int = 640, conf: float = 0.25):
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf = conf

        try:
            from ultralytics import YOLO
        except Exception as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Install dependencies to enable YOLO26 inference."
            ) from exc

        self._model = YOLO(model_path)

    def predict(self, image_tensor: torch.Tensor) -> list[DetectionResult]:
        if image_tensor.ndim != 4 or image_tensor.shape[1] != 3:
            raise ValueError("Expected BCHW RGB tensor with shape [B,3,H,W]")

        images = self._tensor_to_numpy(image_tensor)
        preds: Any = self._model.predict(source=list(images), imgsz=self.imgsz, conf=self.conf, verbose=False)

        outputs: list[DetectionResult] = []
        for p in preds:
            boxes = p.boxes.xyxy.detach().cpu().numpy() if p.boxes is not None else np.empty((0, 4))
            scores = p.boxes.conf.detach().cpu().numpy() if p.boxes is not None else np.empty((0,))
            classes = p.boxes.cls.detach().cpu().numpy() if p.boxes is not None else np.empty((0,))
            outputs.append(DetectionResult(boxes=boxes, scores=scores, classes=classes))
        return outputs

    @staticmethod
    def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
        x = tensor.detach().cpu().clamp(0.0, 1.0)
        x = (x * 255.0).to(torch.uint8)
        x = x.permute(0, 2, 3, 1).contiguous().numpy()
        return x
