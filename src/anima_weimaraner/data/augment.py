"""Paired augmentation transforms for IR-Visible fusion training."""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F


class FusionAugment:
    """Apply identical geometric transforms to IR+Visible pairs.

    Ensures spatial alignment is preserved after augmentation.
    """

    def __init__(
        self,
        horizontal_flip: float = 0.5,
        vertical_flip: float = 0.1,
        random_crop_scale: tuple[float, float] = (0.8, 1.0),
        color_jitter_strength: float = 0.1,
        enabled: bool = True,
    ) -> None:
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.random_crop_scale = random_crop_scale
        self.color_jitter_strength = color_jitter_strength
        self.enabled = enabled

    def __call__(
        self, visible: torch.Tensor, infrared: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.enabled:
            return visible, infrared

        # Horizontal flip (same decision for both)
        if random.random() < self.horizontal_flip:
            visible = torch.flip(visible, dims=[-1])
            infrared = torch.flip(infrared, dims=[-1])

        # Vertical flip
        if random.random() < self.vertical_flip:
            visible = torch.flip(visible, dims=[-2])
            infrared = torch.flip(infrared, dims=[-2])

        # Random crop + resize (same crop for both)
        if self.random_crop_scale[0] < 1.0:
            visible, infrared = self._random_crop_pair(visible, infrared)

        # Slight color jitter on visible only (IR stays intact)
        if self.color_jitter_strength > 0:
            visible = self._color_jitter(visible)

        return visible, infrared

    def _random_crop_pair(
        self, vis: torch.Tensor, ir: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, h, w = vis.shape
        scale = random.uniform(*self.random_crop_scale)
        crop_h = int(h * scale)
        crop_w = int(w * scale)

        top = random.randint(0, h - crop_h)
        left = random.randint(0, w - crop_w)

        vis_crop = vis[:, top : top + crop_h, left : left + crop_w]
        ir_crop = ir[:, top : top + crop_h, left : left + crop_w]

        # Resize back to original size
        vis_out = F.interpolate(
            vis_crop.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
        ).squeeze(0)
        ir_out = F.interpolate(
            ir_crop.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
        ).squeeze(0)

        return vis_out, ir_out

    def _color_jitter(self, img: torch.Tensor) -> torch.Tensor:
        s = self.color_jitter_strength
        # Brightness
        img = img + random.uniform(-s, s)
        # Contrast
        mean = img.mean()
        img = (img - mean) * random.uniform(1.0 - s, 1.0 + s) + mean
        return img.clamp(0.0, 1.0)
