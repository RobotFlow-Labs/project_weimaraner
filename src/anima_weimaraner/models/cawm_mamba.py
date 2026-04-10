"""CAWM-Mamba inspired fusion backbone (initial implementation)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from anima_weimaraner.models.modules import (
    ConvNormAct,
    CrossModalFeatureInteractionModule,
    WaveletSpaceStateBlock,
    WeatherAwarePreprocessModule,
)


@dataclass
class FusionOutput:
    fused_image: torch.Tensor
    weather_embedding: torch.Tensor


class CAWMMambaBackbone(nn.Module):
    """Initial CAWM-Mamba style backbone for dual-modal fusion.

    This is intentionally lightweight for stage-0 implementation and synthetic testing.
    """

    def __init__(self, channels: int = 64, weather_dim: int = 48, wssb_blocks: int = 4):
        super().__init__()
        self.wapm = WeatherAwarePreprocessModule(embed_dim=weather_dim, channels=channels // 2)

        self.ir_stem = nn.Sequential(
            ConvNormAct(3, channels),
            ConvNormAct(channels, channels),
        )
        self.vi_stem = nn.Sequential(
            ConvNormAct(3, channels),
            ConvNormAct(channels, channels),
        )

        self.cfim = CrossModalFeatureInteractionModule(channels)
        self.wssb = nn.ModuleList(
            [WaveletSpaceStateBlock(channels=channels, weather_dim=weather_dim) for _ in range(wssb_blocks)]
        )
        self.head = nn.Sequential(
            ConvNormAct(channels, channels),
            nn.Conv2d(channels, 3, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, visible: torch.Tensor, infrared: torch.Tensor) -> FusionOutput:
        vi_enhanced, weather_embedding = self.wapm(visible)

        ir_feat = self.ir_stem(infrared)
        vi_feat = self.vi_stem(vi_enhanced)

        fused_feat = self.cfim(ir_feat, vi_feat)
        for block in self.wssb:
            fused_feat = block(fused_feat, weather_embedding)

        fused_image = self.head(fused_feat)
        return FusionOutput(fused_image=fused_image, weather_embedding=weather_embedding)


def build_default_backbone() -> CAWMMambaBackbone:
    return CAWMMambaBackbone()
