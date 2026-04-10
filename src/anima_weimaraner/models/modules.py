"""Core CAWM-inspired building blocks for WEIMARANER."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNormAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1):
        super().__init__()
        p = k // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.net(x)


class WeatherAwarePreprocessModule(nn.Module):
    """Enhances visible input and emits global weather embedding."""

    def __init__(self, embed_dim: int = 48, channels: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvNormAct(3, channels, 3, 1),
            ConvNormAct(channels, channels, 3, 1),
        )
        self.attn = ChannelAttention(channels)
        self.to_visible = nn.Conv2d(channels, 3, kernel_size=1)
        self.embed = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, embed_dim),
        )

    def forward(self, visible: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(visible)
        enhanced = self.attn(feat)
        weather_embed = self.embed(enhanced)
        visible_out = self.to_visible(enhanced)
        return visible_out, weather_embed


class CrossModalFeatureInteractionModule(nn.Module):
    """Aligns IR/Visible features and exchanges complementary signals."""

    def __init__(self, channels: int):
        super().__init__()
        self.ir_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.vi_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.mix = nn.Sequential(
            ConvNormAct(channels, channels),
            ChannelAttention(channels),
        )

    def forward(self, ir_feat: torch.Tensor, vi_feat: torch.Tensor) -> torch.Tensor:
        ir = self.ir_proj(ir_feat)
        vi = self.vi_proj(vi_feat)

        c_half = ir.shape[1] // 2
        ir_salient = ir[:, :c_half]
        ir_global = ir[:, c_half:]
        vi_texture = vi[:, :c_half]
        vi_global = vi[:, c_half:]

        ir_w = torch.softmax(F.adaptive_max_pool2d(ir_salient, 1), dim=1)
        vi_w = torch.softmax(F.adaptive_avg_pool2d(vi_texture, 1), dim=1)
        irg_w = torch.softmax(F.adaptive_max_pool2d(ir_global, 1), dim=1)
        vig_w = torch.softmax(F.adaptive_avg_pool2d(vi_global, 1), dim=1)

        ir_cross = ir_salient * vi_w + ir_global * vig_w
        vi_cross = vi_texture * ir_w + vi_global * irg_w

        fused = torch.cat([ir_cross, vi_cross], dim=1)
        return self.mix(fused)


class FrequencySelectiveSSM(nn.Module):
    """Lightweight directional block inspired by Freq-SSM."""

    def __init__(self, channels: int):
        super().__init__()
        self.horiz = nn.Conv2d(channels, channels, kernel_size=(1, 5), padding=(0, 2), groups=channels)
        self.vert = nn.Conv2d(channels, channels, kernel_size=(5, 1), padding=(2, 0), groups=channels)
        self.diag = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.point = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.horiz(x) + self.vert(x) + self.diag(x)
        return self.point(F.silu(y))


class CommonDegradationSpace(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct(channels, channels),
            ConvNormAct(channels, channels),
            ChannelAttention(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class WaveletSpaceStateBlock(nn.Module):
    """Wavelet-like decomposition + frequency-selective refinement."""

    def __init__(self, channels: int, weather_dim: int):
        super().__init__()
        self.low_path = ConvNormAct(channels, channels)
        self.freq = FrequencySelectiveSSM(channels)
        self.cdsm = CommonDegradationSpace(channels)

        self.gate = nn.Sequential(
            nn.Linear(channels + weather_dim, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, weather_embedding: torch.Tensor) -> torch.Tensor:
        # Approximate one-level wavelet split: low via pooled average, high via residual.
        low = F.avg_pool2d(x, kernel_size=2, stride=2)
        low_up = F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        high = x - low_up

        low_refined = self.low_path(low)
        low_refined = F.interpolate(low_refined, size=x.shape[-2:], mode="bilinear", align_corners=False)
        high_refined = high + self.freq(high)

        merged = self.cdsm(low_refined + high_refined)

        stats = F.adaptive_avg_pool2d(merged, 1).flatten(1)
        gate = self.gate(torch.cat([stats, weather_embedding], dim=1)).unsqueeze(-1).unsqueeze(-1)
        return merged * gate
