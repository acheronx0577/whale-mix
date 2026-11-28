"""Whale-Mix encoder: time-preserving ConvNeXt-style 2D encoder + BiGRU temporal head.

The trained Whale-Mix checkpoint (2015-2026 data, 18.27M parameters) uses this module.

Input spectrograms are Light v1 official log-power: [B, 1, n_bins=52, n_frames=100].
The encoder downsamples frequency more aggressively than time so ~25 frames remain
for a 2-layer bidirectional GRU and attention pooling. Single blue_a logit output.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

ARCHITECTURE = "whalemix_v2_pro_convnext_bigru"
ARCHITECTURE_CITATION = (
    "WhaleMix v2 / Pro: ConvNeXt-style depthwise residual stages "
    "(Liu et al., ConvNeXt, CVPR 2022) with a time-preserving stem and a "
    "2-layer bidirectional GRU + additive attention pooling head over spectrogram frames."
)
STEM_CHANNELS = 96
STAGE_DIMS = (96, 192, 384, 512)
STAGE_DEPTHS = (3, 3, 6, 3)
GRU_HIDDEN = 256
GRU_LAYERS = 2


class DropPath(nn.Module):
    def __init__(self, drop: float = 0.0) -> None:
        super().__init__()
        self.drop = float(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, drop_path: float = 0.0) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=False)
        self.norm = nn.GroupNorm(1, dim)
        self.pw1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(4 * dim, dim, kernel_size=1)
        self.drop = DropPath(drop_path)
        self.gamma = nn.Parameter(torch.ones(dim, 1, 1) * 1e-2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dw(x)
        x = self.norm(x)
        x = self.pw1(x)
        x = self.act(x)
        x = self.pw2(x)
        x = self.gamma * x
        return residual + self.drop(x)


class Downsample(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, stride_f: int, stride_t: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, in_dim)
        self.conv = nn.Conv2d(in_dim, out_dim, kernel_size=2, stride=(stride_f, stride_t))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always pad (0 when even) so ONNX tracing is not data-dependent.
        pad_f = (2 - x.shape[-2] % 2) % 2
        pad_t = (2 - x.shape[-1] % 2) % 2
        x = nn.functional.pad(x, (0, pad_t, 0, pad_f))
        return self.conv(self.norm(x))


class AttentionPool(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        w = torch.softmax(self.score(x), dim=1)  # [B, T, 1]
        return (w * x).sum(dim=1)


class WhaleMixV2(nn.Module):
    def __init__(
        self,
        n_outputs: int = 1,
        in_channels: int = 1,
        drop_path: float = 0.05,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_outputs = n_outputs
        self.in_channels = in_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, STEM_CHANNELS, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.GroupNorm(1, STEM_CHANNELS),
            nn.GELU(),
        )
        dims = STAGE_DIMS
        depths = STAGE_DEPTHS
        blocks: list[nn.Module] = []
        dp_rates = torch.linspace(0, drop_path, sum(depths)).tolist()
        dp_i = 0
        in_dim = STEM_CHANNELS
        # strides (freq, time) after each stage except the first
        down_strides = ((2, 2), (2, 1), (2, 2))
        for i, (dim, depth) in enumerate(zip(dims, depths)):
            if i == 0:
                if in_dim != dim:
                    blocks.append(nn.Conv2d(in_dim, dim, kernel_size=1))
            else:
                sf, st = down_strides[i - 1]
                blocks.append(Downsample(in_dim, dim, sf, st))
            for _ in range(depth):
                blocks.append(ConvNeXtBlock(dim, drop_path=dp_rates[dp_i]))
                dp_i += 1
            in_dim = dim
        self.encoder = nn.Sequential(*blocks)
        self.post_norm = nn.GroupNorm(1, dims[-1])
        self.time_proj = nn.Linear(dims[-1], GRU_HIDDEN)
        self.gru = nn.GRU(
            GRU_HIDDEN,
            GRU_HIDDEN,
            num_layers=GRU_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=0.0 if GRU_LAYERS == 1 else 0.1,
        )
        gru_out = GRU_HIDDEN * 2
        self.pool = AttentionPool(gru_out)
        self.head = nn.Sequential(
            nn.LayerNorm(gru_out),
            nn.Dropout(dropout),
            nn.Linear(gru_out, gru_out // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_out // 2, n_outputs),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """Return logits [B, n_outputs]. Accepts [B, 1, F, T] or [B, F, T]."""
        x = spectrogram
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = self.stem(x)
        x = self.encoder(x)
        x = self.post_norm(x)
        # x: [B, C, F, T] — mean over frequency, keep time
        x = x.mean(dim=2).transpose(1, 2)  # [B, T, C]
        x = self.time_proj(x)
        x, _ = self.gru(x)
        x = self.pool(x)
        return self.head(x)


class ProbabilityHead(nn.Module):
    def __init__(self, net: WhaleMixV2) -> None:
        super().__init__()
        self.net = net

    def forward(self, spectrogram: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(spectrogram))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def describe(model: WhaleMixV2) -> dict[str, Any]:
    return {
        "architecture": ARCHITECTURE,
        "architecture_citation": ARCHITECTURE_CITATION,
        "in_channels": model.in_channels,
        "outputs": ["blue_a"] if model.n_outputs == 1 else list(range(model.n_outputs)),
        "parameters": parameter_count(model),
        "stage_dims": list(STAGE_DIMS),
        "stage_depths": list(STAGE_DEPTHS),
        "gru_hidden": GRU_HIDDEN,
        "gru_layers": GRU_LAYERS,
        "initialization": "random_kaiming_trunc_normal",
        "onnx_target_mb": "40-150",
    }
