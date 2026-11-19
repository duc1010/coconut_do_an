"""Attention blocks used by the six-model *proposed* experiment.

Only 2-D feature maps are modified. Baseline torchvision state dictionaries remain
loadable by build_model(..., attention='none').
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


class ECA(nn.Module):
    """Efficient Channel Attention: 1-D convolution over pooled channels."""

    def __init__(self, channels: int, gamma: float = 2.0, b: float = 1.0):
        super().__init__()
        if channels <= 0:
            raise ValueError('channels must be positive')
        k = max(3, int(abs((math.log2(channels) + b) / gamma)))
        if k % 2 == 0:
            k += 1
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        w = self.pool(x).squeeze(-1).transpose(-1, -2)
        w = self.sigmoid(self.conv(w)).transpose(-1, -2).unsqueeze(-1)
        return x * w


class CBAM(nn.Module):
    """Channel + spatial attention with preserved tensor dimensions."""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        mid = max(1, channels // reduction)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                                 padding=spatial_kernel // 2, bias=False)

    def forward(self, x):
        c = torch.sigmoid(
            self.channel_mlp(F.adaptive_avg_pool2d(x, 1))
            + self.channel_mlp(F.adaptive_max_pool2d(x, 1))
        )
        x = x * c
        spatial = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(spatial))
