"""Inference-compatible MobilePaper architecture from the baseline training branch."""
from torch import nn
from torchvision import models

class MobilePaper(nn.Module):
    def __init__(self, n=3, pretrained=False):
        super().__init__()
        self.features = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None).features
        self.frozen = 10
        for block in self.features[:self.frozen]:
            block.requires_grad_(False)
        self.head = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(1280, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, n))

    def train(self, mode=True):
        super().train(mode)
        for block in self.features[:self.frozen]:
            block.eval()
        return self

    def forward(self, x):
        return self.head(self.features(x))
