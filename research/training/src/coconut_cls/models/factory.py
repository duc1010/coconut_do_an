"""Paper-inspired classifiers; do not modify legacy factory or proposed Attention models."""
from torch import nn
from torchvision import models

class MobilePaper(nn.Module):

    def __init__(self, n=3, pretrained=True):
        super().__init__()
        self.features = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None).features
        # Approximation: 10 torchvision feature blocks, not 100 equivalent Keras layers.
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

def classifier(name, n=3, pretrained=True):
    if name == 'mobilenet_v2':
        return MobilePaper(n, pretrained)
    factory, weights = {'resnet50': (models.resnet50, models.ResNet50_Weights.DEFAULT), 'resnet101': (models.resnet101, models.ResNet101_Weights.DEFAULT)}[name]
    m = factory(weights=weights if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, n)
    return m


# Compatibility only: old checkpoints and historical callers.
def __getattr__(name):
    if name == 'build_model':
        from .legacy_factory import build_model
        return build_model
    raise AttributeError(name)
