"""Detection Attention modules, loaded from the project's existing src package."""
from collections import OrderedDict
from torch import nn
from src.coconut_core.attention import ECA, CBAM


class FPNAttention(nn.Module):
    """Apply CBAM AFTER standard Faster R-CNN FPN fusion (keys 0..3)."""
    def __init__(self, fpn, channels=256):
        super().__init__()
        self.fpn = fpn
        self.blocks = nn.ModuleDict({str(i): CBAM(channels) for i in range(4)})

    def forward(self, x):
        pyramid = self.fpn(x)
        return OrderedDict(
            (k, self.blocks[k](v) if k in self.blocks else v)
            for k, v in pyramid.items()
        )


class YOLOAttentionAfter(nn.Module):
    """Preserve Ultralytics routing (.i and .f) while applying ECA after C2f."""
    def __init__(self, original, channels):
        super().__init__()
        self.original = original
        self.attention = ECA(channels)
        for attr in ('i', 'f', 'type'):
            if hasattr(original, attr):
                setattr(self, attr, getattr(original, attr))
        self.np = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        return self.attention(self.original(x))
