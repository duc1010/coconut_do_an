"""VGG16 / channel-attention Faster R-CNN: paper-inspired PyTorch approximation."""
from torch import nn
from torchvision import models
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign, roi_pool

class ChannelAttention(nn.Module):

    def __init__(self, c=512):
        super().__init__()
        self.net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, c // 16), nn.ReLU(), nn.Linear(c // 16, c), nn.Sigmoid())

    def forward(self, x):
        return x * self.net(x)[:, :, None, None]

class FixedROIPool(MultiScaleRoIAlign):
    """Single stride-16 feature map, true max ROI pooling."""

    def __init__(self):
        super().__init__(['0'], 7, 2)

    def forward(self, x, boxes, image_shapes):
        return roi_pool(x['0'], boxes, output_size=(7, 7), spatial_scale=1 / 16)

class RegionHead(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(512, 256, 3, padding=1), nn.ReLU(), nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(256 * 7 * 7, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU())

    def forward(self, x):
        return self.net(x)

def detector(size=768, pretrained=True, attention=True):
    backbone = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None).features[:-1]
    if attention:
        backbone.add_module('paper_channel_attention', ChannelAttention())
    backbone.out_channels = 512
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    return FasterRCNN(backbone, num_classes=None, min_size=size, max_size=size, rpn_anchor_generator=AnchorGenerator(((16, 32, 64, 128, 256),), ((0.5, 1.0, 2.0),)), box_roi_pool=FixedROIPool(), box_head=RegionHead(), box_predictor=FastRCNNPredictor(512, 2), box_score_thresh=0.001, box_nms_thresh=0.7, box_detections_per_img=300)
