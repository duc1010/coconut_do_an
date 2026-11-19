"""Classification model factory. Attention defaults to 'none' for V3 inference compatibility."""
import torch.nn as nn
from torchvision import models

from .attention import CBAM, ECA


def build_model(model_name, num_classes, pretrained=True, dropout=0.0, attention='none'):
    model_name = model_name.lower()
    attention = attention.lower()
    if attention not in ('none', 'proposed'):
        raise ValueError(f"attention must be 'none' or 'proposed', got {attention!r}")

    if model_name == 'mobilenet_v2':
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        if attention == 'proposed':
            # torchvision MobileNetV2 has 19 feature blocks; append ECA after block 18.
            model.features.add_module(str(len(model.features)), ECA(1280))
        in_features = model.classifier[1].in_features
        if dropout > 0:
            model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
        else:
            model.classifier[1] = nn.Linear(in_features, num_classes)

    elif model_name in ('resnet50', 'resnet101'):
        factory = models.resnet50 if model_name == 'resnet50' else models.resnet101
        weights_enum = (models.ResNet50_Weights if model_name == 'resnet50'
                        else models.ResNet101_Weights)
        model = factory(weights=weights_enum.DEFAULT if pretrained else None)
        if attention == 'proposed':
            # Both torchvision backbones output 1024 channels from layer3.
            module = CBAM(1024) if model_name == 'resnet50' else ECA(1024)
            model.layer3 = nn.Sequential(model.layer3, module)
        in_features = model.fc.in_features
        model.fc = (nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
                    if dropout > 0 else nn.Linear(in_features, num_classes))

    else:
        raise ValueError(f'Unsupported model: {model_name}')
    return model
