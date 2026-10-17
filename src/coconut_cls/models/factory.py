import torch.nn as nn
from torchvision import models


def build_model(
    model_name,
    num_classes,
    pretrained=True,
    dropout=0.0
):
    model_name = model_name.lower()

    if model_name == "mobilenet_v2":

        weights = (
            models.MobileNet_V2_Weights.DEFAULT
            if pretrained
            else None
        )

        model = models.mobilenet_v2(
            weights=weights
        )

        in_features = (
            model.classifier[1].in_features
        )

        if dropout > 0:

            model.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(
                    in_features,
                    num_classes
                )
            )

        else:

            model.classifier[1] = nn.Linear(
                in_features,
                num_classes
            )

        return model


    elif model_name == "resnet50":

        weights = (
            models.ResNet50_Weights.DEFAULT
            if pretrained
            else None
        )

        model = models.resnet50(
            weights=weights
        )

        in_features = model.fc.in_features

        if dropout > 0:

            model.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(
                    in_features,
                    num_classes
                )
            )

        else:

            model.fc = nn.Linear(
                in_features,
                num_classes
            )

        return model


    elif model_name == "resnet101":

        weights = (
            models.ResNet101_Weights.DEFAULT
            if pretrained
            else None
        )

        model = models.resnet101(
            weights=weights
        )

        in_features = model.fc.in_features

        if dropout > 0:

            model.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(
                    in_features,
                    num_classes
                )
            )

        else:

            model.fc = nn.Linear(
                in_features,
                num_classes
            )

        return model


    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )