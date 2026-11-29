import json
import cv2
import torch

from PIL import Image

from src.coconut_core.contracts import (
    StagePrediction
)

from src.coconut_cls.models.factory import (
    build_model
)

from src.coconut_cls.data.transforms import (
    TransformFactory
)


class CoconutClassifier:

    def __init__(
        self,
        model_name,
        weights_path,
        classes_path,
        image_size,
        device
    ):

        self.device = torch.device(
            device
        )

        with open(
            classes_path,
            "r",
            encoding="utf-8"
        ) as f:

            self.classes = json.load(f)

        self.model = build_model(
            model_name=model_name,
            num_classes=len(
                self.classes
            ),
            pretrained=False,
            dropout=0.0
        )

        state = torch.load(
            weights_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(
            state
        )

        self.model.to(
            self.device
        )

        self.model.eval()

        self.transform = (
            TransformFactory.eval(
                image_size
            )
        )


    def predict(
        self,
        crop
    ):

        rgb = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(
            rgb
        )

        tensor = self.transform(
            image
        ).unsqueeze(0)

        tensor = tensor.to(
            self.device
        )

        with torch.no_grad():

            logits = self.model(
                tensor
            )

            probs = torch.softmax(
                logits,
                dim=1
            )[0]


        index = int(
            probs.argmax()
        )

        probability_dict = {

            name:
                float(
                    probs[i].item()
                )

            for i, name
            in enumerate(
                self.classes
            )
        }


        return StagePrediction(

            stage=
                self.classes[index],

            confidence=
                float(
                    probs[index].item()
                ),

            probabilities=
                probability_dict
        )