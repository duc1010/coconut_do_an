from pathlib import Path

import torch
from PIL import Image

from src.coconut_cls.models.factory import build_model
from src.coconut_cls.data.transforms import TransformFactory


CLASS_NAMES = [
    "coconut_flower",
    "mature_coconut",
    "young_coconut",
]


class CoconutClassifier:

    def __init__(
        self,
        weights_path="models/classification/resnet101best.pth",
        image_size=224,
        device=None,
    ):
        self.class_names = CLASS_NAMES
        self.image_size = image_size

        self.device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = build_model(
            model_name="resnet101",
            num_classes=len(self.class_names),
            pretrained=False,
            dropout=0.0,
        )

        state_dict = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True,
        )

        self.model.load_state_dict(state_dict, strict=True)

        self.model.to(self.device)
        self.model.eval()

        self.transform = TransformFactory.eval(image_size)

        print(f"ResNet101 loaded: {Path(weights_path).name}")
        print(f"Device: {self.device}")
        print(f"Image size: {self.image_size}")
        print(f"Classes: {self.class_names}")

    @torch.inference_mode()
    def predict_batch(self, images):
        """
        images: List[PIL.Image]
        return: List[dict]
        """

        if not images:
            return []

        batch = torch.stack([
            self.transform(image.convert("RGB"))
            for image in images
        ]).to(self.device)

        logits = self.model(batch)
        probabilities = torch.softmax(logits, dim=1)

        probabilities = probabilities.cpu()

        results = []

        for probs in probabilities:
            predicted_idx = int(torch.argmax(probs).item())

            results.append({
                "predicted_class": self.class_names[predicted_idx],
                "confidence": float(probs[predicted_idx].item()),
                "probabilities": {
                    class_name: float(probs[idx].item())
                    for idx, class_name in enumerate(self.class_names)
                },
            })

        return results

    def predict_image(self, image_path):
        with Image.open(image_path) as image:
            return self.predict_batch([image.copy()])[0]