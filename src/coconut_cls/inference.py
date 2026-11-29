from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from src.coconut_cls.checkpoint_compat import unpack_checkpoint
from src.coconut_cls.baseline_geometry import letterbox_image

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
        model_name="resnet101",
    ):
        self.class_names = CLASS_NAMES
        self.image_size = image_size
        self.model_name = model_name

        self.device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if model_name == "mobilenet_v2":
            from src.coconut_cls.mobile_baseline import MobilePaper
            self.model = MobilePaper(len(self.class_names), pretrained=False)
        elif model_name == "resnet101":
            self.model = build_model(model_name=model_name, num_classes=len(self.class_names),
                                     pretrained=False, dropout=0.0)
        else:
            raise ValueError(f"Unsupported classifier: {model_name}")

        checkpoint = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True,
        )

        state_dict, baseline = unpack_checkpoint(checkpoint, image_size, self.class_names, model_name)
        self.model.load_state_dict(state_dict, strict=True)
        del state_dict, checkpoint

        self.model.to(self.device)
        self.model.eval()

        # Match Baseline V1 training geometry; retain legacy raw-weight behavior.
        if baseline:
            self.transform = transforms.Compose([
                transforms.Lambda(lambda im: letterbox_image(im, image_size)[0]),
                transforms.ToTensor(),
                transforms.Normalize(TransformFactory.MEAN, TransformFactory.STD),
            ])
        else:
            self.transform = TransformFactory.eval(image_size)

        print(f"{model_name} loaded: {Path(weights_path).name}")
        print(f"Device: {self.device}")
        print(f"Image size: {self.image_size}")
        print(f"Classes: {self.class_names}")

    @torch.inference_mode()
    def predict_batch(self, images, include_embedding=False):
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

        if include_embedding:
            captured=[]
            if self.model_name == "mobilenet_v2":
                # Input to final classifier: 512-d penultimate trained representation.
                handle=self.model.head[-1].register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0].flatten(1)))
            else:
                handle=self.model.avgpool.register_forward_hook(lambda module,inputs,output:captured.append(output.flatten(1)))
            try:
                logits=self.model(batch)
            finally:
                handle.remove()
            embeddings=torch.nn.functional.normalize(captured[0],dim=1).cpu().tolist()
        else:
            logits = self.model(batch)
        probabilities = torch.softmax(logits, dim=1)

        probabilities = probabilities.cpu()

        results = []

        for i,probs in enumerate(probabilities):
            predicted_idx = int(torch.argmax(probs).item())

            results.append({
                "predicted_class": self.class_names[predicted_idx],
                "confidence": float(probs[predicted_idx].item()),
                "probabilities": {
                    class_name: float(probs[idx].item())
                    for idx, class_name in enumerate(self.class_names)
                },
            })
            if include_embedding:results[-1]['embedding']=embeddings[i]

        return results

    def predict_image(self, image_path):
        with Image.open(image_path) as image:
            return self.predict_batch([image.copy()])[0]