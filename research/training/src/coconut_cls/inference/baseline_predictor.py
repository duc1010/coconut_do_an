"""Load Baseline V1 checkpoints using the same preprocessing as training."""
import torch
from PIL import Image
from src.coconut_cls.models.factory import classifier
from src.coconut_cls.data.transforms import build_transform
from src.coconut_core.baseline_config import CLASSES, CLASSIFIERS

class BaselineClassifier:
    def __init__(self, name, checkpoint, device='cpu'):
        if name not in CLASSIFIERS:
            raise ValueError(name)
        self.device=torch.device(device)
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if tuple(state['classes']) != CLASSES or state['config']['size'] != 768:
            raise ValueError('Not a compatible Baseline V1 checkpoint')
        if state.get('model_name',name)!=name:
            raise ValueError('Checkpoint model mismatch')
        self.model=classifier(name,pretrained=False).to(self.device)
        self.model.load_state_dict(state['model_state'],strict=True)
        self.model.eval()
        self.transform=build_transform(768,False)
    @torch.inference_mode()
    def predict_rgb(self, crop: Image.Image):
        scores=self.model(self.transform(crop).unsqueeze(0).to(self.device)).softmax(1)[0]
        return dict(zip(CLASSES,scores.cpu().tolist()))
