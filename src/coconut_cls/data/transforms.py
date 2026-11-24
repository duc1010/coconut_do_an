"""Baseline input: same geometry for training and later inference."""
from torchvision import transforms as T
from src.coconut_core.image_geometry import letterbox_image

class Letterbox:
    def __init__(self,size): self.size=size
    def __call__(self,im): return letterbox_image(im,self.size)[0]


def build_transform(size, augment=False):
    aug=[T.RandomHorizontalFlip(),T.RandomRotation(8)] if augment else []
    return T.Compose([Letterbox(size),*aug,T.ToTensor(),
                      T.Normalize([.485,.456,.406],[.229,.224,.225])])


# Compatibility only: old checkpoints and historical callers.
def __getattr__(name):
    if name == 'TransformFactory':
        from .legacy_transforms import TransformFactory
        return TransformFactory
    raise AttributeError(name)
