import pytest
import torch
from src.coconut_cls.models.factory import classifier
from src.coconut_det.models.fasterrcnn import detector

@pytest.mark.parametrize('name',['mobilenet_v2','resnet50','resnet101'])
def test_classifier_forward(name):
    model=classifier(name,pretrained=False).eval()
    with torch.inference_mode():
        assert model(torch.zeros(1,3,768,768)).shape==(1,3)


def test_frcnn_forward():
    model=detector(768,pretrained=False).eval()
    with torch.inference_mode():
        pred=model([torch.zeros(3,768,768)])[0]
    assert pred['boxes'].shape[1]==4
