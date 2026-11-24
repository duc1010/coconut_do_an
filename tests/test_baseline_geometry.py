import pytest
from PIL import Image
from src.coconut_core.image_geometry import letterbox_image, map_xyxy, transform_yolo_labels
from src.coconut_core.baseline_config import ROOT, load_config


@pytest.mark.parametrize('dims,shape,pad', [((3024,4032),(576,768),(96,0)),((612,408),(768,512),(0,128)),((1080,1080),(768,768),(0,0))])
def test_geometry(dims,shape,pad):
    image=Image.new('RGB',dims,(20,30,40))
    square,g=letterbox_image(image,768)
    assert square.size==(768,768)
    assert (g['scaled_width'],g['scaled_height'])==shape
    assert (g['pad_left'],g['pad_top'])==pad
    box=(dims[0]*.2,dims[1]*.3,dims[0]*.6,dims[1]*.8)
    assert map_xyxy(map_xyxy(box,g),g,inverse=True)==pytest.approx(box)
    assert image.size==dims


def test_yolo_mapping():
    _,g=letterbox_image(Image.new('RGB',(612,408)),768)
    vals=transform_yolo_labels('0 .5 .5 .25 .5',g).split()
    assert list(map(float,vals))==pytest.approx([0,.5,.5,.25,1/3])


def test_config():
    c=load_config(ROOT/'configs/baseline/v1_768.yaml')
    assert c['size']==768 and c['epochs']==100
    smoke=load_config(ROOT/'configs/baseline/v1_smoke.yaml')
    assert smoke['epochs']==1 and not smoke['evaluate_test']
