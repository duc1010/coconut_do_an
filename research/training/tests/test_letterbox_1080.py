"""1080 square, full-scene, undistorted Detection + native Classification tests."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import pytest

from src.coconut_det.training.letterbox_1080 import (
    letterbox_geometry, letterbox_image, transform_yolo_labels,
    inspect_full_scene, prepare_letterbox_cache,
)


def _split(root: Path, split: str, dimensions):
    image_dir, label_dir = root / split / 'images', root / split / 'labels'
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    image = Image.new('RGB', dimensions, (30, 60, 90))
    image.save(image_dir / 'sample.png')
    (label_dir/'sample.txt').write_text('0 0.5 0.5 0.25 0.5\n', encoding='utf-8')
    return image_dir / 'sample.png'


def test_full_scene_letterbox_preserves_geometry():
    image = Image.new('RGB', (1920, 1080), (40, 70, 100))
    square, geo = letterbox_image(image, 1080)
    assert square.size == (1080, 1080)
    assert (geo['scaled_width'], geo['scaled_height']) == (1080, 608)
    assert geo['pad_top'] == 236
    px = np.asarray(square)
    assert (px[0, 0] == (114, 114, 114)).all()
    assert (px[236:844, :, :] == (40, 70, 100)).all()
    assert abs(geo['scale_x']-geo['scale_y']) < 0.001
    assert px[300, 500].tolist() == [40, 70, 100]


def test_labels_mapped_with_same_transform_and_not_cropped():
    geo = letterbox_geometry(1920,1080,1080)
    result = transform_yolo_labels('0 0.5 0.5 0.25 0.5\n', geo).strip().split()
    assert result[0] == '0'
    x,y,bw,bh = list(map(float,result[1:]))
    assert x == pytest.approx(0.5, abs=1e-6)
    assert y == pytest.approx(0.5, abs=1e-6)
    assert bw == pytest.approx(0.25, abs=1e-6)
    assert bh == pytest.approx(0.5 * 608/1080, abs=1e-6)


def test_vertical_image_not_stretched():
    _, geo = letterbox_image(Image.new('RGB',(3024,4032)),1080)
    assert geo['scaled_height'] == 1080
    assert geo['scaled_width'] == 810
    assert geo['pad_left'] == 135


def test_cache_same_image_count_and_original_untouched(tmp_path):
    source = tmp_path / 'data' / 'v4'
    files = {
        'train':_split(source,'train',(192,108)),
        'val':_split(source,'val',(45,90)),
        'test':_split(source,'test',(108,108)),
    }
    originals = {k:p.read_bytes() for k,p in files.items()}
    report = inspect_full_scene(source,1080)
    assert all(report[s]['output_images'] == 1 for s in files)
    cache = tmp_path / 'runs' / '_letterbox_1080_cache'
    prepare_letterbox_cache(source,cache,1080)
    prepare_letterbox_cache(source,cache,1080) # resume is idempotent
    for split,p in files.items():
        assert p.read_bytes() == originals[split]
        with Image.open(cache/split/'images'/'sample.png') as new:
            assert new.size == (1080,1080)
        assert (cache/split/'labels'/'sample.txt').is_file()
    with pytest.raises(RuntimeError, match='Stale cache'):
        prepare_letterbox_cache(source,cache,960)


def test_native_classification_1080_is_not_resized():
    from src.coconut_cls.data.transforms import TransformFactory
    assert not any('Resize' in str(x) for x in TransformFactory.eval(None).transforms)
    image=Image.new('RGB',(1080,1080),(45,45,45))
    tensor=TransformFactory.eval(None)(image)
    assert tuple(tensor.shape)==(3,1080,1080)
