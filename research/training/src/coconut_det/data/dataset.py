"""Read YOLO-format labels on a prepared square canvas for torchvision and evaluation."""
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from PIL import Image
from src.coconut_core.experiment_audit import detection_dirs, IMAGE_EXTS as EXT

class DetectionSet(Dataset):

    def __init__(self, root, split, augment=False):
        self.images_dir, self.labels_dir = detection_dirs(root, split)
        self.files = sorted((p for p in self.images_dir.iterdir() if p.suffix.lower() in EXT and p.is_file()))
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        p = self.files[i]
        with Image.open(p) as im:
            im = im.convert('RGB')
        w, h = im.size
        b = []
        for line in (self.labels_dir / (p.stem + '.txt')).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            c, x, y, bw, bh = map(float, line.split())
            assert c == 0
            b.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
        boxes = torch.tensor(b, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 0::2].clamp_(0, w)
        boxes[:, 1::2].clamp_(0, h)
        if self.augment and random.random() < 0.5:
            im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
        return (T.ToTensor()(im), {'boxes': boxes, 'labels': torch.ones(len(boxes), dtype=torch.long)})

def collate(batch):
    return tuple(zip(*batch))
