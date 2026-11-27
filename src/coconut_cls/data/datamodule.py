import os
"""Load existing splits without rebalancing or rewriting images."""
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from src.coconut_core.baseline_config import ROOT, CLASSES, SPLITS
from .transforms import build_transform


def build_loaders(name,c,device):
    loaders={}
    for split in SPLITS:
        if split=='test' and not c['evaluate_test']:
            continue
        aug=split=='train' and c['classification_online_augmentation']
        ds=ImageFolder(ROOT/c['classification_root']/split, transform=build_transform(c['size'],aug))
        if tuple(ds.classes)!=CLASSES:
            raise ValueError(f'Unexpected classes in {split}: {ds.classes}')
        key = 'COCONUT_TRAIN_WORKERS' if split == 'train' else 'COCONUT_EVAL_WORKERS'
        workers = int(os.environ.get(key, c['workers']))
        print(f'DataLoader {split}: workers={workers}', flush=True)
        loaders[split]=DataLoader(ds,batch_size=c['batch'][name],shuffle=split=='train',
                                  num_workers=workers,
                                  pin_memory=device.type=='cuda',
                                  **({'prefetch_factor': 2} if workers > 0 else {}))
    return loaders


# Compatibility only: old checkpoints and historical callers.
def __getattr__(name):
    if name == 'CoconutDataModule':
        from .legacy_datamodule import CoconutDataModule
        return CoconutDataModule
    raise AttributeError(name)
