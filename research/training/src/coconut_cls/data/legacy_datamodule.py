from pathlib import Path
from collections import Counter

from torch.utils.data import DataLoader
from torchvision import datasets

from .transforms import TransformFactory


class CoconutDataModule:

    def __init__(
        self,
        data_dir,
        image_size=None,
        batch_size=8,
        num_workers=0
    ):

        self.data_dir = Path(
            data_dir
        )

        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers

        self._setup_datasets()

    def _setup_datasets(self):

        train_transform = TransformFactory.train(
            self.image_size
        )

        eval_transform = TransformFactory.eval(
            self.image_size
        )

        self.train_dataset = datasets.ImageFolder(
            self.data_dir / "train",
            transform=train_transform
        )

        self.val_dataset = datasets.ImageFolder(
            self.data_dir / "val",
            transform=eval_transform
        )

        self.test_dataset = datasets.ImageFolder(
            self.data_dir / "test",
            transform=eval_transform
        )

    @property
    def class_names(self):

        return self.train_dataset.classes

    @property
    def class_to_idx(self):

        return self.train_dataset.class_to_idx

    def train_loader(self):

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def val_loader(self):

        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def test_loader(self):

        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def get_class_counts(self):

        labels = [
            label
            for _, label in self.train_dataset.samples
        ]

        counter = Counter(
            labels
        )

        counts = []

        for class_index in range(
            len(self.class_names)
        ):

            counts.append(
                counter[class_index]
            )

        return counts

    def get_class_weights(self):

        counts = self.get_class_counts()

        total_samples = sum(
            counts
        )

        num_classes = len(
            counts
        )

        weights = []

        for count in counts:

            weight = (
                total_samples
                /
                (
                    num_classes
                    * count
                )
            )

            weights.append(
                weight
            )

        return weights