from torchvision import transforms


class TransformFactory:

    MEAN = [
        0.485,
        0.456,
        0.406
    ]

    STD = [
        0.229,
        0.224,
        0.225
    ]

    @staticmethod
    def _resize_if_requested(image_size):
        # None = native pixels: do not resample the saved 1080x1080 crops.
        # Existing baseline configs with image_size=224 still work as before.
        if image_size is None:
            return []
        if not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("image_size must be a positive integer or null")
        return [transforms.Resize((image_size, image_size))]

    @classmethod
    def train(
        cls,
        image_size=None
    ):

        return transforms.Compose(cls._resize_if_requested(image_size) + [

            transforms.RandomHorizontalFlip(
                p=0.5
            ),

            transforms.RandomRotation(
                8
            ),

            transforms.ColorJitter(
                brightness=0.1,
                contrast=0.1
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                cls.MEAN,
                cls.STD
            )
        ])

    @classmethod
    def eval(
        cls,
        image_size=None
    ):

        return transforms.Compose(cls._resize_if_requested(image_size) + [

            transforms.ToTensor(),

            transforms.Normalize(
                cls.MEAN,
                cls.STD
            )
        ])