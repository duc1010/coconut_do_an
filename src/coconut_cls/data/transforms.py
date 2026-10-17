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

    @classmethod
    def train(
        cls,
        image_size
    ):

        return transforms.Compose([

            transforms.Resize(
                (image_size, image_size)
            ),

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
        image_size
    ):

        return transforms.Compose([

            transforms.Resize(
                (image_size, image_size)
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                cls.MEAN,
                cls.STD
            )
        ])