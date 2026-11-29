from pathlib import Path
import yaml


class Config:

    def __init__(
        self,
        path
    ):

        path = Path(path)

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            self.data = yaml.safe_load(
                file
            )


    def __getitem__(
        self,
        key
    ):

        return self.data[key]


    def get(
        self,
        key,
        default=None
    ):

        return self.data.get(
            key,
            default
        )