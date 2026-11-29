from pathlib import Path
import yaml


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


class Config:

    def __init__(self, path):

        self.path = Path(path)

        with open(
            self.path,
            "r",
            encoding="utf-8"
        ) as f:

            self.data = yaml.safe_load(f)


    def get(
        self,
        key,
        default=None
    ):

        return self.data.get(
            key,
            default
        )


def resolve_path(path):

    path = Path(path)

    if path.is_absolute():
        return path

    return (
        PROJECT_ROOT
        / path
    ).resolve()