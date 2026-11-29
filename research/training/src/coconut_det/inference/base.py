from abc import ABC, abstractmethod


class BaseDetector(ABC):

    @abstractmethod
    def predict(
        self,
        frame,
        frame_index
    ):

        pass