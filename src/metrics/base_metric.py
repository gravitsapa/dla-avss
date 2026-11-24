from abc import ABC, abstractmethod


class BaseMetric(ABC):
    """
    Base class for all metrics
    """

    def __init__(self, name=None, **kwargs):
        self.name = name if name is not None else type(self).__name__

    @abstractmethod
    def __call__(self, **batch) -> dict:
        raise NotImplementedError()

    @abstractmethod
    def avg_type(self) -> str:
        raise NotImplementedError()

    def inference_only(self) -> bool:
        return False

    def needs_ground_true(self) -> bool:
        return True
