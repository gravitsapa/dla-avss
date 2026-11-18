from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn


class BaseModel(nn.Module, ABC):
    """
    Base model that defines the contract
    """

    def __init__(
        self,
    ):
        super().__init__()

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info += f"\nAll parameters: {all_parameters}"
        result_info += f"\nTrainable parameters: {trainable_parameters}"

        return result_info

    @abstractmethod
    def forward(
        self,
        mix: Tensor,
        mix_length: Tensor,
        mix_spectrogram: Tensor,
        mix_spectrogram_length: Tensor,
        mouth1: Tensor,
        mouth1_length: Tensor,
        mouth2: Tensor,
        mouth2_length: Tensor,
        **batch,
    ) -> dict:
        raise NotImplementedError()
