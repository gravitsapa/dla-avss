from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BestPermutationLoss(nn.Module, ABC):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        s1: torch.Tensor,
        s1_length: torch.Tensor,
        s2: torch.Tensor,
        s2_length: torch.Tensor,
        prediction1: torch.Tensor,
        prediction2: torch.Tensor,
        **batch,
    ) -> dict:
        p1_loss = (
            self._single_loss(s1, s1_length, prediction1)
            + self._single_loss(s2, s2_length, prediction2)
        ) / 2

        p2_loss = (
            self._single_loss(s1, s1_length, prediction2)
            + self._single_loss(s2, s2_length, prediction1)
        ) / 2

        return {"loss": torch.minimum(p1_loss, p2_loss).mean()}

    @abstractmethod
    def _single_loss(
        self,
        targets: torch.Tensor,
        targets_lengths: torch.Tensor,
        predictions: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError()
