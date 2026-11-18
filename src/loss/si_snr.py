import torch
from torchmetrics.functional.audio import scale_invariant_signal_noise_ratio

from src.loss.base import BestPermutationLoss


class SI_SNR(BestPermutationLoss):
    def __init__(self):
        super().__init__()

    def _single_loss(
        self,
        targets: torch.Tensor,
        targets_lengths: torch.Tensor,
        predictions: torch.Tensor,
    ) -> torch.Tensor:
        scores = [
            scale_invariant_signal_noise_ratio(
                predictions[i, :, :length],
                targets[i, :, :length],
            ).mean()
            for i, length in enumerate(targets_lengths.tolist())
        ]

        loss = -torch.stack(scores)
        return loss
