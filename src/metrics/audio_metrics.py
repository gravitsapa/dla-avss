from abc import abstractmethod
from collections.abc import Sequence

import torch
from torchmetrics.functional.audio import (
    scale_invariant_signal_noise_ratio,
    signal_distortion_ratio,
)
from torchmetrics.functional.audio.pesq import perceptual_evaluation_speech_quality
from torchmetrics.functional.audio.stoi import short_time_objective_intelligibility

from src.metrics.base_metric import BaseMetric


class BestPermutationMetric(BaseMetric):
    requires_mix = False

    def avg_type(self) -> str:
        return "mean"

    @torch.no_grad()
    def __call__(
        self,
        *,
        s1: torch.Tensor,
        s1_length: torch.Tensor | Sequence[int],
        s2: torch.Tensor,
        s2_length: torch.Tensor | Sequence[int],
        prediction1: torch.Tensor,
        prediction2: torch.Tensor,
        mix: torch.Tensor,
        **batch,
    ) -> dict:
        scores = []
        for i, (length1, length2) in enumerate(zip(s1_length, s2_length, strict=True)):
            lengths = (int(length1), int(length2))

            def score(s, prediction, length):
                return self._score(mix, s, prediction, length, i)

            direct = (
                score(s1, prediction1, lengths[0]) + score(s2, prediction2, lengths[1])
            ) / 2
            swapped = (
                score(s1, prediction2, lengths[0]) + score(s2, prediction1, lengths[1])
            ) / 2
            scores.append(torch.maximum(direct, swapped).item())

        return {"numerator": sum(scores), "denominator": len(scores)}

    def _score(self, mix, target, prediction, length, i):
        value = self._single_metric(prediction[i, :, :length], target[i, :, :length])
        if self.requires_mix:
            value = value - self._single_metric(
                mix[i, :, :length], target[i, :, :length]
            )
        return value

    @abstractmethod
    def _single_metric(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError


class SI_SNRi(BestPermutationMetric):
    requires_mix = True

    def _single_metric(self, prediction, target):
        return scale_invariant_signal_noise_ratio(prediction, target).mean()


class SDRi(BestPermutationMetric):
    requires_mix = True

    def __init__(self, filter_length: int, zero_mean: bool, **kwargs):
        super().__init__(**kwargs)
        self.filter_length = filter_length
        self.zero_mean = zero_mean

    def _single_metric(self, prediction, target):
        return signal_distortion_ratio(
            prediction,
            target,
            filter_length=self.filter_length,
            zero_mean=self.zero_mean,
        ).mean()


class PESQ(BestPermutationMetric):
    def __init__(self, sample_rate: int, mode: str = "wb", **kwargs):
        super().__init__(**kwargs)
        if mode not in {"wb", "nb"} or sample_rate not in {8000, 16000}:
            raise ValueError("PESQ requires mode wb/nb and sample rate 8000/16000")
        if mode == "wb" and sample_rate != 16000:
            raise ValueError("Wideband PESQ requires 16000 Hz")
        self.sample_rate = sample_rate
        self.mode = mode

    def inference_only(self) -> bool:
        return True

    def _single_metric(self, prediction, target):
        return perceptual_evaluation_speech_quality(
            prediction.cpu(), target.cpu(), fs=self.sample_rate, mode=self.mode
        ).mean()


class STOI(BestPermutationMetric):
    def __init__(self, sample_rate: int, extended: bool, **kwargs):
        super().__init__(**kwargs)

        self.sample_rate = sample_rate
        self.extended = extended

    def inference_only(self) -> bool:
        return True

    def _single_metric(self, prediction, target):
        return short_time_objective_intelligibility(
            prediction.cpu(), target.cpu(), fs=self.sample_rate, extended=self.extended
        ).mean()
