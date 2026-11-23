import math

import torch
from torch import Tensor, nn

from ._model_helpers import ispectro, spectro


class GRUDenoiser(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.n_fft: int = 512
        self.hop_length: int = 128
        self.input_projection: nn.Sequential = nn.Sequential(
            nn.Linear(257, 128),
            nn.GELU(),
        )
        self.gru: nn.GRU = nn.GRU(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.output_projection: nn.Linear = nn.Linear(256, 257)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.constant_(self.output_projection.bias, math.log(0.99 / 0.01))

    def forward(self, x: Tensor) -> Tensor:
        shape: tuple[int, ...] = x.shape
        length: int = shape[-1]
        x = x.reshape(-1, length)
        spectrum: Tensor = spectro(x, n_fft=self.n_fft, hop_length=self.hop_length)
        features: Tensor = torch.log1p(spectrum.abs()).transpose(1, 2)
        features = self.input_projection(features)
        features, _ = self.gru(features)
        mask: Tensor = torch.sigmoid(self.output_projection(features)).transpose(1, 2)
        output: Tensor = ispectro(
            spectrum * mask, hop_length=self.hop_length, length=length
        )
        return output.reshape(shape)
