import torch
from torch import Tensor, nn

from src.model.base_model import BaseModel


class Dummy(BaseModel):
    def __init__(self, hidden_channels: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, 2, kernel_size=3, padding=1),
        )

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
        predictions = self.net(mix)
        lengths = torch.as_tensor(mix_length, device=mix.device)
        valid = (
            torch.arange(mix.shape[-1], device=mix.device)[None, :] < lengths[:, None]
        )
        predictions = predictions * valid[:, None, :]
        return {
            "prediction1": predictions[:, 0:1, :],
            "prediction2": predictions[:, 1:2, :],
        }
