import torch
from torch import Tensor, nn


class LayerScale(nn.Module):
    def __init__(
        self, channels: int, init: float = 1e-4, channel_last: bool = False
    ) -> None:
        super().__init__()
        shape: tuple[int, ...] = (channels,) if channel_last else (1, channels, 1)
        self.scale: nn.Parameter = nn.Parameter(torch.full(shape, init))

    def forward(self, x: Tensor) -> Tensor:
        return self.scale * x


class DConv(nn.Module):
    def __init__(
        self,
        channels: int,
        compress: int = 4,
        depth: int = 2,
        init: float = 1e-4,
    ) -> None:
        super().__init__()

        hidden: int = channels // compress

        self.layers: nn.ModuleList = nn.ModuleList()

        for index in range(depth):
            dilation: int = 2**index
            self.layers.append(
                nn.Sequential(
                    nn.Conv1d(
                        channels,
                        hidden,
                        kernel_size=3,
                        dilation=dilation,
                        padding=dilation,
                    ),
                    nn.GroupNorm(1, hidden),
                    nn.GELU(),
                    nn.Conv1d(hidden, 2 * channels, kernel_size=1),
                    nn.GroupNorm(1, 2 * channels),
                    nn.GLU(dim=1),
                    LayerScale(channels, init),
                )
            )

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = x + layer(x)
        return x
    
