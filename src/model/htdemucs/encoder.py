from torch import Tensor, nn
from torch.nn import functional as F

from .dconv import DConv


class Encoder(nn.Module):
    def __init__(
        self,
        chin: int,
        chout: int,
        kernel_size: int = 8,
        stride: int = 4,
        norm_groups: int = 1,
        freq: bool = True,
        context: int = 0,
        rewrite: bool = True,
        dconv_depth: int = 2,
        dconv_comp: int = 4,
        dconv_init: float = 1e-4,
        norm: bool = False,
    ) -> None:
        super().__init__()
        self.freq: bool = freq
        self.stride: int = stride
        padding: int = kernel_size // 4

        self.conv: nn.Conv1d | nn.Conv2d
        if freq:
            self.conv = nn.Conv2d(
                chin,
                chout,
                kernel_size=(kernel_size, 1),
                stride=(stride, 1),
                padding=(padding, 0),
            )
        else:
            self.conv = nn.Conv1d(
                chin,
                chout,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            )

        self.norm1: nn.GroupNorm | nn.Identity = (
            nn.GroupNorm(norm_groups, chout) if norm else nn.Identity()
        )
        self.dconv: DConv = DConv(
            chout, compress=dconv_comp, depth=dconv_depth, init=dconv_init
        )
        self.rewrite: nn.Conv1d | nn.Conv2d | None = None
        if rewrite:
            if freq:
                self.rewrite = nn.Conv2d(
                    chout,
                    2 * chout,
                    kernel_size=1 + 2 * context,
                    stride=1,
                    padding=context,
                )
            else:
                self.rewrite = nn.Conv1d(
                    chout,
                    2 * chout,
                    kernel_size=1 + 2 * context,
                    stride=1,
                    padding=context,
                )
            self.norm2: nn.GroupNorm | nn.Identity = (
                nn.GroupNorm(norm_groups, 2 * chout) if norm else nn.Identity()
            )

    def forward(self, x: Tensor) -> Tensor:
        if not self.freq:
            remainder: int = x.shape[-1] % self.stride
            if remainder:
                x = F.pad(x, (0, self.stride - remainder))

        y: Tensor = F.gelu(self.norm1(self.conv(x)))
        if self.freq:
            batch, channels, freqs, time = y.shape
            y = y.permute(0, 2, 1, 3).reshape(batch * freqs, channels, time)
            y = self.dconv(y)
            y = y.reshape(batch, freqs, channels, time).permute(0, 2, 1, 3)
        else:
            y = self.dconv(y)

        if self.rewrite is not None:
            y = F.glu(self.norm2(self.rewrite(y)), dim=1)
        return y
