from torch import Tensor, nn
from torch.nn import functional as F

from .dconv import DConv


class Decoder(nn.Module):
    def __init__(
        self,
        chin: int,
        chout: int,
        last: bool = False,
        kernel_size: int = 8,
        stride: int = 4,
        norm_groups: int = 1,
        freq: bool = True,
        context: int = 1,
        rewrite: bool = True,
        dconv_depth: int = 2,
        dconv_comp: int = 4,
        dconv_init: float = 1e-4,
        norm: bool = False,
    ) -> None:
        super().__init__()
        self.freq: bool = freq
        self.last: bool = last
        self.pad: int = kernel_size // 4

        self.conv_tr: nn.ConvTranspose1d | nn.ConvTranspose2d
        if freq:
            self.conv_tr = nn.ConvTranspose2d(
                chin,
                chout,
                kernel_size=(kernel_size, 1),
                stride=(stride, 1),
            )
        else:
            self.conv_tr = nn.ConvTranspose1d(
                chin,
                chout,
                kernel_size=kernel_size,
                stride=stride,
            )

        self.norm2: nn.GroupNorm | nn.Identity = (
            nn.GroupNorm(norm_groups, chout) if norm else nn.Identity()
        )
        self.rewrite: nn.Conv1d | nn.Conv2d | None = None
        if rewrite:
            if freq:
                self.rewrite = nn.Conv2d(
                    chin,
                    2 * chin,
                    kernel_size=1 + 2 * context,
                    stride=1,
                    padding=context,
                )
            else:
                self.rewrite = nn.Conv1d(
                    chin,
                    2 * chin,
                    kernel_size=1 + 2 * context,
                    stride=1,
                    padding=context,
                )
            self.norm1: nn.GroupNorm | nn.Identity = (
                nn.GroupNorm(norm_groups, 2 * chin) if norm else nn.Identity()
            )

        self.dconv: DConv = DConv(
            chin, compress=dconv_comp, depth=dconv_depth, init=dconv_init
        )

    def forward(self, x: Tensor, skip: Tensor, length: int) -> Tensor:
        y: Tensor = x + skip
        if self.rewrite is not None:
            y = F.glu(self.norm1(self.rewrite(y)), dim=1)

        if self.freq:
            batch, channels, freqs, time = y.shape
            y = y.permute(0, 2, 1, 3).reshape(batch * freqs, channels, time)
            y = self.dconv(y)
            y = y.reshape(batch, freqs, channels, time).permute(0, 2, 1, 3)
        else:
            y = self.dconv(y)

        z: Tensor = self.norm2(self.conv_tr(y))
        if self.freq:
            if self.pad:
                z = z[..., self.pad : -self.pad, :]
        else:
            z = z[..., self.pad : self.pad + length]
            assert z.shape[-1] == length, (z.shape[-1], length)

        if not self.last:
            z = F.gelu(z)
        return z
