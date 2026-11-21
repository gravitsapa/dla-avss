import torch
from torch import Tensor, nn


class ScaledEmbedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        scale: float = 10.0,
    ) -> None:
        super().__init__()
        self.scale: float = scale
        self.embedding: nn.Embedding = nn.Embedding(num_embeddings, embedding_dim)
        with torch.no_grad():
            weight: Tensor = self.embedding.weight
            positions: Tensor = torch.arange(
                1, num_embeddings + 1, device=weight.device, dtype=weight.dtype
            )
            weight.copy_(weight.cumsum(dim=0) / positions.sqrt()[:, None])
            weight /= self.scale

    @property
    def weight(self) -> Tensor:
        return self.embedding.weight * self.scale

    def forward(self, x: Tensor) -> Tensor:
        return self.embedding(x) * self.scale


def spectro(x: Tensor, n_fft: int = 4096, hop_length: int | None = None) -> Tensor:
    shape: tuple[int, ...] = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    if hop_length is None:
        hop_length = n_fft // 4
    window: Tensor = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
    z: Tensor = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        win_length=n_fft,
        normalized=True,
        center=True,
        return_complex=True,
        pad_mode="reflect",
    )
    return z.reshape(*shape, z.shape[-2], z.shape[-1])


def ispectro(
    z: Tensor, hop_length: int | None = None, length: int | None = None
) -> Tensor:
    shape: tuple[int, ...] = z.shape[:-2]
    freqs: int = z.shape[-2]
    n_fft: int = 2 * (freqs - 1)
    z = z.reshape(-1, freqs, z.shape[-1])
    if hop_length is None:
        hop_length = n_fft // 4
    window: Tensor = torch.hann_window(n_fft, device=z.device, dtype=z.real.dtype)
    x: Tensor = torch.istft(
        z,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        win_length=n_fft,
        normalized=True,
        length=length,
        center=True,
    )
    return x.reshape(*shape, x.shape[-1])
