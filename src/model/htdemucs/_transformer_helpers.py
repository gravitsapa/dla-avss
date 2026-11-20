import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .dconv import LayerScale


def create_sin_embedding(
    length: int,
    dim: int,
    device: torch.device | str = "cpu",
    max_period: float = 10000.0,
) -> Tensor:
    half_dim: int = dim // 2
    positions: Tensor = torch.arange(
        length, device=device, dtype=torch.float32
    ).reshape(length, 1, 1)
    indices: Tensor = torch.arange(
        half_dim, device=device, dtype=torch.float32
    ).reshape(1, 1, half_dim)
    phases: Tensor = positions / (max_period ** (indices / (half_dim - 1)))
    return torch.cat((torch.cos(phases), torch.sin(phases)), dim=-1)


def create_2d_sin_embedding(
    dim: int,
    height: int,
    width: int,
    device: torch.device | str = "cpu",
    max_period: float = 10000.0,
) -> Tensor:
    half_dim: int = dim // 2
    quarter_dim: int = dim // 4
    indices: Tensor = torch.arange(
        quarter_dim, device=device, dtype=torch.float32
    )
    divisors: Tensor = max_period ** (indices / max(quarter_dim - 1, 1))
    height_phases: Tensor = (
        torch.arange(height, device=device, dtype=torch.float32)[:, None]
        / divisors[None, :]
    )
    width_phases: Tensor = (
        torch.arange(width, device=device, dtype=torch.float32)[:, None]
        / divisors[None, :]
    )
    embedding: Tensor = torch.empty(
        1, dim, height, width, device=device, dtype=torch.float32
    )
    embedding[0, :half_dim:2] = torch.sin(width_phases).T[:, None, :]
    embedding[0, 1:half_dim:2] = torch.cos(width_phases).T[:, None, :]
    embedding[0, half_dim::2] = torch.sin(height_phases).T[:, :, None]
    embedding[0, half_dim + 1 :: 2] = torch.cos(height_phases).T[:, :, None]
    return embedding


class MyGroupNorm(nn.GroupNorm):
    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__(num_groups=1, num_channels=channels, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class MyTransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int | None = None,
        dropout: float = 0.0,
        layer_norm_eps: float = 1e-5,
        init_values: float = 1e-4,
    ) -> None:
        super().__init__()
        hidden_dim: int = 4 * d_model if dim_feedforward is None else dim_feedforward
        self.self_attn: nn.MultiheadAttention = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1: nn.Linear = nn.Linear(d_model, hidden_dim)
        self.dropout: nn.Dropout = nn.Dropout(dropout)
        self.linear2: nn.Linear = nn.Linear(hidden_dim, d_model)
        self.norm1: nn.LayerNorm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2: nn.LayerNorm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.gamma_1: LayerScale = LayerScale(d_model, init_values, channel_last=True)
        self.gamma_2: LayerScale = LayerScale(d_model, init_values, channel_last=True)
        self.norm_out: MyGroupNorm = MyGroupNorm(d_model, eps=layer_norm_eps)
        self.dropout1: nn.Dropout = nn.Dropout(dropout)
        self.dropout2: nn.Dropout = nn.Dropout(dropout)

    def forward(self, src: Tensor) -> Tensor:
        x: Tensor = src + self.gamma_1(self._sa_block(self.norm1(src)))
        x = x + self.gamma_2(self._ff_block(self.norm2(x)))
        return self.norm_out(x)

    def _sa_block(self, x: Tensor) -> Tensor:
        x = self.self_attn(x, x, x, need_weights=False)[0]
        return self.dropout1(x)

    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(F.gelu(self.linear1(x))))
        return self.dropout2(x)


class CrossTransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int | None = None,
        dropout: float = 0.0,
        layer_norm_eps: float = 1e-5,
        init_values: float = 1e-4,
    ) -> None:
        super().__init__()
        hidden_dim: int = 4 * d_model if dim_feedforward is None else dim_feedforward
        self.cross_attn: nn.MultiheadAttention = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1: nn.Linear = nn.Linear(d_model, hidden_dim)
        self.dropout: nn.Dropout = nn.Dropout(dropout)
        self.linear2: nn.Linear = nn.Linear(hidden_dim, d_model)
        self.norm1: nn.LayerNorm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2: nn.LayerNorm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3: nn.LayerNorm = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.gamma_1: LayerScale = LayerScale(d_model, init_values, channel_last=True)
        self.gamma_2: LayerScale = LayerScale(d_model, init_values, channel_last=True)
        self.norm_out: MyGroupNorm = MyGroupNorm(d_model, eps=layer_norm_eps)
        self.dropout1: nn.Dropout = nn.Dropout(dropout)
        self.dropout2: nn.Dropout = nn.Dropout(dropout)

    def forward(self, q: Tensor, k: Tensor) -> Tensor:
        x: Tensor = q + self.gamma_1(self._ca_block(self.norm1(q), self.norm2(k)))
        x = x + self.gamma_2(self._ff_block(self.norm3(x)))
        return self.norm_out(x)

    def _ca_block(self, q: Tensor, k: Tensor) -> Tensor:
        x: Tensor = self.cross_attn(q, k, k, need_weights=False)[0]
        return self.dropout1(x)

    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(F.gelu(self.linear1(x))))
        return self.dropout2(x)
