from torch import Tensor, nn

from .._transformer_helpers import create_2d_sin_embedding, create_sin_embedding


class _ViTStage(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.spatial_attn: nn.MultiheadAttention = nn.MultiheadAttention(
            dim, num_heads=8, dropout=dropout, batch_first=True
        )
        self.temporal_attn: nn.MultiheadAttention = nn.MultiheadAttention(
            dim, num_heads=8, dropout=dropout, batch_first=True
        )
        self.spatial_dropout: nn.Dropout = nn.Dropout(dropout)
        self.temporal_dropout: nn.Dropout = nn.Dropout(dropout)
        self.norm_spatial: nn.LayerNorm = nn.LayerNorm(dim)
        self.norm_temporal: nn.LayerNorm = nn.LayerNorm(dim)
        self.norm_ff: nn.LayerNorm = nn.LayerNorm(dim)
        self.feed_forward: nn.Sequential = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )
        self.downsample: nn.Conv2d = nn.Conv2d(
            dim, 2 * dim, kernel_size=3, stride=2, padding=1
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, frames, height, width, dim = x.shape

        spatial: Tensor = x.reshape(batch * frames, height * width, dim)
        normalized: Tensor = self.norm_spatial(spatial)
        spatial_update: Tensor = self.spatial_attn(
            normalized, normalized, normalized, need_weights=False
        )[0]
        spatial = spatial + self.spatial_dropout(spatial_update)
        x = spatial.reshape(batch, frames, height, width, dim)

        temporal: Tensor = x.permute(0, 2, 3, 1, 4).reshape(
            batch * height * width, frames, dim
        )
        normalized = self.norm_temporal(temporal)
        temporal_update: Tensor = self.temporal_attn(
            normalized, normalized, normalized, need_weights=False
        )[0]
        temporal = temporal + self.temporal_dropout(temporal_update)
        x = temporal.reshape(batch, height, width, frames, dim).permute(0, 3, 1, 2, 4)
        x = x + self.feed_forward(self.norm_ff(x))

        x = x.reshape(batch * frames, height, width, dim).permute(0, 3, 1, 2)
        x = self.downsample(x)
        height, width = x.shape[-2:]
        return x.permute(0, 2, 3, 1).reshape(batch, frames, height, width, 2 * dim)


class ViTEncoder(nn.Module):
    pos_embedding: Tensor

    def __init__(self, dropout: float = 0.2, dim: int = 64) -> None:
        super().__init__()
        self.dim: int = dim
        self.patch_embed: nn.Conv2d = nn.Conv2d(1, dim, kernel_size=16, stride=16)
        spatial_pos: Tensor = create_2d_sin_embedding(dim, 6, 6).permute(0, 2, 3, 1)
        temporal_pos: Tensor = create_sin_embedding(50, dim).reshape(1, 50, 1, 1, dim)
        self.register_buffer(
            "pos_embedding",
            spatial_pos.unsqueeze(1) + temporal_pos,
            persistent=False,
        )
        self.stages: nn.Sequential = nn.Sequential(
            _ViTStage(dim, dropout), _ViTStage(2 * dim, dropout)
        )

    def forward(self, mouths: Tensor) -> Tensor:
        batch: int = mouths.shape[0]
        x: Tensor = mouths.reshape(batch * 50, 1, 96, 96)
        x = x.float() / 255.0
        x = self.patch_embed(x)
        x = x.reshape(batch, 50, self.dim, 6, 6).permute(0, 1, 3, 4, 2)
        x = x + self.pos_embedding.to(dtype=x.dtype)
        x = self.stages(x)
        return x.flatten(1, 3)
