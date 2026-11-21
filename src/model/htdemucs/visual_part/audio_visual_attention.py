from torch import Tensor, nn
from torch.nn import functional as F


class AudioVisualAttention(nn.Module):
    def __init__(
        self, dim: int = 384, num_heads: int = 8, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.num_heads: int = num_heads
        self.head_dim: int = dim // num_heads
        self.norm_audio: nn.LayerNorm = nn.LayerNorm(dim)
        self.norm_video: nn.LayerNorm = nn.LayerNorm(dim)
        self.q_proj: nn.Linear = nn.Linear(dim, dim)
        self.k_proj: nn.Linear = nn.Linear(dim, dim)
        self.v_proj: nn.Linear = nn.Linear(dim, dim)
        self.out_proj: nn.Linear = nn.Linear(dim, dim)
        self.output_dropout: nn.Dropout = nn.Dropout(dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        batch, tokens, _ = x.shape
        return x.reshape(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def _attend(self, query: Tensor, video: Tensor) -> Tensor:
        video = self.norm_video(video)
        key: Tensor = self._split_heads(self.k_proj(video))
        value: Tensor = self._split_heads(self.v_proj(video))
        update: Tensor = F.scaled_dot_product_attention(query, key, value)
        update = update.transpose(1, 2).flatten(2)
        return self.out_proj(update)

    def forward(self, audio: Tensor, video1: Tensor, video2: Tensor) -> Tensor:
        original_shape: tuple[int, ...] = audio.shape
        audio = audio.flatten(2).transpose(1, 2)
        query: Tensor = self._split_heads(self.q_proj(self.norm_audio(audio)))
        update1: Tensor = self._attend(query, video1)
        update2: Tensor = self._attend(query, video2)
        audio = audio + self.output_dropout(update1 + update2)
        return audio.transpose(1, 2).reshape(original_shape)
