from torch import Tensor, nn

from ._transformer_helpers import (
    CrossTransformerEncoderLayer,
    MyTransformerEncoderLayer,
    create_2d_sin_embedding,
    create_sin_embedding,
)


class CrossTransformerEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_scale: float = 4.0,
        num_heads: int = 8,
        num_layers: int = 5,
        dropout: float = 0.0,
        max_period: float = 10000.0,
        weight_pos_embed: float = 1.0,
    ) -> None:
        super().__init__()
        hidden_dim: int = int(dim * hidden_scale)
        self.num_layers: int = num_layers
        self.max_period: float = max_period
        self.weight_pos_embed: float = weight_pos_embed
        self.norm_in: nn.LayerNorm = nn.LayerNorm(dim)
        self.norm_in_t: nn.LayerNorm = nn.LayerNorm(dim)

        def make_layer(
            cross: bool,
        ) -> MyTransformerEncoderLayer | CrossTransformerEncoderLayer:
            layer_class = (
                CrossTransformerEncoderLayer if cross else MyTransformerEncoderLayer
            )
            return layer_class(
                d_model=dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim,
                dropout=dropout,
            )

        self.layers: nn.ModuleList = nn.ModuleList()
        self.layers_t: nn.ModuleList = nn.ModuleList()
        for index in range(num_layers):
            cross: bool = index % 2 == 1
            self.layers.append(make_layer(cross))
            self.layers_t.append(make_layer(cross))

    def forward(self, x: Tensor, xt: Tensor) -> tuple[Tensor, Tensor]:
        batch, channels, freqs, frames = x.shape
        pos_emb_2d: Tensor = create_2d_sin_embedding(
            channels, freqs, frames, device=x.device, max_period=self.max_period
        ).to(dtype=x.dtype)
        pos_emb_2d = pos_emb_2d.permute(0, 3, 2, 1).flatten(1, 2)
        x = x.permute(0, 3, 2, 1).flatten(1, 2)
        x = self.norm_in(x) + self.weight_pos_embed * pos_emb_2d

        xt = xt.transpose(1, 2)
        pos_emb: Tensor = create_sin_embedding(
            xt.shape[1], channels, device=xt.device, max_period=self.max_period
        ).transpose(0, 1).to(dtype=xt.dtype)
        xt = self.norm_in_t(xt) + self.weight_pos_embed * pos_emb

        for index in range(self.num_layers):
            if index % 2 == 0:
                x = self.layers[index](x)
                xt = self.layers_t[index](xt)
            else:
                old_x: Tensor = x
                x = self.layers[index](x, xt)
                xt = self.layers_t[index](xt, old_x)

        x = x.reshape(batch, frames, freqs, channels).permute(0, 3, 2, 1)
        xt = xt.transpose(1, 2)
        return x, xt
