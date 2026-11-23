import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._model_helpers import ScaledEmbedding, ispectro, spectro
from .decoder import Decoder
from .denoiser import GRUDenoiser
from .encoder import Encoder
from .transformer import CrossTransformerEncoder
from .visual_part.audio_visual_attention import AudioVisualAttention
from .visual_part.vit import ViTEncoder


class HTDemucs(nn.Module):
    def __init__(
        self,
        sources: list[str],
        audio_channels: int = 1,
        channels: int = 32,
        dropout: float = 0.2,
        dconv_comp: int = 8,
        denoiser: GRUDenoiser | None = None,
    ) -> None:
        super().__init__()
        self.sources: list[str] = list(sources)
        self.audio_channels: int = audio_channels
        self.channels: int = channels
        self.depth: int = 4
        self.nfft: int = 4096
        self.hop_length: int = self.nfft // 4
        self.freq_emb_scale: float = 0.2
        self.emb_scale: float = 10.0

        self.encoder: nn.ModuleList = nn.ModuleList()
        self.decoder: nn.ModuleList = nn.ModuleList()
        self.tencoder: nn.ModuleList = nn.ModuleList()
        self.tdecoder: nn.ModuleList = nn.ModuleList()

        def make_encoder(chin: int, chout: int, freq: bool) -> Encoder:
            return Encoder(
                chin,
                chout,
                freq=freq,
                dconv_comp=dconv_comp,
                dconv_init=1e-3,
            )

        def make_decoder(chin: int, chout: int, freq: bool, last: bool) -> Decoder:
            return Decoder(
                chin,
                chout,
                freq=freq,
                last=last,
                dconv_comp=dconv_comp,
                dconv_init=1e-3,
            )

        chin: int = audio_channels
        chin_z: int = 2 * audio_channels
        chout: int = channels
        for index in range(self.depth):
            self.encoder.append(make_encoder(chin_z, chout, freq=True))
            self.tencoder.append(make_encoder(chin, chout, freq=False))
            last: bool = index == 0
            source_channels: int = len(self.sources) if last else 1
            self.decoder.insert(
                0,
                make_decoder(chout, chin_z * source_channels, freq=True, last=last),
            )
            self.tdecoder.insert(
                0,
                make_decoder(chout, chin * source_channels, freq=False, last=last),
            )
            chin = chout
            chin_z = chout
            chout *= 2

        self.freq_emb: ScaledEmbedding = ScaledEmbedding(
            self.nfft // 2 // 4, channels, scale=self.emb_scale
        )

        self.dropout_z: nn.Dropout = nn.Dropout(dropout)
        self.dropout_t: nn.Dropout = nn.Dropout(dropout)
        self.crosstransformer: CrossTransformerEncoder = CrossTransformerEncoder(
            dim=chin, num_layers=3, hidden_scale=2.0, dropout=dropout
        )
        self.visual_encoder: ViTEncoder = ViTEncoder(
            dim=chin // 4, dropout=dropout
        )
        self.visual_before_z: AudioVisualAttention = AudioVisualAttention(
            dim=chin, dropout=dropout
        )
        self.visual_before_t: AudioVisualAttention = AudioVisualAttention(
            dim=chin, dropout=dropout
        )
        self.visual_after_z: AudioVisualAttention = AudioVisualAttention(
            dim=chin, dropout=dropout
        )
        self.visual_after_t: AudioVisualAttention = AudioVisualAttention(
            dim=chin, dropout=dropout
        )
        self.denoiser: GRUDenoiser | None = denoiser

    def _spec(self, x: Tensor) -> Tensor:
        length: int = x.shape[-1]
        frames: int = (length + self.hop_length - 1) // self.hop_length
        pad: int = self.hop_length // 2 * 3
        padding: tuple[int, int] = (
            pad,
            pad + frames * self.hop_length - length,
        )
        x = F.pad(x, padding, mode="reflect")
        z: Tensor = spectro(x, self.nfft, self.hop_length)[..., :-1, :]
        return z[..., 2 : 2 + frames]

    def _ispec(self, z: Tensor, length: int) -> Tensor:
        z = F.pad(z, (0, 0, 0, 1))
        z = F.pad(z, (2, 2))
        pad: int = self.hop_length // 2 * 3
        frames: int = (length + self.hop_length - 1) // self.hop_length
        padded_length: int = frames * self.hop_length + 2 * pad
        x: Tensor = ispectro(z, self.hop_length, length=padded_length)
        return x[..., pad : pad + length]

    def _magnitude(self, z: Tensor) -> Tensor:
        batch, channels, freqs, frames = z.shape
        m: Tensor = torch.view_as_real(z).permute(0, 1, 4, 2, 3)
        return m.reshape(batch, 2 * channels, freqs, frames)

    def _mask(self, m: Tensor) -> Tensor:
        batch, sources, channels, freqs, frames = m.shape
        out: Tensor = m.reshape(batch, sources, channels // 2, 2, freqs, frames)
        out = out.permute(0, 1, 2, 4, 5, 3).contiguous()
        return torch.view_as_complex(out)

    def forward(
        self, mix: Tensor, mouth1: Tensor, mouth2: Tensor, **batch: object
    ) -> dict[str, Tensor]:
        length: int = mix.shape[-1]
        x: Tensor = self._magnitude(self._spec(mix))
        batch, channels, freqs, frames = x.shape
        std, mean = torch.std_mean(x, dim=(1, 2, 3), keepdim=True)
        x = (x - mean) / (std + 1e-5)

        std_t, mean_t = torch.std_mean(mix, dim=(1, 2), keepdim=True)
        xt: Tensor = (mix - mean_t) / (std_t + 1e-5)

        saved: list[Tensor] = []
        saved_t: list[Tensor] = []
        lengths_t: list[int] = []
        for index, (encode, encode_t) in enumerate(zip(self.encoder, self.tencoder)):
            lengths_t.append(xt.shape[-1])
            xt = encode_t(xt)
            saved_t.append(xt)

            x = encode(x)
            if index == 0:
                positions: Tensor = torch.arange(x.shape[-2], device=x.device)
                embedding: Tensor = self.freq_emb(positions)
                x = x + self.freq_emb_scale * embedding.T[None, :, :, None]
            saved.append(x)

        x = self.dropout_z(x)
        xt = self.dropout_t(xt)

        video1: Tensor = self.visual_encoder(mouth1)
        video2: Tensor = self.visual_encoder(mouth2)

        x = self.visual_before_z(x, video1, video2)
        xt = self.visual_before_t(xt, video1, video2)
        x, xt = self.crosstransformer(x, xt)
        x = self.visual_after_z(x, video1, video2)
        xt = self.visual_after_t(xt, video1, video2)

        for decode, decode_t in zip(self.decoder, self.tdecoder):
            x = decode(x, saved.pop(), frames)
            xt = decode_t(xt, saved_t.pop(), lengths_t.pop())

        sources: int = len(self.sources)
        x = x.reshape(batch, sources, channels, freqs, frames)
        x = x * std[:, None] + mean[:, None]
        x = self._ispec(self._mask(x), length)

        xt = xt.reshape(batch, sources, self.audio_channels, length)
        xt = xt * std_t[:, None] + mean_t[:, None]
        prediction: Tensor = x + xt
        if self.denoiser is not None:
            prediction = self.denoiser(prediction)
        return {
            "prediction1": prediction[:, 0],
            "prediction2": prediction[:, 1],
        }
