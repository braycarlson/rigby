# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "numpy<2",
#     "torch==2.0.1",
#     "torchaudio==2.0.2",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchaudio = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
import errno
import os
import sys
import wave
from pathlib import Path

import numpy
import torch
import torchaudio
from torch import nn
from torch.nn import functional

root = Path(__file__).resolve().parent.parent
checkpoint_path = root / 'models' / 'xvc.pt'
fixture_directory = root / 'src' / 'engine' / 'fixtures' / 'conversion'
rate = 16000
window_samples = 38400
history_samples = 34560
hop_samples = 1920
overlap_samples = 320
kept_samples = hop_samples + overlap_samples
latent_hop = 1280
clip_samples = 51200
source_samples = 38400
window_steps = (0, 18)
crop_frames = 96
fbank_stride = 13
mel_stride = 11
condition_stride = 41
modulation_stride = 7
log_mel_stride = 13
mel_shift = 50
noise_decibels = 30.0
pooled_stride = 13
channel_stride = 61
unused_prefixes = (
    'acoustic_quantizer.cluster_size',
    'semantic_decoder.',
    'semantic_encoder.encoder.ema_',
    'semantic_encoder.encoder.embed_positions2.',
    'speaker_predictor.',
)
vowels = (
    (730.0, 1090.0, 2440.0),
    (270.0, 2290.0, 3010.0),
    (300.0, 870.0, 2240.0),
    (530.0, 1840.0, 2480.0),
    (570.0, 840.0, 2410.0),
)


class AcousticEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block = nn.Sequential(
            NormedConv(1, outputs=64, kernel=7, padding=3),
            EncoderBlock(128, stride=2),
            EncoderBlock(256, stride=4),
            EncoderBlock(512, stride=5),
            EncoderBlock(1024, stride=8),
            Snake(1024),
            NormedConv(1024, outputs=1024, kernel=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == 1

        return self.block(x)


class Adapter(nn.Module):
    def __init__(self, inputs: int, *, dim: int, layers: int, ratios: tuple[int, int]) -> None:
        assert inputs > 0
        assert dim > 0
        assert layers > 0
        assert min(ratios) > 0

        super().__init__()
        self.linear = nn.Linear(dim, 1024)
        self.linear_pre = nn.Linear(inputs, dim)

        self.upsample = nn.Sequential(
            *[
                nn.Sequential(Sampling(dim, ratio=ratio), Backbone(dim, layers=2))
                for ratio in ratios
            ],
        )

        self.vocos_backbone = Backbone(dim, layers=layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == self.linear_pre.in_features

        x = self.linear_pre(x.transpose(1, 2))
        x = self.upsample(x).transpose(1, 2)
        x = self.vocos_backbone(x)

        return self.linear(x).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.k_proj = nn.Linear(1280, 1280, bias=False)
        self.out_proj = nn.Linear(1280, 1280)
        self.q_proj = nn.Linear(1280, 1280)
        self.v_proj = nn.Linear(1280, 1280)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        query = split(self.q_proj(x), 20)
        key = split(self.k_proj(x), 20)
        value = split(self.v_proj(x), 20)
        attended = functional.scaled_dot_product_attention(query, key, value)

        return self.out_proj(merged(attended))


class Backbone(nn.Module):
    def __init__(self, dim: int, *, layers: int) -> None:
        assert dim > 0
        assert layers > 0

        super().__init__()
        self.convnext = nn.ModuleList([ConvNeXt(dim) for _ in range(layers)])
        self.embed = nn.Conv1d(dim, dim, 7, padding=3)
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        x = self.embed(x)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)

        for block in self.convnext:
            x = block(x)

        return self.final_layer_norm(x.transpose(1, 2))


class Block(nn.Module):
    def __init__(self, last: bool) -> None:
        super().__init__()
        self.last = last
        self.attn = JointAttention(last)
        self.attn_norm_c = nn.LayerNorm(512, eps=1e-6)
        self.attn_norm_x = Modulation(6)
        self.ff_x = FeedForward()

        if not last:
            self.ff_c = FeedForward()
            self.ff_norm_c = nn.LayerNorm(512, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        *,
        context: torch.Tensor,
        speaker: torch.Tensor,
        ropes: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert len(x) == len(context)
        assert len(x) == len(speaker)
        assert len(ropes[0]) == x.shape[1]

        norm_context = self.attn_norm_c(context)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm_x(speaker)
        norm_x = normalized(x) * (1 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        x_attention, context_attention = self.attn(norm_x, context=norm_context, ropes=ropes)

        if self.last:
            context = None
        else:
            context = context + context_attention
            context = context + self.ff_c(self.ff_norm_c(context))

        x = x + gate_msa[:, None, :] * x_attention
        norm_x = normalized(x) * (1 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        x = x + gate_mlp[:, None, :] * self.ff_x(norm_x)

        return x, context


class Converter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_embed = InputEmbedding()
        self.norm_out = Modulation(2)
        self.proj_out = nn.Linear(512, 1024)
        self.rotary_embed = Rotary()
        self.transformer_blocks = nn.ModuleList([Block(index == 5) for index in range(6)])

    def forward(
        self,
        x: torch.Tensor,
        *,
        condition: torch.Tensor,
        speaker: torch.Tensor,
    ) -> torch.Tensor:
        assert len(x) == len(condition)
        assert len(x) == len(speaker)

        x, context = self.input_embed(x, condition=condition)

        ropes = (
            rope(self.rotary_embed.inv_freq, x.shape[1]),
            rope(self.rotary_embed.inv_freq, context.shape[1]),
        )

        for block in self.transformer_blocks:
            x, context = block(x, context=context, speaker=speaker, ropes=ropes)

        scale, shift = self.norm_out(speaker)
        x = normalized(x) * (1 + scale[:, None, :]) + shift[:, None, :]

        return self.proj_out(x).permute(0, 2, 1)

    def modulation(self, speaker: torch.Tensor) -> torch.Tensor:
        assert speaker.ndim == 2

        blocks = self.transformer_blocks
        vectors = [torch.cat(block.attn_norm_x(speaker), dim=1) for block in blocks]

        return torch.cat([*vectors, torch.cat(self.norm_out(speaker), dim=1)], dim=1)


class ConvNeXt(nn.Module):
    def __init__(self, dim: int) -> None:
        assert dim > 0

        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 2048)
        self.pwconv2 = nn.Linear(2048, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == len(self.gamma)

        residual = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv2(functional.gelu(self.pwconv1(x)))
        x = self.gamma * x

        return residual + x.transpose(1, 2)


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.model = nn.Sequential(
            NormedConv(1024, outputs=1536, kernel=7, padding=3),
            DecoderBlock(1536, outputs=768, kernel=16, stride=8),
            DecoderBlock(768, outputs=384, kernel=11, stride=5),
            DecoderBlock(384, outputs=192, kernel=8, stride=4),
            DecoderBlock(192, outputs=96, kernel=4, stride=2),
            Snake(96),
            NormedConv(96, outputs=1, kernel=7, padding=3),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == 1024

        return self.model(x)


class DecoderBlock(nn.Module):
    def __init__(self, inputs: int, *, outputs: int, kernel: int, stride: int) -> None:
        assert inputs > 0
        assert outputs > 0
        assert kernel >= stride

        super().__init__()

        self.block = nn.Sequential(
            Snake(inputs),
            NormedTransposed(
                inputs,
                outputs=outputs,
                kernel=kernel,
                stride=stride,
                padding=(kernel - stride) // 2,
            ),
            ResidualUnit(outputs, dilation=1),
            ResidualUnit(outputs, dilation=3),
            ResidualUnit(outputs, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        return self.block(x)


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, *, stride: int) -> None:
        assert dim % 2 == 0
        assert stride > 0

        super().__init__()

        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake(dim // 2),
            NormedConv(
                dim // 2,
                outputs=dim,
                kernel=2 * stride,
                stride=stride,
                padding=(stride + 1) // 2,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        return self.block(x)


class FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        layers = nn.Sequential(
            nn.Sequential(nn.Linear(512, 2048), nn.GELU(approximate='tanh')),
            nn.Linear(2048, 512),
        )

        self.add_module('ff', layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        return self.ff(x)


class Fusion(nn.Module):
    def __init__(self, channels: int) -> None:
        assert channels % 4 == 0

        super().__init__()

        self.local_att = nn.Sequential(
            nn.Conv2d(2 * channels, channels // 4, 1),
            nn.BatchNorm2d(channels // 4),
            nn.SiLU(),
            nn.Conv2d(channels // 4, channels, 1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor, *, y: torch.Tensor) -> torch.Tensor:
        assert x.shape == y.shape

        attention = 1.0 + torch.tanh(self.local_att(torch.cat((x, y), dim=1)))

        return torch.mul(x, attention) + torch.mul(y, 2.0 - attention)


class Generator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.acoustic_converter = Converter()
        self.acoustic_decoder = Decoder()
        self.acoustic_encoder = AcousticEncoder()
        self.acoustic_quantizer = Quantizer()
        self.mel_extractor = MelExtractor()
        self.prenet = Adapter(2048, dim=768, layers=12, ratios=(1, 1))
        self.semantic_adapter = Adapter(1280, dim=384, layers=12, ratios=(2, 2))
        self.semantic_encoder = Holder('encoder', Tokenizer())
        self.speaker_encoder = Holder('model', SpeakerNetwork())


class Holder(nn.Module):
    def __init__(self, name: str, module: nn.Module) -> None:
        assert name.isidentifier()
        assert len(module.state_dict()) > 0

        super().__init__()
        self.add_module(name, module)


class InputEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.add_module('conv_pos_embed_cond', Positional())
        self.add_module('conv_pos_embed_x', Positional())
        self.linear_cond = nn.Linear(128, 512)
        self.linear_x = nn.Linear(1024, 512)
        self.register_buffer('freqs_cis', sinusoids(512, count=1024), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        condition: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(x) == len(condition)

        x = self.linear_x(x.permute(0, 2, 1))
        x = self.conv_pos_embed_x(x) + x
        context = self.linear_cond(condition.permute(0, 2, 1))
        positions = torch.clamp(torch.arange(context.shape[1]), max=1023)
        context = context + self.freqs_cis[positions][None]
        context = self.conv_pos_embed_cond(context) + context

        return x, context


class JointAttention(nn.Module):
    def __init__(self, last: bool) -> None:
        super().__init__()
        self.last = last
        self.to_k = nn.Linear(512, 512)
        self.to_k_c = nn.Linear(512, 512)
        self.to_out = nn.ModuleList([nn.Linear(512, 512)])
        self.to_q = nn.Linear(512, 512)
        self.to_q_c = nn.Linear(512, 512)
        self.to_v = nn.Linear(512, 512)
        self.to_v_c = nn.Linear(512, 512)

        if not last:
            self.to_out_c = nn.Linear(512, 512)

    def forward(
        self,
        x: torch.Tensor,
        *,
        context: torch.Tensor,
        ropes: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert len(ropes[0]) == x.shape[1]
        assert len(ropes[1]) == context.shape[1]

        x_rope, context_rope = ropes
        query = rotated(self.to_q(x), freqs=x_rope)
        key = rotated(self.to_k(x), freqs=x_rope)
        value = self.to_v(x)
        context_query = rotated(self.to_q_c(context), freqs=context_rope)
        context_key = rotated(self.to_k_c(context), freqs=context_rope)
        context_value = self.to_v_c(context)
        query = split(torch.cat([query, context_query], dim=1), 8)
        key = split(torch.cat([key, context_key], dim=1), 8)
        value = split(torch.cat([value, context_value], dim=1), 8)
        attended = merged(functional.scaled_dot_product_attention(query, key, value))
        x_part = self.to_out[0](attended[:, : x.shape[1]])

        if self.last:
            return x_part, None
        else:
            return x_part, self.to_out_c(attended[:, x.shape[1] :])


class Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(1280, 5120)
        self.fc2 = nn.Linear(5120, 1280)
        self.final_layer_norm = nn.LayerNorm(1280)
        self.self_attn = Attention()
        self.self_attn_layer_norm = nn.LayerNorm(1280)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        x = x + self.self_attn(self.self_attn_layer_norm(x))

        return x + self.fc2(functional.gelu(self.fc1(self.final_layer_norm(x))))


class MelExtractor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.amplitude = torchaudio.transforms.AmplitudeToDB('magnitude', 80.0)

        self.mel_extractor = torchaudio.transforms.MelSpectrogram(
            rate,
            1024,
            640,
            320,
            10,
            None,
            n_mels=128,
            power=1,
            norm='slaney',
            mel_scale='slaney',
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        assert wav.shape[1] == 1

        return self.amplitude(self.mel_extractor(wav.squeeze(1)) + 1e-9)


class Modulation(nn.Module):
    def __init__(self, count: int) -> None:
        assert count > 0

        super().__init__()
        self.count = count
        self.linear = nn.Linear(192, 512 * count)

    def forward(self, speaker: torch.Tensor) -> tuple[torch.Tensor, ...]:
        assert speaker.ndim == 2

        return torch.chunk(self.linear(functional.silu(speaker)), self.count, dim=1)


class Normed(nn.Module):
    def __init__(self, shape: tuple[int, int, int]) -> None:
        assert min(shape) > 0

        super().__init__()
        self.original0 = nn.Parameter(torch.zeros(shape[0], 1, 1))
        self.original1 = nn.Parameter(torch.zeros(shape))

    def forward(self) -> torch.Tensor:
        return torch._weight_norm(self.original1, self.original0, 0)


class NormedConv(nn.Module):
    def __init__(
        self,
        inputs: int,
        *,
        outputs: int,
        kernel: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
    ) -> None:
        assert inputs > 0
        assert outputs > 0
        assert kernel > 0
        assert stride > 0
        assert padding >= 0
        assert dilation > 0

        super().__init__()
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.dilation = dilation
        self.padding = padding
        self.parametrizations = nn.ModuleDict({'weight': Normed((outputs, inputs, kernel))})
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        weight = self.parametrizations['weight']()

        return functional.conv1d(x, weight, self.bias, self.stride, self.padding, self.dilation)


class NormedTransposed(nn.Module):
    def __init__(
        self,
        inputs: int,
        *,
        outputs: int,
        kernel: int,
        stride: int,
        padding: int,
    ) -> None:
        assert inputs > 0
        assert outputs > 0
        assert kernel >= stride
        assert padding >= 0

        super().__init__()
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.padding = padding
        self.parametrizations = nn.ModuleDict({'weight': Normed((inputs, outputs, kernel))})
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        weight = self.parametrizations['weight']()

        return functional.conv_transpose1d(x, weight, self.bias, self.stride, self.padding)


class Positional(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.conv1d = nn.Sequential(
            nn.Conv1d(512, 512, 31, groups=16, padding=15),
            nn.Mish(),
            nn.Conv1d(512, 512, 31, groups=16, padding=15),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        return self.conv1d(x.permute(0, 2, 1)).permute(0, 2, 1)


class Quantizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.codebook = nn.Embedding(16384, 8)
        self.in_project = NormedConv(1024, outputs=8, kernel=1)
        self.out_project = NormedConv(8, outputs=1024, kernel=1)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        assert len(z) == 1

        projected = self.in_project(z)
        encodings = functional.normalize(projected.permute(0, 2, 1).reshape(-1, 8))
        codebook = functional.normalize(self.codebook.weight)

        distances = (
            encodings.pow(2).sum(1, keepdim=True)
            - 2 * encodings @ codebook.t()
            + codebook.pow(2).sum(1, keepdim=True).t()
        )

        codes = (-distances).max(1)[1]
        nearest = torch.topk(distances, 2, dim=1, largest=False).values
        rows = self.codebook.weight[codes].reshape(1, -1, 8).permute(0, 2, 1)
        quantized = projected + (rows - projected)

        return {
            'code_margins': nearest[:, 1] - nearest[:, 0],
            'codes': codes,
            'projected': projected,
            'quantized': self.out_project(quantized),
        }


class Residual(nn.Module):
    def __init__(self, inputs: int, *, planes: int, stride: int, fused: bool) -> None:
        assert inputs > 0
        assert planes % 2 == 0
        assert stride > 0

        super().__init__()
        self.fused = fused
        self.width = planes // 2
        self.bn1 = nn.BatchNorm2d(planes)
        self.bn3 = nn.BatchNorm2d(2 * planes)
        self.bns = nn.ModuleList([nn.BatchNorm2d(planes // 2) for _ in range(2)])
        self.conv1 = nn.Conv2d(inputs, planes, 1, stride=stride, bias=False)
        self.conv3 = nn.Conv2d(planes, 2 * planes, 1, bias=False)

        self.convs = nn.ModuleList(
            [nn.Conv2d(planes // 2, planes // 2, 3, padding=1, bias=False) for _ in range(2)],
        )

        self.shortcut = nn.Sequential()

        if fused:
            self.fuse_models = nn.ModuleList([Fusion(planes // 2)])

        if (stride, inputs) != (1, 2 * planes):
            self.shortcut = nn.Sequential(
                nn.Conv2d(inputs, 2 * planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(2 * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4

        out = clamped(self.bn1(self.conv1(x)))
        first, second = torch.split(out, self.width, 1)
        part = clamped(self.bns[0](self.convs[0](first)))

        if self.fused:
            mixed = self.fuse_models[0](part, y=second)
        else:
            mixed = part + second

        tail = clamped(self.bns[1](self.convs[1](mixed)))
        out = self.bn3(self.conv3(torch.cat((part, tail), 1)))

        return clamped(out + self.shortcut(x))


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, *, dilation: int) -> None:
        assert dim > 0
        assert dilation > 0

        super().__init__()

        self.block = nn.Sequential(
            Snake(dim),
            NormedConv(dim, outputs=dim, kernel=7, padding=3 * dilation, dilation=dilation),
            Snake(dim),
            NormedConv(dim, outputs=dim, kernel=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        return x + self.block(x)


class Rotary(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('inv_freq', torch.zeros(32))


class Sampling(nn.Module):
    def __init__(self, dim: int, *, ratio: int) -> None:
        assert dim > 0
        assert ratio > 0

        super().__init__()
        self.ratio = ratio

        if ratio > 1:
            self.de_conv_upsampler = nn.Sequential(
                nn.LeakyReLU(0.2),
                nn.ConvTranspose1d(
                    dim,
                    dim,
                    2 * ratio,
                    stride=ratio,
                    padding=ratio // 2 + ratio % 2,
                    output_padding=ratio % 2,
                    groups=dim,
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 3

        x = x.transpose(1, 2)

        if self.ratio > 1:
            repeated = x.repeat_interleave(self.ratio, dim=2)
            merged_values = repeated + self.de_conv_upsampler(x)
        else:
            repeated = x
            merged_values = x

        return merged_values + repeated + merged_values


class Snake(nn.Module):
    def __init__(self, channels: int) -> None:
        assert channels > 0

        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == self.alpha.shape[1]

        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class SpeakerNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(32)
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1, bias=False)
        self.fuse_mode12 = Fusion(128)
        self.fuse_mode123 = Fusion(256)
        self.fuse_mode1234 = Fusion(512)
        self.layer1 = layer(32, planes=32, count=3, stride=1, fused=False)
        self.layer1_downsample = nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False)
        self.layer2 = layer(64, planes=64, count=4, stride=2, fused=False)
        self.layer2_downsample = nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False)
        self.layer3 = layer(128, planes=128, count=6, stride=2, fused=True)
        self.layer3_downsample = nn.Conv2d(256, 512, 3, stride=2, padding=1, bias=False)
        self.layer4 = layer(256, planes=256, count=3, stride=2, fused=True)
        self.add_module('seg_1', nn.Linear(10240, 192))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        assert features.shape[-1] == 80

        x = features.permute(0, 2, 1).unsqueeze(1)
        out = functional.relu(self.bn1(self.conv1(x)))
        first = self.layer1(out)
        second = self.layer2(first)
        fused = self.fuse_mode12(second, y=self.layer1_downsample(first))
        third = self.layer3(second)
        fused = self.fuse_mode123(third, y=self.layer2_downsample(fused))
        fourth = self.layer4(third)
        fused = self.fuse_mode1234(fourth, y=self.layer3_downsample(fused))
        mean = fused.mean(dim=-1).flatten(start_dim=1)
        deviation = torch.sqrt(torch.var(fused, dim=-1) + 1e-8).flatten(start_dim=1)

        return self.seg_1(torch.cat((mean, deviation), 1))


class Tokenizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.codebook = nn.Embedding(16384, 1280)
        self.conv1 = nn.Conv1d(128, 1280, 3)
        self.conv2 = nn.Conv1d(1280, 1280, 3, stride=2)
        self.embed_positions = nn.Embedding(1500, 1280)
        self.layers = nn.ModuleList([Layer() for _ in range(16)])

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        assert features.shape[1] == 128

        x = functional.gelu(self.conv1(functional.pad(features, (2, 0))))
        x = functional.gelu(self.conv2(functional.pad(x, (2, 0)))).permute(0, 2, 1)

        assert x.shape[1] <= 200

        x = x + self.embed_positions.weight[: x.shape[1]]

        for block in self.layers:
            x = block(x)

        pooled = functional.avg_pool1d(x.permute(0, 2, 1), 4).permute(0, 2, 1)
        flat = pooled.reshape(-1, 1280)
        codebook = self.codebook.weight
        squares = torch.sum(codebook**2, dim=1) + torch.sum(flat**2, dim=1, keepdim=True)
        distances = torch.addmm(squares, flat, codebook.t(), alpha=-2.0, beta=1.0)
        tokens = torch.min(distances, dim=1)[1]
        nearest = torch.topk(distances, 2, dim=1, largest=False).values

        return {
            'pooled': pooled,
            'token_margins': nearest[:, 1] - nearest[:, 0],
            'tokens': tokens,
        }


def main() -> None:
    torch.set_num_threads(16)

    model = loaded()
    mode = sys.argv[1] if len(sys.argv) == 5 else 'record'

    with torch.no_grad():
        if mode == 'check':
            directory = Path(sys.argv[4])
            directory.mkdir(parents=True, exist_ok=True)
            clip, source = (read(Path(name)) for name in sys.argv[2:4])

            verify(model, clip_raw=clip, source_raw=source, directory=directory)
        elif mode == 'score':
            clip, source, output = (read(Path(name)) for name in sys.argv[2:])

            score(model, clip=clip, source=source, output=output)
        else:
            record(model)


def agreement(tokens: torch.Tensor, *, other: torch.Tensor) -> float:
    assert min(len(tokens), len(other)) > 0

    count = min(tokens.shape[0], other.shape[0])

    return (tokens[:count] == other[:count]).float().mean().item()


def clamped(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 4

    return functional.hardtanh(x, 0.0, 20.0)


def conditioned(model: Generator, clip: torch.Tensor) -> dict[str, torch.Tensor]:
    assert not model.training
    assert clip.shape[:2] == (1, 1)

    features = torchaudio.compliance.kaldi.fbank(
        clip[0],
        num_mel_bins=80,
        sample_frequency=rate,
        dither=0,
    )

    features = features - features.mean(0, keepdim=True)
    speaker = model.speaker_encoder.model(features[None])
    condition = model.mel_extractor(clip)
    converter = model.acoustic_converter
    _, initial = converter.input_embed(torch.zeros(1, 1024, 1), condition=condition)

    return {
        'condition': condition,
        'fbank': features,
        'initial': initial,
        'modulation': converter.modulation(speaker),
        'speaker': speaker,
    }


def crop_check(model: Generator, converted: torch.Tensor, *, samples: torch.Tensor) -> None:
    assert not model.training
    assert converted.shape[-1] * 320 == window_samples
    assert len(samples) == kept_samples

    for start in range(108, 80, -2):
        cropped = model.acoustic_decoder(converted[:, :, start:])[0, 0]
        offset = history_samples - 320 * start
        difference = (cropped[offset : offset + kept_samples] - samples).abs().max().item()

        print('decoder crop', start, 'largest difference', difference)

    cropped = model.acoustic_decoder(converted[:, :, crop_frames:])[0, 0]
    offset = history_samples - 320 * crop_frames
    difference = (cropped[offset : offset + kept_samples] - samples).abs().max().item()

    assert difference <= 1e-6, difference


def filter_bank() -> torch.Tensor:
    frequencies = numpy.linspace(0, rate // 2, 201)
    edges = mel_hertz(numpy.linspace(hertz_mel(0.0), hertz_mel(8000.0), 130))
    slopes = edges[None, :] - frequencies[:, None]
    falling = -slopes[:, :-2] / numpy.diff(edges)[:-1]
    rising = slopes[:, 2:] / numpy.diff(edges)[1:]
    filters = numpy.maximum(numpy.zeros(1), numpy.minimum(falling, rising))
    filters = filters * (2.0 / (edges[2:130] - edges[:128]))[None, :]
    library = torchaudio.functional.melscale_fbanks(201, 0.0, 8000.0, 128, rate, 'slaney', 'slaney')

    assert numpy.abs(filters - library.double().numpy()).max() < 1e-6

    return torch.from_numpy(filters).to(torch.float32)


def hertz_mel(frequency: float | numpy.ndarray) -> float | numpy.ndarray:
    assert numpy.min(frequency) >= 0

    values = numpy.asarray(frequency, numpy.float64)
    mels = 3.0 * values / 200.0
    logarithmic = values >= 1000.0
    step = 27.0 / numpy.log(6.4)
    above = 15.0 + numpy.log(numpy.maximum(values, 1e-10) / 1000.0) * step

    return numpy.where(logarithmic, above, mels)


def layer(inputs: int, *, planes: int, count: int, stride: int, fused: bool) -> nn.Sequential:
    assert inputs > 0
    assert planes % 2 == 0
    assert count > 0
    assert stride > 0

    blocks = [Residual(inputs, planes=planes, stride=stride, fused=fused)]

    blocks += [
        Residual(2 * planes, planes=planes, stride=1, fused=fused)
        for _ in range(count - 1)
    ]

    return nn.Sequential(*blocks)


def loaded() -> Generator:
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)['generator']
    kept = {name: tensor for name, tensor in state.items() if not name.startswith(unused_prefixes)}
    model = Generator()

    model.load_state_dict(kept, strict=True)

    extractor = torchaudio.transforms.MelSpectrogram(
        rate,
        1024,
        640,
        320,
        10,
        None,
        n_mels=128,
        power=1,
        norm='slaney',
        mel_scale='slaney',
    )

    stored = model.mel_extractor.mel_extractor
    assert (stored.mel_scale.fb - extractor.mel_scale.fb).abs().max() < 1e-6
    assert (stored.spectrogram.window - extractor.spectrogram.window).abs().max() < 1e-6

    return model.eval()


def mel_hertz(mels: numpy.ndarray) -> numpy.ndarray:
    assert mels.min() >= 0

    linear = 200.0 * mels / 3.0
    step = numpy.log(6.4) / 27.0

    return numpy.where(mels >= 15.0, 1000.0 * numpy.exp(step * (mels - 15.0)), linear)


def merged(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 4

    return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], -1)


def normalized(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 3

    return functional.layer_norm(x, (x.shape[-1],), eps=1e-6)


def prepared(samples: numpy.ndarray) -> torch.Tensor:
    assert samples.ndim == 1

    audio = volume_normalized(samples.astype(numpy.float64))
    audio = torchaudio.functional.highpass_biquad(torch.from_numpy(audio), rate, 40.0).numpy()
    remainder = len(audio) % latent_hop

    if remainder != 0:
        audio = numpy.pad(audio, (0, latent_hop - remainder))

    return torch.from_numpy(audio.astype(numpy.float32))[None, None]


def read(path: Path) -> numpy.ndarray:
    if not path.exists():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(path))

    with wave.open(str(path)) as file:
        assert file.getsampwidth() == 2
        assert file.getframerate() == rate

        channels = file.getnchannels()
        frames = numpy.frombuffer(file.readframes(file.getnframes()), '<i2')

    return frames.reshape(-1, channels)[:, 0].astype(numpy.float64) / 32768.0


def record(model: Generator) -> None:
    assert not model.training

    fixture_directory.mkdir(parents=True, exist_ok=True)

    clip_wave = voice(0x5EED, count=clip_samples, pitch=205.0, formant=1.18)
    source_wave = voice(0xC0FFEE, count=source_samples, pitch=112.0, formant=1.0)

    write(fixture_directory / 'clip.wav', clip_wave)
    write(fixture_directory / 'source.wav', source_wave)

    clip = prepared(read(fixture_directory / 'clip.wav'))
    samples = read(fixture_directory / 'source.wav').astype(numpy.float32)
    source = torch.from_numpy(samples)[None, None]
    filters = filter_bank()
    conditioning = conditioned(model, clip)

    assert clip.shape[-1] == clip_samples

    values = [
        sampled(conditioning['fbank'], fbank_stride),
        sampled(conditioning['speaker'], 1),
        sampled(conditioning['condition'], mel_stride),
        sampled(conditioning['initial'], condition_stride),
        sampled(conditioning['modulation'], modulation_stride),
    ]

    outputs = streamed(model, source, conditioning=conditioning, filters=filters)

    for index in window_steps:
        values += stages_sampled(outputs[index])

    settled = outputs[window_steps[1]]

    crop_check(model, settled['converted'], samples=settled['kept'])

    for stages in outputs:
        values += [
            sampled(stages['tokens'], 1),
            sampled(stages['token_margins'], 1),
            sampled(stages['codes'], 1),
            sampled(stages['code_margins'], 1),
            sampled(stages['kept'], 1),
        ]

    payload = numpy.concatenate(values).astype('<f4').tobytes()

    (fixture_directory / 'outputs.f32').write_bytes(payload)

    print('outputs.f32', len(payload), 'steps', len(outputs))
    print('speaker norm', conditioning['speaker'].norm().item())

    for name in ('token_margins', 'code_margins'):
        smallest = min(stages[name].min().item() for stages in outputs)

        print('smallest', name, smallest)


def results_check(results: dict[str, dict[str, float]], mismatched: float) -> None:
    assert len(results) == 2
    assert 0 <= mismatched <= 1

    cross = results['cross']
    midpoint = (results['self']['source_to_clip'] + cross['source_to_clip']) / 2

    assert cross['output_to_clip'] > midpoint
    assert cross['output_to_source'] < midpoint
    assert results['self']['distance'] < cross['distance']

    for result in results.values():
        assert result['distance'] < result['distance_shifted'] / 2
        assert result['content'] > result['content_noisy'] / 4
        assert result['content'] > mismatched + 0.1


def rope(inverse: torch.Tensor, count: int) -> torch.Tensor:
    assert len(inverse) == 32
    assert count > 0

    positions = torch.arange(count).type_as(inverse)
    freqs = torch.einsum('i , j -> i j', positions, inverse)

    return torch.stack((freqs, freqs), dim=-1).reshape(count, 64)


def rotated(values: torch.Tensor, *, freqs: torch.Tensor) -> torch.Tensor:
    assert freqs.shape == (values.shape[1], 64)

    head = values[..., :64]
    pairs = head.reshape(*head.shape[:-1], 32, 2)
    turned = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).reshape(head.shape)

    return torch.cat((head * freqs.cos() + turned * freqs.sin(), values[..., 64:]), dim=-1)


def sampled(values: torch.Tensor, stride: int) -> numpy.ndarray:
    assert values.numel() > 0
    assert stride > 0

    return values.detach().reshape(-1)[::stride].to(torch.float32).numpy()


def score(
    model: Generator,
    *,
    clip: numpy.ndarray,
    source: numpy.ndarray,
    output: numpy.ndarray,
) -> None:
    assert not model.training
    assert clip.ndim == 1
    assert source.ndim == 1
    assert output.ndim == 1

    target = speaker_of(model, prepared(clip))
    original = speaker_of(model, prepared(source))
    produced = speaker_of(model, prepared(output))

    results = {
        'output_to_clip': functional.cosine_similarity(produced, target, dim=0).item(),
        'output_to_source': functional.cosine_similarity(produced, original, dim=0).item(),
        'source_to_clip': functional.cosine_similarity(original, target, dim=0).item(),
    }

    print({key: round(value, 4) for key, value in results.items()})

    assert results['output_to_clip'] > results['source_to_clip']
    assert results['output_to_clip'] > results['output_to_source']


def sinusoids(dim: int, *, count: int) -> torch.Tensor:
    assert dim % 2 == 0
    assert count > 0

    freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    freqs = torch.outer(torch.arange(count), freqs).float()

    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)


def speaker_of(model: Generator, audio: torch.Tensor) -> torch.Tensor:
    assert not model.training
    assert audio.shape[:2] == (1, 1)

    features = torchaudio.compliance.kaldi.fbank(
        audio[0],
        num_mel_bins=80,
        sample_frequency=rate,
        dither=0,
    )

    features = features - features.mean(0, keepdim=True)

    return model.speaker_encoder.model(features[None])[0]


def split(x: torch.Tensor, heads: int) -> torch.Tensor:
    assert x.shape[-1] % heads == 0

    return x.reshape(x.shape[0], x.shape[1], heads, -1).transpose(1, 2)


def stages_sampled(stages: dict[str, torch.Tensor]) -> list[numpy.ndarray]:
    assert len(stages['tokens']) == len(stages['token_margins'])

    return [
        sampled(stages['log_mel'], log_mel_stride),
        sampled(stages['pooled'], pooled_stride),
        sampled(stages['tokens'], 1),
        sampled(stages['token_margins'], 1),
        sampled(stages['adapted'], channel_stride),
        sampled(stages['latent'], channel_stride),
        sampled(stages['projected'], 1),
        sampled(stages['codes'], 1),
        sampled(stages['code_margins'], 1),
        sampled(stages['prenet'], channel_stride),
        sampled(stages['converted'], channel_stride),
        sampled(stages['kept'], 1),
    ]


def step(
    model: Generator,
    window: torch.Tensor,
    *,
    conditioning: dict[str, torch.Tensor],
    filters: torch.Tensor,
) -> dict[str, torch.Tensor]:
    assert not model.training
    assert window.shape == (1, 1, window_samples)
    assert len(conditioning['speaker']) == 1
    assert filters.shape == (201, 128)

    log_mel = whisper_mel(window[0, 0], filters=filters)[None]
    tokenized = model.semantic_encoder.encoder(log_mel)
    semantic = model.semantic_encoder.encoder.codebook.weight[tokenized['tokens']][None]
    adapted = model.semantic_adapter(semantic.transpose(1, 2))
    latent = model.acoustic_encoder(window)
    quantized = model.acoustic_quantizer(latent)
    prenet = model.prenet(torch.cat([adapted, quantized['quantized']], dim=1))
    converter = model.acoustic_converter

    converted = converter(
        prenet,
        condition=conditioning['condition'],
        speaker=conditioning['speaker'],
    )

    samples = model.acoustic_decoder(converted)[0, 0]

    return {
        'adapted': adapted,
        'code_margins': quantized['code_margins'],
        'codes': quantized['codes'],
        'converted': converted,
        'kept': samples[history_samples : history_samples + kept_samples],
        'latent': latent,
        'log_mel': log_mel,
        'pooled': tokenized['pooled'],
        'prenet': prenet,
        'projected': quantized['projected'],
        'token_margins': tokenized['token_margins'],
        'tokens': tokenized['tokens'],
    }


def streamed(
    model: Generator,
    source: torch.Tensor,
    *,
    conditioning: dict[str, torch.Tensor],
    filters: torch.Tensor,
) -> list[dict[str, torch.Tensor]]:
    assert not model.training
    assert source.shape[:2] == (1, 1)
    assert len(conditioning['speaker']) == 1
    assert filters.shape == (201, 128)

    length = source.shape[-1]
    count = (length + hop_samples - 1) // hop_samples
    outputs = []

    for index in range(count):
        start = index * hop_samples - history_samples
        end = start + window_samples
        left = max(0, -start)
        right = max(0, end - length)
        window = functional.pad(source[:, :, start + left : end - right], (left, right))

        with torch.no_grad():
            outputs.append(step(model, window, conditioning=conditioning, filters=filters))

    return outputs


def stitched(outputs: list[dict[str, torch.Tensor]], length: int) -> torch.Tensor:
    assert len(outputs) * hop_samples >= length

    fade_in = 0.5 * (1 - torch.cos(torch.pi * torch.linspace(0, 1, overlap_samples)))
    fade_out = 1 - fade_in
    tail = torch.zeros(overlap_samples)
    pieces = []

    for index, stages in enumerate(outputs):
        kept = stages['kept']
        piece = kept[:hop_samples]

        if index > 0:
            head = tail * fade_out + piece[:overlap_samples] * fade_in
            piece = torch.cat([head, piece[overlap_samples:]])

        tail = kept[hop_samples:]
        pieces.append(piece)

    return torch.cat(pieces)[:length]


def perturbed(audio: torch.Tensor) -> torch.Tensor:
    assert audio.numel() > 0

    generator = torch.Generator().manual_seed(7)
    noise = torch.randn(audio.shape, generator=generator)
    level = audio.pow(2).mean().sqrt() * 10 ** (-noise_decibels / 20)

    return 0.5 * audio + level * noise


def tokens_of(model: Generator, audio: torch.Tensor, *, filters: torch.Tensor) -> torch.Tensor:
    assert not model.training
    assert audio.shape[:2] == (1, 1)
    assert filters.shape == (201, 128)

    count = audio.shape[-1] // window_samples
    tokens = []

    for index in range(count):
        window = audio[0, 0, index * window_samples : (index + 1) * window_samples]
        log_mel = whisper_mel(window, filters=filters)[None]

        tokens.append(model.semantic_encoder.encoder(log_mel)['tokens'])

    return torch.cat(tokens)


def verify(
    model: Generator,
    *,
    clip_raw: numpy.ndarray,
    source_raw: numpy.ndarray,
    directory: Path,
) -> None:
    assert not model.training
    assert clip_raw.ndim == 1
    assert source_raw.ndim == 1

    if not directory.is_dir():
        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(directory))

    filters = filter_bank()
    split_at = len(clip_raw) * 3 // 5

    pairs = {
        'cross': (prepared(clip_raw[:split_at]), prepared(source_raw)),
        'self': (prepared(clip_raw[:split_at]), prepared(clip_raw[split_at:])),
    }

    results = {}
    tokens = {}

    with torch.no_grad():
        for name, (clip, source) in pairs.items():
            conditioning = conditioned(model, clip)
            outputs = streamed(model, source, conditioning=conditioning, filters=filters)
            converted = stitched(outputs, source.shape[-1])[None, None]
            target = speaker_of(model, clip)
            original = speaker_of(model, source)
            produced = speaker_of(model, converted)
            source_mel = model.mel_extractor(source)
            converted_mel = model.mel_extractor(converted)
            shifted_mel = torch.roll(source_mel, mel_shift, dims=-1)
            source_tokens = tokens_of(model, source, filters=filters)
            converted_tokens = tokens_of(model, converted, filters=filters)
            noisy_tokens = tokens_of(model, perturbed(source), filters=filters)

            results[name] = {
                'content': agreement(source_tokens, other=converted_tokens),
                'content_noisy': agreement(source_tokens, other=noisy_tokens),
                'distance': (source_mel - converted_mel).abs().mean().item(),
                'distance_shifted': (source_mel - shifted_mel).abs().mean().item(),
                'source_to_clip': functional.cosine_similarity(original, target, dim=0).item(),
                'output_to_clip': functional.cosine_similarity(produced, target, dim=0).item(),
                'output_to_source': functional.cosine_similarity(produced, original, dim=0).item(),
            }

            tokens[name] = source_tokens

            write(directory / f'{name}_converted.wav', converted[0, 0].numpy())
            write(directory / f'{name}_source.wav', source[0, 0].numpy())
            print(name, {key: round(value, 4) for key, value in results[name].items()})

    mismatched = agreement(tokens['cross'], other=tokens['self'])

    print('mismatched content', round(mismatched, 4))
    results_check(results, mismatched)


def voice(seed: int, *, count: int, pitch: float, formant: float) -> numpy.ndarray:
    assert seed >= 0
    assert count > 0
    assert pitch > 0
    assert formant > 0

    generator = numpy.random.default_rng(seed)
    time = numpy.arange(count) / rate
    slow = 0.06 * numpy.sin(2 * numpy.pi * 0.9 * time)
    fast = 0.03 * numpy.sin(2 * numpy.pi * 2.3 * time + 1.0)
    wobble = slow + fast
    contour = pitch * (1.0 + wobble)
    phase = 2 * numpy.pi * numpy.cumsum(contour) / rate
    syllable = int(0.22 * rate)
    choices = generator.integers(0, len(vowels), size=count // syllable + 2)
    index = numpy.arange(count) // syllable
    fraction = (numpy.arange(count) % syllable) / syllable
    blend = numpy.clip((fraction - 0.7) / 0.3, 0.0, 1.0)
    blend = blend * blend * (3.0 - 2.0 * blend)
    table = numpy.array(vowels) * formant
    current = table[choices[index]]
    following = table[choices[index + 1]]
    formants = current * (1.0 - blend[:, None]) + following * blend[:, None]
    harmonics = int(7000.0 / (pitch * 1.1))
    signal = numpy.zeros(count)

    for harmonic in range(1, harmonics + 1):
        frequency = harmonic * contour
        detuned = (frequency[:, None] - formants) / 90.0
        gain = (1.0 / (1.0 + detuned * detuned)).sum(axis=1) / harmonic**0.6
        signal += gain * numpy.sin(harmonic * phase)

    pauses = generator.random(count // syllable + 2) < 0.25
    hiss = generator.random(count // syllable + 2) < 0.2
    envelope = numpy.sin(numpy.pi * fraction) ** 0.6 * ~pauses[index]
    steps = numpy.diff(generator.standard_normal(count + 1))
    noise = steps * hiss[index] * numpy.sin(numpy.pi * fraction)
    mixed = signal * envelope / harmonics + 0.08 * noise + 1e-4 * generator.standard_normal(count)

    return 0.45 * mixed / numpy.abs(mixed).max()


def volume_normalized(audio: numpy.ndarray) -> numpy.ndarray:
    assert audio.ndim == 1

    magnitudes = numpy.sort(numpy.abs(audio))

    if magnitudes[-1] < 0.1:
        audio = audio / max(magnitudes[-1], 1e-3) * 0.1

    magnitudes = magnitudes[magnitudes > 0.01]
    count = magnitudes.shape[0]

    if count <= 10:
        return audio

    volume = numpy.mean(magnitudes[int(0.9 * count) : int(0.99 * count)])
    audio = audio * numpy.clip(0.2 / volume, a_min=0.1, a_max=10)
    peak = numpy.max(numpy.abs(audio))

    if peak > 1:
        audio = audio / peak

    return audio


def whisper_mel(window: torch.Tensor, *, filters: torch.Tensor) -> torch.Tensor:
    assert window.ndim == 1
    assert filters.shape == (201, 128)

    spectrum = torch.stft(window, 400, 160, window=torch.hann_window(400), return_complex=True)
    magnitudes = spectrum[..., :-1].abs() ** 2
    log_mel = torch.clamp(filters.T @ magnitudes, min=1e-10).log10()
    log_mel = torch.maximum(log_mel, log_mel.max() - 8.0)

    return (log_mel + 4.0) / 4.0


def write(path: Path, samples: numpy.ndarray) -> None:
    assert path.suffix == '.wav'
    assert samples.ndim == 1

    pcm = numpy.clip(numpy.round(samples * 32768.0), -32768, 32767).astype('<i2')

    with wave.open(str(path), 'wb') as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(pcm.tobytes())


main()
