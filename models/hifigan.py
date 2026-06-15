"""
HiFi-GAN V2 Neural Vocoder
============================
Converts mel spectrograms into high-quality audio waveforms.

Architecture:
  Generator: Transposed convolution upsampling + Multi-Receptive Field Fusion (MRF)
  Discriminators: Multi-Period (MPD) + Multi-Scale (MSD) — used only in training

How it works:
  1. Input mel spectrogram (80 channels, T frames)
  2. Upsampled through transposed convolutions (8x, 8x, 2x, 2x = 256x total)
     256x matches the hop_length, so T mel frames → T*256 audio samples
  3. At each scale, MRF blocks apply convolutions with different kernel sizes
     and dilation rates to capture patterns at multiple receptive field sizes
  4. Output: single-channel audio waveform at 22,050 Hz

Why V2?
  - V1 (large): ~14M params, excellent quality, too large for 8GB VRAM training
  - V2 (medium): ~0.9M params, near-V1 quality, fits in 8GB with room to spare
  - V3 (small): ~0.3M params, faster but lower quality

VRAM: ~500 MB inference, ~5-6 GB FP16 training (with discriminators).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

LRELU_SLOPE = 0.1  # Leaky ReLU slope used throughout HiFi-GAN


def get_padding(kernel_size: int, dilation: int = 1) -> int:
    """Calculate padding for 'same' output length."""
    return (kernel_size * dilation - dilation) // 2


class ResBlock(nn.Module):
    """
    Residual block with multiple dilated convolutions.

    Each block applies convolutions at different dilation rates,
    capturing patterns at different temporal scales. The residual
    connection lets gradients flow directly, preventing vanishing
    gradients in the deep generator network.

    Dilation example (kernel=3):
      Dilation 1: [x x x] — sees 3 consecutive samples
      Dilation 3: [x . . x . . x] — sees 7 samples with gaps
      Dilation 5: [x . . . . x . . . . x] — sees 11 samples

    This gives the network both fine-grained and broad context.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilations: List[int] = [1, 3, 5],
    ):
        super().__init__()

        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()

        for d in dilations:
            self.convs1.append(
                nn.utils.parametrizations.weight_norm(nn.Conv1d(
                    channels, channels, kernel_size,
                    dilation=d, padding=get_padding(kernel_size, d),
                ))
            )
            self.convs2.append(
                nn.utils.parametrizations.weight_norm(nn.Conv1d(
                    channels, channels, kernel_size,
                    dilation=1, padding=get_padding(kernel_size, 1),
                ))
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            residual = x
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = c1(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = c2(x)
            x = x + residual
        return x

    def remove_weight_norm(self):
        for c in self.convs1:
            nn.utils.parametrize.remove_parametrizations(c, "weight")
        for c in self.convs2:
            nn.utils.parametrize.remove_parametrizations(c, "weight")


class Generator(nn.Module):
    """
    HiFi-GAN Generator.

    Upsamples mel spectrogram to audio waveform using transposed
    convolutions and Multi-Receptive Field Fusion (MRF) blocks.

    The upsample rates [8, 8, 2, 2] multiply to 256, which equals
    the hop_length. This means each mel frame produces exactly
    hop_length (256) audio samples — a perfect reconstruction.
    """

    def __init__(
        self,
        input_channels: int = 80,
        upsample_initial_channel: int = 128,
        upsample_rates: List[int] = [8, 8, 2, 2],
        upsample_kernel_sizes: List[int] = [16, 16, 4, 4],
        resblock_kernel_sizes: List[int] = [3, 7, 11],
        resblock_dilation_sizes: List[List[int]] = [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    ):
        super().__init__()

        self.num_upsamples = len(upsample_rates)
        self.num_kernels = len(resblock_kernel_sizes)

        # Initial convolution: mel channels → initial channels
        self.conv_pre = nn.utils.parametrizations.weight_norm(nn.Conv1d(
            input_channels, upsample_initial_channel, 7, padding=3
        ))

        # Upsampling layers
        self.ups = nn.ModuleList()
        ch = upsample_initial_channel
        for i, (rate, kernel) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                nn.utils.parametrizations.weight_norm(nn.ConvTranspose1d(
                    ch, ch // 2, kernel, stride=rate,
                    padding=(kernel - rate) // 2,
                ))
            )
            ch = ch // 2

        # MRF blocks at each upsampling level
        self.resblocks = nn.ModuleList()
        ch = upsample_initial_channel
        for i in range(self.num_upsamples):
            ch = ch // 2
            for j, (k, d) in enumerate(
                zip(resblock_kernel_sizes, resblock_dilation_sizes)
            ):
                self.resblocks.append(ResBlock(ch, k, d))

        # Final convolution: channels → 1 (mono audio)
        self.conv_post = nn.utils.parametrizations.weight_norm(nn.Conv1d(
            ch, 1, 7, padding=3
        ))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel: Mel spectrogram (B, 80, T_mel)

        Returns:
            audio: Waveform (B, 1, T_audio) where T_audio = T_mel * 256
        """
        x = self.conv_pre(mel)

        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = up(x)

            # Apply all ResBlocks for this level and average
            xs = 0
            for j in range(self.num_kernels):
                xs += self.resblocks[i * self.num_kernels + j](x)
            x = xs / self.num_kernels

        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)  # Output in [-1, 1]

        return x

    def remove_weight_norm(self):
        """Remove weight norm for faster inference."""
        nn.utils.parametrize.remove_parametrizations(self.conv_pre, "weight")
        nn.utils.parametrize.remove_parametrizations(self.conv_post, "weight")
        for up in self.ups:
            nn.utils.parametrize.remove_parametrizations(up, "weight")
        for block in self.resblocks:
            block.remove_weight_norm()


# ===== Discriminators (training only) =====

class PeriodDiscriminator(nn.Module):
    """
    Single-period sub-discriminator for MPD.

    Reshapes the 1D audio into a 2D structure by treating every
    p-th sample as a separate channel. This lets the discriminator
    detect periodic artifacts at period p.

    Example (period=3):
      [a b c d e f g h i] → [[a d g],
                               [b e h],
                               [c f i]]
    """

    def __init__(self, period: int):
        super().__init__()
        self.period = period

        self.convs = nn.ModuleList([
            nn.utils.parametrizations.weight_norm(nn.Conv2d(1, 32, (5, 1), (3, 1), (2, 0))),
            nn.utils.parametrizations.weight_norm(nn.Conv2d(32, 128, (5, 1), (3, 1), (2, 0))),
            nn.utils.parametrizations.weight_norm(nn.Conv2d(128, 256, (5, 1), (3, 1), (2, 0))),
            nn.utils.parametrizations.weight_norm(nn.Conv2d(256, 512, (5, 1), (3, 1), (2, 0))),
            nn.utils.parametrizations.weight_norm(nn.Conv2d(512, 1024, (5, 1), 1, (2, 0))),
        ])
        self.conv_post = nn.utils.parametrizations.weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, (1, 0)))

    def forward(self, x: torch.Tensor):
        features = []
        B, C, T = x.shape

        # Pad and reshape to 2D
        if T % self.period != 0:
            pad = self.period - (T % self.period)
            x = F.pad(x, (0, pad), "reflect")
            T = x.shape[2]

        x = x.view(B, C, T // self.period, self.period)

        for conv in self.convs:
            x = conv(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            features.append(x)

        x = self.conv_post(x)
        features.append(x)
        x = torch.flatten(x, 1, -1)

        return x, features


class MultiPeriodDiscriminator(nn.Module):
    """
    Multi-Period Discriminator (MPD).

    Uses multiple sub-discriminators, each looking at the audio
    at a different period (2, 3, 5, 7, 11). These are prime numbers
    to ensure diverse, non-overlapping periodic views.
    """

    def __init__(self, periods: List[int] = [2, 3, 5, 7, 11]):
        super().__init__()
        self.discriminators = nn.ModuleList([
            PeriodDiscriminator(p) for p in periods
        ])

    def forward(self, x: torch.Tensor):
        outputs = []
        features = []
        for d in self.discriminators:
            out, feat = d(x)
            outputs.append(out)
            features.append(feat)
        return outputs, features


class ScaleDiscriminator(nn.Module):
    """Single-scale sub-discriminator for MSD."""

    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()
        norm_fn = nn.utils.parametrizations.spectral_norm if use_spectral_norm else nn.utils.parametrizations.weight_norm

        self.convs = nn.ModuleList([
            norm_fn(nn.Conv1d(1, 128, 15, 1, 7)),
            norm_fn(nn.Conv1d(128, 128, 41, 2, 20, groups=4)),
            norm_fn(nn.Conv1d(128, 256, 41, 2, 20, groups=16)),
            norm_fn(nn.Conv1d(256, 512, 41, 4, 20, groups=16)),
            norm_fn(nn.Conv1d(512, 1024, 41, 4, 20, groups=16)),
            norm_fn(nn.Conv1d(1024, 1024, 41, 1, 20, groups=16)),
            norm_fn(nn.Conv1d(1024, 1024, 5, 1, 2)),
        ])
        self.conv_post = norm_fn(nn.Conv1d(1024, 1, 3, 1, 1))

    def forward(self, x: torch.Tensor):
        features = []
        for conv in self.convs:
            x = conv(x)
            x = F.leaky_relu(x, LRELU_SLOPE)
            features.append(x)
        x = self.conv_post(x)
        features.append(x)
        x = torch.flatten(x, 1, -1)
        return x, features


class MultiScaleDiscriminator(nn.Module):
    """
    Multi-Scale Discriminator (MSD).

    Applies discriminators at the original scale, 2x downsampled,
    and 4x downsampled. This captures artifacts at different
    temporal scales.
    """

    def __init__(self):
        super().__init__()
        self.discriminators = nn.ModuleList([
            ScaleDiscriminator(use_spectral_norm=True),
            ScaleDiscriminator(),
            ScaleDiscriminator(),
        ])
        self.pooling = nn.ModuleList([
            nn.AvgPool1d(4, 2, padding=2),
            nn.AvgPool1d(4, 2, padding=2),
        ])

    def forward(self, x: torch.Tensor):
        outputs = []
        features = []
        for i, d in enumerate(self.discriminators):
            if i > 0:
                x = self.pooling[i - 1](x)
            out, feat = d(x)
            outputs.append(out)
            features.append(feat)
        return outputs, features
