"""
Shared Neural Network Layers
=============================
Reusable building blocks used by Tacotron 2 and HiFi-GAN.

Centralizing these layers avoids code duplication and ensures
consistent behavior across models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearNorm(nn.Module):
    """
    Linear layer with optional Xavier initialization.

    Why Xavier init?
        Xavier (Glorot) initialization keeps the variance of activations
        roughly constant across layers, preventing vanishing/exploding
        gradients in deep networks.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        nn.init.xavier_uniform_(self.linear.weight)
        if bias:
            nn.init.constant_(self.linear.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ConvNorm(nn.Module):
    """
    1D convolution with optional batch normalization and Xavier initialization.

    Used extensively in Tacotron 2's encoder and postnet.
    The 'same' padding ensures output length matches input length.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        dilation: int = 1,
        bias: bool = True,
        use_batch_norm: bool = True,
    ):
        super().__init__()

        # Calculate padding for 'same' output length
        padding = (kernel_size * dilation - dilation) // 2

        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias,
        )
        nn.init.xavier_uniform_(self.conv.weight)

        self.batch_norm = nn.BatchNorm1d(out_channels) if use_batch_norm else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.batch_norm is not None:
            x = self.batch_norm(x)
        return x


class Prenet(nn.Module):
    """
    Tacotron 2 Prenet — two fully connected layers with dropout.

    The Prenet processes the previous mel frame before feeding it
    to the decoder LSTM. It acts as an information bottleneck.

    CRITICAL: Dropout is applied EVEN DURING INFERENCE.
    This is unusual but intentional — it adds slight randomness
    that prevents the attention mechanism from collapsing and
    helps generate more natural-sounding speech.
    """

    def __init__(self, in_dim: int, layer_sizes: list = [128, 128]):
        super().__init__()
        sizes = [in_dim] + layer_sizes
        self.layers = nn.ModuleList([
            LinearNorm(in_size, out_size, bias=False)
            for in_size, out_size in zip(sizes[:-1], sizes[1:])
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            # Always apply dropout (even in eval mode)
            x = F.dropout(F.relu(layer(x)), p=0.5, training=True)
        return x


class LocationSensitiveAttention(nn.Module):
    """
    Location-Sensitive Attention for Tacotron 2.

    This is the attention mechanism that aligns text (encoder output)
    with mel spectrogram frames (decoder output). It tells the decoder
    which part of the text to focus on at each timestep.

    "Location-sensitive" means it considers WHERE the attention was
    in previous timesteps. This prevents the attention from:
    - Skipping words (jumping ahead in the text)
    - Repeating words (getting stuck)
    - Going backwards (re-reading text)

    The location feature is a 1D convolution over the cumulative
    attention weights from all previous timesteps.
    """

    def __init__(
        self,
        attention_dim: int,
        encoder_dim: int,
        decoder_dim: int,
        attention_filters: int = 32,
        attention_kernel_size: int = 31,
    ):
        super().__init__()

        # Project encoder output to attention space
        self.encoder_proj = LinearNorm(encoder_dim, attention_dim, bias=False)

        # Project decoder state to attention space
        self.decoder_proj = LinearNorm(decoder_dim, attention_dim, bias=False)

        # Location layer: convolve cumulative attention weights
        padding = (attention_kernel_size - 1) // 2
        self.location_conv = nn.Conv1d(
            2, attention_filters, attention_kernel_size,
            padding=padding, bias=False,
        )
        self.location_proj = LinearNorm(attention_filters, attention_dim, bias=False)

        # Final energy computation
        self.energy = LinearNorm(attention_dim, 1, bias=False)

    def forward(
        self,
        decoder_state: torch.Tensor,
        encoder_output: torch.Tensor,
        attention_weights_cum: torch.Tensor,
        attention_weights: torch.Tensor,
        mask: torch.Tensor = None,
    ):
        """
        Args:
            decoder_state: Current decoder LSTM hidden state (B, decoder_dim)
            encoder_output: Full encoder output (B, T_text, encoder_dim)
            attention_weights_cum: Cumulative attention weights (B, T_text)
            attention_weights: Previous step attention weights (B, T_text)
            mask: Optional mask for padded text positions

        Returns:
            attention_weights: Attention distribution (B, T_text)
            attention_context: Weighted encoder output (B, encoder_dim)
        """
        # Process location features
        # Stack current and cumulative weights: (B, 2, T_text)
        location_input = torch.stack([attention_weights, attention_weights_cum], dim=1)
        location_features = self.location_conv(location_input)  # (B, filters, T_text)
        location_features = location_features.transpose(1, 2)   # (B, T_text, filters)
        location_features = self.location_proj(location_features)  # (B, T_text, attention_dim)

        # Compute energy scores
        encoder_features = self.encoder_proj(encoder_output)  # (B, T_text, attention_dim)
        decoder_features = self.decoder_proj(decoder_state).unsqueeze(1)  # (B, 1, attention_dim)

        energy = self.energy(
            torch.tanh(encoder_features + decoder_features + location_features)
        ).squeeze(-1)  # (B, T_text)

        # Apply mask (set padded positions to -inf before softmax)
        if mask is not None:
            energy = energy.masked_fill(mask, -float("inf"))

        # Softmax → attention distribution
        attention_weights = F.softmax(energy, dim=1)  # (B, T_text)

        # Weighted sum of encoder output → attention context
        attention_context = torch.bmm(
            attention_weights.unsqueeze(1), encoder_output
        ).squeeze(1)  # (B, encoder_dim)

        return attention_weights, attention_context
