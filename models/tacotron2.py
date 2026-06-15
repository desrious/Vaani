"""
Tacotron 2 Lite — Text-to-Speech Model
========================================
Converts text (phoneme sequence) + speaker embedding → mel spectrogram.

This is the "Lite" version with reduced dimensions to fit 8 GB VRAM:
  - Encoder conv channels: 256 (vs 512 in full Tacotron 2)
  - Decoder LSTM units: 512 (vs 1024)
  - Postnet channels: 256 (vs 512)
  - ~8M parameters (vs ~28M)

Architecture:
  1. Encoder: Phoneme embeddings → 3 Conv layers → BiLSTM → encoder output
  2. Attention: Aligns encoder output with decoder steps
  3. Decoder: Autoregressive LSTM that generates mel frames one-by-one
  4. Postnet: Residual conv network that refines the mel spectrogram

Speaker conditioning:
  The speaker embedding (256-d) is concatenated to the encoder output
  at every decoder timestep, allowing the model to generate speech
  in any voice represented by an embedding.

VRAM: ~1.5-2 GB during inference, ~4-5 GB during FP16 training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from models.layers import ConvNorm, LinearNorm, Prenet, LocationSensitiveAttention


class Encoder(nn.Module):
    """
    Tacotron 2 Encoder.

    Converts phoneme embeddings into a hidden representation that
    captures the linguistic content of the input text.

    Pipeline: Phoneme IDs → Embedding → 3x Conv → BiLSTM → encoder output

    Why Conv + LSTM?
      - Conv layers capture local patterns (n-grams of phonemes)
      - BiLSTM captures long-range context (sentence-level meaning)
      - Together they produce rich contextualized representations
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        num_convolutions: int = 3,
        conv_channels: int = 256,
        conv_kernel_size: int = 5,
        lstm_units: int = 256,
    ):
        super().__init__()

        # Phoneme embedding table
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # Conv layers: each has BatchNorm + ReLU + Dropout
        convolutions = []
        for i in range(num_convolutions):
            in_ch = embedding_dim if i == 0 else conv_channels
            convolutions.append(
                nn.Sequential(
                    ConvNorm(in_ch, conv_channels, conv_kernel_size),
                    nn.ReLU(),
                    nn.Dropout(0.5),
                )
            )
        self.convolutions = nn.ModuleList(convolutions)

        # Bidirectional LSTM
        # Output size = lstm_units * 2 (forward + backward)
        self.lstm = nn.LSTM(
            conv_channels, lstm_units,
            num_layers=1, batch_first=True, bidirectional=True,
        )

    def forward(
        self, text: torch.Tensor, text_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            text: Phoneme IDs (B, T_text)
            text_lengths: Length of each text sequence (B,)

        Returns:
            encoder_output: (B, T_text, encoder_dim=lstm_units*2)
        """
        # Embed phonemes: (B, T_text) → (B, T_text, embedding_dim)
        x = self.embedding(text)

        # Conv layers expect (B, C, T), so transpose
        x = x.transpose(1, 2)  # (B, embedding_dim, T_text)

        for conv in self.convolutions:
            x = conv(x)  # (B, conv_channels, T_text)

        # Back to (B, T_text, conv_channels) for LSTM
        x = x.transpose(1, 2)

        # Pack padded sequences for efficient LSTM processing
        self.lstm.flatten_parameters()
        packed = nn.utils.rnn.pack_padded_sequence(
            x, text_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        output, _ = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)

        return output  # (B, T_text, lstm_units * 2)


class Decoder(nn.Module):
    """
    Tacotron 2 Autoregressive Decoder.

    Generates mel spectrogram frames one-by-one (or r frames at a time).
    At each timestep:
    1. Previous mel frame → Prenet (information bottleneck)
    2. Prenet output + attention context → Decoder LSTM
    3. LSTM output → attention mechanism → new context
    4. LSTM output + context → project to mel frame(s)
    5. LSTM output + context → gate (stop prediction)

    The decoder also outputs a "gate" value that predicts when to stop.
    When gate > threshold, generation ends.
    """

    def __init__(
        self,
        n_mels: int = 80,
        encoder_dim: int = 512,       # encoder output dim (lstm_units * 2)
        speaker_dim: int = 256,       # speaker embedding dim
        prenet_layers: list = [128, 128],
        lstm_units: int = 512,
        num_lstm_layers: int = 1,
        attention_dim: int = 64,
        attention_filters: int = 32,
        attention_kernel_size: int = 31,
        max_decoder_steps: int = 1000,
        gate_threshold: float = 0.5,
        reduction_factor: int = 2,
    ):
        super().__init__()

        self.n_mels = n_mels
        self.encoder_dim = encoder_dim
        self.speaker_dim = speaker_dim
        self.lstm_units = lstm_units
        self.max_decoder_steps = max_decoder_steps
        self.gate_threshold = gate_threshold
        self.reduction_factor = reduction_factor

        # Total context dimension (encoder + speaker)
        context_dim = encoder_dim + speaker_dim

        # Prenet: previous mel frame → bottleneck representation
        self.prenet = Prenet(n_mels * reduction_factor, prenet_layers)

        # Attention LSTM (first LSTM)
        # Input: prenet output + previous attention context
        self.attention_lstm = nn.LSTMCell(
            prenet_layers[-1] + context_dim, lstm_units
        )

        # Location-sensitive attention
        self.attention = LocationSensitiveAttention(
            attention_dim=attention_dim,
            encoder_dim=context_dim,
            decoder_dim=lstm_units,
            attention_filters=attention_filters,
            attention_kernel_size=attention_kernel_size,
        )

        # Decoder LSTM (second LSTM)
        # Input: attention LSTM output + attention context
        self.decoder_lstm = nn.LSTMCell(
            lstm_units + context_dim, lstm_units
        )

        # Output projection: LSTM output + context → mel frames
        self.mel_projection = LinearNorm(
            lstm_units + context_dim, n_mels * reduction_factor
        )

        # Gate (stop token) projection
        self.gate_projection = LinearNorm(
            lstm_units + context_dim, 1, bias=True
        )

    def _init_decoder_states(self, encoder_output: torch.Tensor):
        """Initialize all decoder hidden states to zeros."""
        B = encoder_output.size(0)
        T = encoder_output.size(1)
        device = encoder_output.device

        # LSTM hidden states
        self.attention_hidden = torch.zeros(B, self.lstm_units, device=device)
        self.attention_cell = torch.zeros(B, self.lstm_units, device=device)
        self.decoder_hidden = torch.zeros(B, self.lstm_units, device=device)
        self.decoder_cell = torch.zeros(B, self.lstm_units, device=device)

        # Attention state
        self.attention_weights = torch.zeros(B, T, device=device)
        self.attention_weights_cum = torch.zeros(B, T, device=device)
        self.attention_context = torch.zeros(
            B, self.encoder_dim + self.speaker_dim, device=device
        )

        # Store encoder output
        self.encoder_output = encoder_output

    def _decode_step(self, prenet_output: torch.Tensor, mask: torch.Tensor = None):
        """
        Single decoder timestep.

        Returns:
            mel_output: Predicted mel frame(s) (B, n_mels * r)
            gate_output: Stop token logit (B, 1)
            attention_weights: Current attention distribution (B, T_text)
        """
        # Attention LSTM
        lstm_input = torch.cat([prenet_output, self.attention_context], dim=1)
        self.attention_hidden, self.attention_cell = self.attention_lstm(
            lstm_input, (self.attention_hidden, self.attention_cell)
        )

        # Attention mechanism
        self.attention_weights, self.attention_context = self.attention(
            self.attention_hidden,
            self.encoder_output,
            self.attention_weights_cum,
            self.attention_weights,
            mask,
        )
        self.attention_weights_cum = (
            self.attention_weights_cum + self.attention_weights
        )

        # Decoder LSTM
        decoder_input = torch.cat(
            [self.attention_hidden, self.attention_context], dim=1
        )
        self.decoder_hidden, self.decoder_cell = self.decoder_lstm(
            decoder_input, (self.decoder_hidden, self.decoder_cell)
        )

        # Output projections
        output_cat = torch.cat(
            [self.decoder_hidden, self.attention_context], dim=1
        )
        mel_output = self.mel_projection(output_cat)
        gate_output = self.gate_projection(output_cat)

        return mel_output, gate_output, self.attention_weights

    def forward(
        self,
        encoder_output: torch.Tensor,
        mel_target: torch.Tensor,
        mask: torch.Tensor = None,
    ):
        """
        Training forward pass (teacher-forcing).

        Uses ground-truth mel frames as input (not model predictions).
        This stabilizes training by preventing error accumulation.

        Args:
            encoder_output: (B, T_text, encoder_dim + speaker_dim)
            mel_target: Ground truth mel (B, n_mels, T_mel)
            mask: Text padding mask (B, T_text)

        Returns:
            mel_outputs: Predicted mel (B, n_mels, T_mel)
            gate_outputs: Stop logits (B, T_mel)
            attention_weights: Attention alignments (B, T_mel//r, T_text)
        """
        self._init_decoder_states(encoder_output)

        # Prepare decoder inputs (shift mel right, prepend zeros)
        # This is "teacher forcing": feed ground truth at each step
        T_mel = mel_target.size(2)

        # Group mel frames by reduction factor
        if self.reduction_factor > 1:
            # Pad T_mel to be divisible by reduction_factor
            pad_size = self.reduction_factor - (T_mel % self.reduction_factor)
            if pad_size != self.reduction_factor:
                mel_target = F.pad(mel_target, (0, pad_size))
                T_mel = mel_target.size(2)

            # Reshape: (B, n_mels, T) → (B, n_mels*r, T//r)
            mel_target_grouped = mel_target.view(
                mel_target.size(0), self.n_mels * self.reduction_factor, -1
            )
        else:
            mel_target_grouped = mel_target

        n_steps = mel_target_grouped.size(2)

        # Prepend zero frame and remove last (teacher forcing shift)
        go_frame = torch.zeros(
            mel_target_grouped.size(0),
            mel_target_grouped.size(1),
            1,
            device=mel_target.device,
        )
        decoder_inputs = torch.cat([go_frame, mel_target_grouped[:, :, :-1]], dim=2)
        decoder_inputs = decoder_inputs.transpose(1, 2)  # (B, T//r, n_mels*r)

        mel_outputs = []
        gate_outputs = []
        alignments = []

        for t in range(n_steps):
            prenet_output = self.prenet(decoder_inputs[:, t, :])
            mel_out, gate_out, attn_weights = self._decode_step(prenet_output, mask)
            mel_outputs.append(mel_out)
            gate_outputs.append(gate_out.squeeze(-1))
            alignments.append(attn_weights)

        # Stack outputs
        mel_outputs = torch.stack(mel_outputs, dim=2)  # (B, n_mels*r, T//r)
        gate_outputs = torch.stack(gate_outputs, dim=1)  # (B, T//r)
        alignments = torch.stack(alignments, dim=1)  # (B, T//r, T_text)

        # Reshape mel back: (B, n_mels*r, T//r) → (B, n_mels, T)
        if self.reduction_factor > 1:
            mel_outputs = mel_outputs.view(
                mel_outputs.size(0), self.n_mels, -1
            )

        return mel_outputs, gate_outputs, alignments

    def inference(
        self,
        encoder_output: torch.Tensor,
    ):
        """
        Inference forward pass (autoregressive, no teacher forcing).

        The model predicts one mel frame at a time and feeds its own
        predictions back as input. Stops when gate > threshold.

        Args:
            encoder_output: (1, T_text, encoder_dim + speaker_dim)

        Returns:
            mel_outputs: Generated mel spectrogram (1, n_mels, T_mel)
            alignments: Attention weights for visualization
        """
        self._init_decoder_states(encoder_output)

        # Start with a zero frame
        decoder_input = torch.zeros(
            1, self.n_mels * self.reduction_factor,
            device=encoder_output.device,
        )

        mel_outputs = []
        alignments = []

        for step in range(self.max_decoder_steps):
            prenet_output = self.prenet(decoder_input)
            mel_out, gate_out, attn_weights = self._decode_step(prenet_output)

            mel_outputs.append(mel_out)
            alignments.append(attn_weights)

            # Check stop condition
            if torch.sigmoid(gate_out) > self.gate_threshold:
                break

            # Feed prediction back as next input
            decoder_input = mel_out

        # Stack and reshape
        mel_outputs = torch.stack(mel_outputs, dim=2)
        alignments = torch.stack(alignments, dim=1)

        if self.reduction_factor > 1:
            mel_outputs = mel_outputs.view(1, self.n_mels, -1)

        return mel_outputs, alignments


class Postnet(nn.Module):
    """
    Post-processing network that refines the mel spectrogram.

    The decoder's raw output can have artifacts. The Postnet
    adds a residual refinement using 1D convolutions:

        refined_mel = decoder_mel + postnet(decoder_mel)

    Why residual?
        The Postnet only needs to learn the DIFFERENCE between
        the decoder's output and the ideal mel spectrogram.
        This is easier to learn than the full spectrogram.
    """

    def __init__(
        self,
        n_mels: int = 80,
        num_convolutions: int = 4,
        conv_channels: int = 256,
        conv_kernel_size: int = 5,
    ):
        super().__init__()

        convolutions = []
        for i in range(num_convolutions):
            in_ch = n_mels if i == 0 else conv_channels
            out_ch = n_mels if i == num_convolutions - 1 else conv_channels

            convolutions.append(
                nn.Sequential(
                    ConvNorm(in_ch, out_ch, conv_kernel_size),
                    nn.BatchNorm1d(out_ch),
                )
            )
        self.convolutions = nn.ModuleList(convolutions)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mel: Mel spectrogram (B, n_mels, T_mel)

        Returns:
            Residual to add to input mel (B, n_mels, T_mel)
        """
        x = mel
        for i, conv in enumerate(self.convolutions):
            x = conv(x)
            if i < len(self.convolutions) - 1:
                x = torch.tanh(x)
            x = F.dropout(x, p=0.5, training=self.training)
        return x


class Tacotron2(nn.Module):
    """
    Complete Tacotron 2 Lite model.

    Combines Encoder + Decoder + Postnet with speaker conditioning.

    Usage:
        Training:  mel_out, mel_post, gate, alignments = model(text, text_len, mel, speaker_emb)
        Inference: mel_out, alignments = model.inference(text, speaker_emb)
    """

    def __init__(
        self,
        vocab_size: int = 100,
        n_mels: int = 80,
        # Encoder params
        embedding_dim: int = 256,
        encoder_num_conv: int = 3,
        encoder_conv_channels: int = 256,
        encoder_lstm_units: int = 256,
        # Decoder params
        speaker_dim: int = 256,
        prenet_layers: list = [128, 128],
        decoder_lstm_units: int = 512,
        attention_dim: int = 64,
        attention_filters: int = 32,
        attention_kernel_size: int = 31,
        max_decoder_steps: int = 1000,
        gate_threshold: float = 0.5,
        reduction_factor: int = 2,
        # Postnet params
        postnet_num_conv: int = 4,
        postnet_channels: int = 256,
        postnet_kernel: int = 5,
    ):
        super().__init__()

        self.n_mels = n_mels
        encoder_dim = encoder_lstm_units * 2  # BiLSTM doubles the output

        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            num_convolutions=encoder_num_conv,
            conv_channels=encoder_conv_channels,
            lstm_units=encoder_lstm_units,
        )

        self.decoder = Decoder(
            n_mels=n_mels,
            encoder_dim=encoder_dim,
            speaker_dim=speaker_dim,
            prenet_layers=prenet_layers,
            lstm_units=decoder_lstm_units,
            attention_dim=attention_dim,
            attention_filters=attention_filters,
            attention_kernel_size=attention_kernel_size,
            max_decoder_steps=max_decoder_steps,
            gate_threshold=gate_threshold,
            reduction_factor=reduction_factor,
        )

        self.postnet = Postnet(
            n_mels=n_mels,
            num_convolutions=postnet_num_conv,
            conv_channels=postnet_channels,
            conv_kernel_size=postnet_kernel,
        )

    def forward(
        self,
        text: torch.Tensor,
        text_lengths: torch.Tensor,
        mel_target: torch.Tensor,
        speaker_embedding: torch.Tensor,
    ):
        """
        Training forward pass.

        Args:
            text: Phoneme IDs (B, T_text)
            text_lengths: Text lengths (B,)
            mel_target: Target mel (B, n_mels, T_mel)
            speaker_embedding: Speaker embedding (B, speaker_dim)

        Returns:
            mel_output: Decoder mel output (B, n_mels, T_mel)
            mel_output_postnet: Postnet-refined mel (B, n_mels, T_mel)
            gate_output: Stop token logits (B, T_mel//r)
            alignments: Attention weights (B, T_mel//r, T_text)
        """
        # Encode text
        encoder_output = self.encoder(text, text_lengths)

        # Concatenate speaker embedding to every encoder timestep
        # encoder_output: (B, T_text, encoder_dim)
        # speaker_embedding: (B, speaker_dim) → (B, 1, speaker_dim) → expand
        speaker_emb = speaker_embedding.unsqueeze(1).expand(
            -1, encoder_output.size(1), -1
        )
        encoder_output = torch.cat([encoder_output, speaker_emb], dim=2)

        # Create text padding mask
        max_len = text.size(1)
        ids = torch.arange(max_len, device=text.device)
        mask = ids.unsqueeze(0) >= text_lengths.unsqueeze(1)

        # Decode
        mel_output, gate_output, alignments = self.decoder(
            encoder_output, mel_target, mask
        )

        # Postnet refinement (residual)
        mel_output_postnet = mel_output + self.postnet(mel_output)

        return mel_output, mel_output_postnet, gate_output, alignments

    @torch.no_grad()
    def inference(
        self,
        text: torch.Tensor,
        speaker_embedding: torch.Tensor,
    ):
        """
        Inference (single sample, no batching).

        Args:
            text: Phoneme IDs (1, T_text)
            speaker_embedding: Speaker embedding (1, speaker_dim)

        Returns:
            mel_output: Generated mel spectrogram (1, n_mels, T_mel)
            alignments: Attention weights for visualization
        """
        self.eval()

        # Encode
        text_lengths = torch.tensor([text.size(1)], device=text.device)
        encoder_output = self.encoder(text, text_lengths)

        # Add speaker embedding
        speaker_emb = speaker_embedding.unsqueeze(1).expand(
            -1, encoder_output.size(1), -1
        )
        encoder_output = torch.cat([encoder_output, speaker_emb], dim=2)

        # Decode (autoregressive)
        mel_output, alignments = self.decoder.inference(encoder_output)

        # Postnet
        mel_output = mel_output + self.postnet(mel_output)

        return mel_output, alignments
