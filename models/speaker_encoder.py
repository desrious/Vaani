"""
Speaker Encoder (GE2E) Model
=============================
Extracts a fixed-size speaker embedding from audio.

Architecture:
    Mel spectrogram → 3-layer LSTM → Linear → L2-normalize → 256-d embedding

The embedding captures the speaker's voice characteristics (timbre, pitch,
speaking style) in a compact vector. Two utterances from the same speaker
will have similar embeddings (high cosine similarity), while different
speakers will have distant embeddings.

Training uses Generalized End-to-End (GE2E) loss, which optimizes
the embeddings so that same-speaker pairs are close and different-speaker
pairs are far apart in the embedding space.

Why LSTM?
    - Handles variable-length audio naturally
    - Captures temporal dynamics of speech
    - Proven effective for speaker verification
    - Very lightweight (~5M parameters)

VRAM Usage: ~200 MB (fits easily in 8 GB)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeakerEncoder(nn.Module):
    """
    GE2E Speaker Encoder.

    Input:  mel spectrogram (batch, n_mels, n_frames)
    Output: speaker embedding (batch, embedding_dim)

    The LSTM processes mel frames sequentially. The final hidden state
    is projected to the embedding dimension and L2-normalized.
    """

    def __init__(
        self,
        input_dim: int = 80,          # Number of mel channels
        lstm_hidden_size: int = 768,   # LSTM hidden units
        lstm_num_layers: int = 3,      # Number of LSTM layers
        embedding_dim: int = 256,      # Output embedding size
    ):
        super().__init__()

        # Why 3 layers?
        # Deeper LSTMs capture more abstract representations.
        # 3 layers is the sweet spot: enough depth for quality,
        # not so deep that gradients vanish or VRAM explodes.
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
        )

        # Project LSTM output to embedding dimension
        # 768 → 256 (compression captures the most important features)
        self.projection = nn.Linear(lstm_hidden_size, embedding_dim)

        # Learnable parameters for GE2E loss scaling
        # These help the loss function by scaling/shifting cosine similarities
        self.similarity_weight = nn.Parameter(torch.tensor([10.0]))
        self.similarity_bias = nn.Parameter(torch.tensor([-5.0]))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            mel: Mel spectrogram (batch, n_mels, n_frames)

        Returns:
            embedding: L2-normalized speaker embedding (batch, embedding_dim)
        """
        # Transpose: (batch, n_mels, n_frames) → (batch, n_frames, n_mels)
        # LSTM expects (batch, sequence_length, input_size)
        x = mel.transpose(1, 2)

        # LSTM forward pass
        # output: (batch, n_frames, lstm_hidden_size)
        # We only need the final hidden state
        self.lstm.flatten_parameters()  # Optimize LSTM memory layout
        output, _ = self.lstm(x)

        # Take the last timestep's output
        # This captures the full sequence information
        last_output = output[:, -1, :]  # (batch, lstm_hidden_size)

        # Project to embedding dimension
        embedding = self.projection(last_output)  # (batch, embedding_dim)

        # L2 normalize — embeddings live on a unit hypersphere
        # This makes cosine similarity equal to dot product
        embedding = F.normalize(embedding, p=2, dim=1)

        return embedding

    def compute_partial_embeddings(
        self, mel: torch.Tensor, num_frames: int = 160, overlap: float = 0.5
    ) -> torch.Tensor:
        """
        Compute embeddings from overlapping windows of a long utterance,
        then average them. This is more robust than using a single window.

        Used during inference when the user provides longer audio samples.

        Args:
            mel: Full mel spectrogram (1, n_mels, total_frames)
            num_frames: Frames per window (160 ≈ 1.6 seconds)
            overlap: Overlap ratio between windows (0.5 = 50%)

        Returns:
            embedding: Averaged speaker embedding (1, embedding_dim)
        """
        total_frames = mel.size(2)
        step = int(num_frames * (1 - overlap))

        if total_frames <= num_frames:
            return self.forward(mel)

        embeddings = []
        for start in range(0, total_frames - num_frames + 1, step):
            window = mel[:, :, start:start + num_frames]
            emb = self.forward(window)
            embeddings.append(emb)

        # Average all window embeddings and re-normalize
        avg_embedding = torch.mean(torch.stack(embeddings), dim=0)
        avg_embedding = F.normalize(avg_embedding, p=2, dim=1)

        return avg_embedding
