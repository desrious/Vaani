"""
Loss Functions
===============
Custom loss functions for each training phase.

1. GE2ELoss — Generalized End-to-End loss for speaker encoder
2. Tacotron2Loss — Combined mel + gate loss for TTS
3. HiFiGAN losses — Generator and discriminator losses for vocoder
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class GE2ELoss(nn.Module):
    """
    Generalized End-to-End (GE2E) Loss for speaker verification.

    The idea: given a batch of embeddings from N speakers with M
    utterances each, the loss pushes embeddings from the same speaker
    closer together and embeddings from different speakers farther apart.

    How it works:
    1. Compute centroid for each speaker (average of their embeddings)
    2. Compute cosine similarity between each embedding and all centroids
    3. For same-speaker pairs: maximize similarity
    4. For different-speaker pairs: minimize similarity

    The "softmax" variant uses a softmax over similarities, while
    the "contrast" variant uses the hardest negative. We use softmax
    as it's more stable for training.
    """

    def __init__(self):
        super().__init__()
        # Learnable scaling parameters (moved to speaker encoder model)
        # These are accessed from the model during training

    def forward(
        self,
        embeddings: torch.Tensor,
        speakers_per_batch: int,
        utterances_per_speaker: int,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: All embeddings in the batch (N*M, embedding_dim)
            speakers_per_batch: N
            utterances_per_speaker: M

        Returns:
            loss: Scalar GE2E loss
        """
        # Reshape: (N*M, D) → (N, M, D)
        embeddings = embeddings.view(
            speakers_per_batch, utterances_per_speaker, -1
        )

        # Compute centroids for each speaker: (N, D)
        centroids = embeddings.mean(dim=1)  # (N, D)

        # Compute similarity matrix
        # For each utterance (i, j), compute cosine similarity with all centroids
        # But exclude the utterance itself from its own centroid computation
        loss = 0
        for i in range(speakers_per_batch):
            for j in range(utterances_per_speaker):
                # Recompute centroid excluding this utterance
                mask = torch.ones(utterances_per_speaker, dtype=torch.bool)
                mask[j] = False
                centroid_excl = embeddings[i, mask].mean(dim=0)

                # Similarity with own centroid (should be high)
                sim_same = F.cosine_similarity(
                    embeddings[i, j].unsqueeze(0),
                    centroid_excl.unsqueeze(0),
                )

                # Similarity with other centroids (should be low)
                sims_diff = F.cosine_similarity(
                    embeddings[i, j].unsqueeze(0),
                    centroids,  # (N, D)
                )

                # Softmax loss: -log(exp(sim_same) / sum(exp(sims)))
                # We want sim_same to dominate the softmax
                sims_diff[i] = sim_same.squeeze()  # Replace own centroid

                loss += -sim_same.squeeze() + torch.logsumexp(sims_diff, dim=0)

        loss = loss / (speakers_per_batch * utterances_per_speaker)
        return loss


class Tacotron2Loss(nn.Module):
    """
    Combined loss for Tacotron 2 training.

    Three components:
    1. Mel loss (before postnet): MSE between predicted and target mel
    2. Mel loss (after postnet): MSE between postnet output and target mel
    3. Gate loss: BCE between predicted stop token and target

    Why two mel losses?
        Training both the raw decoder output AND the postnet-refined output
        helps the decoder learn a good initial mel, while the postnet
        learns to fix remaining artifacts. Without the pre-postnet loss,
        the decoder might produce garbage and rely entirely on the postnet.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        mel_output: torch.Tensor,
        mel_output_postnet: torch.Tensor,
        gate_output: torch.Tensor,
        mel_target: torch.Tensor,
        gate_target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            mel_output: Decoder mel (B, n_mels, T)
            mel_output_postnet: Postnet-refined mel (B, n_mels, T)
            gate_output: Stop token logits (B, T//r)
            mel_target: Target mel (B, n_mels, T)
            gate_target: Target stop tokens (B, T)

        Returns:
            total_loss: Combined scalar loss
        """
        # Ensure mel target matches output length
        min_len = min(mel_output.size(2), mel_target.size(2))
        mel_output = mel_output[:, :, :min_len]
        mel_output_postnet = mel_output_postnet[:, :, :min_len]
        mel_target = mel_target[:, :, :min_len]

        # Mel reconstruction losses (MSE)
        mel_loss = F.mse_loss(mel_output, mel_target)
        mel_postnet_loss = F.mse_loss(mel_output_postnet, mel_target)

        # Gate loss (BCE with logits)
        # Downsample gate target to match decoder steps
        gate_target_ds = gate_target[:, :gate_output.size(1)]
        gate_loss = F.binary_cross_entropy_with_logits(gate_output, gate_target_ds)

        total_loss = mel_loss + mel_postnet_loss + gate_loss
        return total_loss


# ===== HiFi-GAN Losses =====

def generator_loss(disc_outputs: List[torch.Tensor]) -> torch.Tensor:
    """
    Generator adversarial loss.

    The generator wants the discriminator to classify its output
    as real (output = 1). So we minimize (output - 1)².
    """
    loss = 0
    for output in disc_outputs:
        loss += torch.mean((output - 1) ** 2)
    return loss


def discriminator_loss(
    real_outputs: List[torch.Tensor],
    fake_outputs: List[torch.Tensor],
) -> torch.Tensor:
    """
    Discriminator loss (LSGAN-style).

    Real samples should be classified as 1, fake as 0.
    Loss = (real - 1)² + fake²
    """
    loss = 0
    for real, fake in zip(real_outputs, fake_outputs):
        loss += torch.mean((real - 1) ** 2) + torch.mean(fake ** 2)
    return loss


def feature_matching_loss(
    real_features: List[List[torch.Tensor]],
    fake_features: List[List[torch.Tensor]],
) -> torch.Tensor:
    """
    Feature matching loss.

    Compares intermediate discriminator features between real and
    generated audio. This stabilizes GAN training by giving the
    generator a richer gradient signal than just "real/fake".

    It's like saying: "Not only should the output FOOL the discriminator,
    but the internal representations should LOOK similar too."
    """
    loss = 0
    for real_feat_list, fake_feat_list in zip(real_features, fake_features):
        for real_feat, fake_feat in zip(real_feat_list, fake_feat_list):
            loss += F.l1_loss(fake_feat, real_feat.detach())
    return loss


def mel_spectrogram_loss(
    mel_real: torch.Tensor,
    mel_fake: torch.Tensor,
) -> torch.Tensor:
    """
    Mel spectrogram reconstruction loss (L1).

    Ensures the generated audio, when converted back to a mel
    spectrogram, matches the input mel. This is the most important
    loss for audio quality — without it, the GAN might produce
    realistic-sounding but incorrect audio.
    """
    return F.l1_loss(mel_fake, mel_real)
