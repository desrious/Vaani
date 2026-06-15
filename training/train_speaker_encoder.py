"""
Speaker Encoder Training Script
=================================
Trains the GE2E speaker encoder on multi-speaker audio data.

For best results, use a pre-trained checkpoint from a large dataset
(LibriSpeech, VoxCeleb) and use this script only if training from scratch.

Usage:
    python -m training.train_speaker_encoder --data_dir datasets/processed --epochs 500
"""

import argparse
import sys
from pathlib import Path
from tqdm import tqdm

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.speaker_encoder import SpeakerEncoder
from preprocessing.dataset import SpeakerEncoderDataset
from preprocessing.mel import create_mel_extractor
from training.losses import GE2ELoss
from utils.device import get_device, print_vram_usage
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.logger import get_logger

logger = get_logger(__name__)


def train_speaker_encoder(args):
    """Main training loop for the speaker encoder."""
    device = get_device()

    # Create mel extractor
    mel_extractor = create_mel_extractor()

    # Create dataset and dataloader
    dataset = SpeakerEncoderDataset(
        data_dir=args.data_dir,
        mel_extractor=mel_extractor,
        utterance_duration=1.6,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    # Create model
    model = SpeakerEncoder(
        input_dim=80,
        lstm_hidden_size=768,
        lstm_num_layers=3,
        embedding_dim=256,
    ).to(device)

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-5,
    )

    # Loss
    loss_fn = GE2ELoss()

    # Resume from checkpoint if exists
    start_epoch = 0
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    latest_ckpt = checkpoint_dir / "speaker_encoder_latest.pt"
    if latest_ckpt.exists() and not args.fresh:
        ckpt = load_checkpoint(str(latest_ckpt), model, optimizer, device)
        start_epoch = ckpt.get("epoch", 0) + 1
        logger.info(f"Resuming from epoch {start_epoch}")

    logger.info(f"Training speaker encoder for {args.epochs} epochs")
    logger.info(f"Batch size: {args.batch_size}, LR: {args.lr}")
    print_vram_usage("Before training")

    # Training loop
    model.train()
    for epoch in range(start_epoch, args.epochs):
        total_loss = 0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            mel = batch.to(device)  # (batch_size, n_mels, n_frames)

            # Forward pass
            embeddings = model(mel)  # (batch_size, 256)

            # GE2E loss
            # For single-speaker data, we treat each utterance as a "speaker"
            # and use a simplified contrastive approach
            speakers_per_batch = min(8, mel.size(0))
            utterances_per_speaker = mel.size(0) // speakers_per_batch

            if utterances_per_speaker < 2:
                # Not enough data for GE2E, use a simpler loss
                # Pull all embeddings together (single speaker)
                centroid = embeddings.mean(dim=0, keepdim=True)
                loss = -F.cosine_similarity(embeddings, centroid).mean()
            else:
                trimmed = embeddings[:speakers_per_batch * utterances_per_speaker]
                loss = loss_fn(trimmed, speakers_per_batch, utterances_per_speaker)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / max(num_batches, 1)
        logger.info(f"Epoch {epoch+1}: avg_loss={avg_loss:.4f}")

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_checkpoint(
                model, optimizer, epoch, avg_loss,
                str(checkpoint_dir / f"speaker_encoder_epoch{epoch+1}.pt"),
            )
            save_checkpoint(
                model, optimizer, epoch, avg_loss,
                str(latest_ckpt),
            )

    logger.info("Speaker encoder training complete!")
    print_vram_usage("After training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Speaker Encoder")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to audio data")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Checkpoint directory")
    parser.add_argument("--batch_size", type=int, default=40, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=500, help="Number of epochs")
    parser.add_argument("--save_every", type=int, default=50, help="Save every N epochs")
    parser.add_argument("--fresh", action="store_true", help="Start training from scratch")

    args = parser.parse_args()
    train_speaker_encoder(args)
