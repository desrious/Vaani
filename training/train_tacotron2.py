"""
Tacotron 2 Lite Training Script
================================
Trains the TTS model to generate mel spectrograms from text + speaker embedding.

Uses mixed-precision (FP16) training to fit within 8 GB VRAM.
Pre-computed speaker embeddings are used as conditioning.

Usage:
    python -m training.train_tacotron2 --data_dir datasets/processed --metadata datasets/processed/metadata.csv
"""

import argparse
import sys
from pathlib import Path
from tqdm import tqdm

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.tacotron2 import Tacotron2
from preprocessing.dataset import TTSDataset, tts_collate_fn
from preprocessing.mel import create_mel_extractor
from preprocessing.text import VOCAB_SIZE
from training.losses import Tacotron2Loss
from utils.device import get_device, print_vram_usage
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.logger import get_logger

logger = get_logger(__name__)


def train_tacotron2(args):
    """Main training loop for Tacotron 2 Lite."""
    device = get_device()

    # Create mel extractor
    mel_extractor = create_mel_extractor()

    # Load pre-computed speaker embedding (if available)
    speaker_embedding = None
    if args.speaker_embedding:
        speaker_embedding = torch.load(args.speaker_embedding, weights_only=True).numpy()
        logger.info(f"Loaded speaker embedding: shape {speaker_embedding.shape}")

    # Create dataset
    dataset = TTSDataset(
        data_dir=args.data_dir,
        metadata_file=args.metadata,
        mel_extractor=mel_extractor,
        speaker_embedding=speaker_embedding,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=tts_collate_fn,
        drop_last=True,
    )

    # Create model
    model = Tacotron2(
        vocab_size=VOCAB_SIZE,
        n_mels=80,
        embedding_dim=256,
        encoder_num_conv=3,
        encoder_conv_channels=256,
        encoder_lstm_units=256,
        speaker_dim=256,
        prenet_layers=[128, 128],
        decoder_lstm_units=512,
        attention_dim=64,
        attention_filters=32,
        attention_kernel_size=31,
        max_decoder_steps=1000,
        gate_threshold=0.5,
        reduction_factor=2,
        postnet_num_conv=4,
        postnet_channels=256,
        postnet_kernel=5,
    ).to(device)

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Tacotron 2 Lite: {param_count:.1f}M parameters")

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-6,
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

    # Loss
    loss_fn = Tacotron2Loss()

    # Mixed precision scaler (essential for 8 GB VRAM)
    scaler = GradScaler("cuda") if args.use_fp16 else None

    # Resume from checkpoint
    start_epoch = 0
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    latest_ckpt = checkpoint_dir / "tacotron2_latest.pt"
    if latest_ckpt.exists() and not args.fresh:
        ckpt = load_checkpoint(str(latest_ckpt), model, optimizer, device)
        start_epoch = ckpt.get("epoch", 0) + 1
        logger.info(f"Resuming from epoch {start_epoch}")

    logger.info(f"Training Tacotron 2 Lite for {args.epochs} epochs")
    logger.info(f"Batch size: {args.batch_size}, LR: {args.lr}, FP16: {args.use_fp16}")
    print_vram_usage("Before training")

    # Training loop
    model.train()
    for epoch in range(start_epoch, args.epochs):
        total_loss = 0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            # Move to device
            text = batch["text"].to(device)
            text_lengths = batch["text_lengths"].to(device)
            mel = batch["mel"].to(device)
            gate = batch["gate"].to(device)
            speaker_emb = batch["speaker_embedding"].to(device)

            optimizer.zero_grad()

            if args.use_fp16:
                # Mixed precision forward pass
                with autocast("cuda"):
                    mel_out, mel_post, gate_out, alignments = model(
                        text, text_lengths, mel, speaker_emb
                    )
                    loss = loss_fn(mel_out, mel_post, gate_out, mel, gate)

                # Scaled backward pass
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                mel_out, mel_post, gate_out, alignments = model(
                    text, text_lengths, mel, speaker_emb
                )
                loss = loss_fn(mel_out, mel_post, gate_out, mel, gate)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        avg_loss = total_loss / max(num_batches, 1)
        logger.info(
            f"Epoch {epoch+1}: avg_loss={avg_loss:.4f}, "
            f"lr={scheduler.get_last_lr()[0]:.6f}"
        )

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_checkpoint(
                model, optimizer, epoch, avg_loss,
                str(checkpoint_dir / f"tacotron2_epoch{epoch+1}.pt"),
            )
            save_checkpoint(
                model, optimizer, epoch, avg_loss,
                str(latest_ckpt),
            )

    logger.info("Tacotron 2 Lite training complete!")
    print_vram_usage("After training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Tacotron 2 Lite")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--metadata", type=str, required=True)
    parser.add_argument("--speaker_embedding", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--use_fp16", action="store_true", default=True)
    parser.add_argument("--fresh", action="store_true")

    args = parser.parse_args()
    train_tacotron2(args)
