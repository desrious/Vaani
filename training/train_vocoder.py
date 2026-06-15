"""
HiFi-GAN V2 Vocoder Training Script
=====================================
Trains the vocoder to convert mel spectrograms into audio waveforms.

Uses GAN training with:
  - Generator: learns mel → audio mapping
  - Multi-Period Discriminator (MPD): detects periodic artifacts
  - Multi-Scale Discriminator (MSD): detects multi-scale artifacts

FP16 mixed precision is used to fit within 8 GB VRAM.

Usage:
    python -m training.train_vocoder --data_dir datasets/processed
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

from models.hifigan import Generator, MultiPeriodDiscriminator, MultiScaleDiscriminator
from preprocessing.dataset import MelDataset
from preprocessing.mel import create_mel_extractor, MelSpectrogramExtractor
from training.losses import (
    generator_loss, discriminator_loss,
    feature_matching_loss, mel_spectrogram_loss,
)
from utils.device import get_device, print_vram_usage
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.logger import get_logger

logger = get_logger(__name__)


def train_vocoder(args):
    """Main training loop for HiFi-GAN V2."""
    device = get_device()

    # Mel extractor (for computing mel loss during training)
    mel_extractor = create_mel_extractor()

    # Dataset
    dataset = MelDataset(
        data_dir=args.data_dir,
        mel_extractor=mel_extractor,
        segment_size=args.segment_size,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    # Models
    generator = Generator(
        input_channels=80,
        upsample_initial_channel=128,
        upsample_rates=[8, 8, 2, 2],
        upsample_kernel_sizes=[16, 16, 4, 4],
        resblock_kernel_sizes=[3, 7, 11],
        resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    ).to(device)

    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)

    g_params = sum(p.numel() for p in generator.parameters()) / 1e6
    logger.info(f"Generator: {g_params:.1f}M parameters")

    # Optimizers (separate for G and D, standard in GAN training)
    optim_g = optim.AdamW(
        generator.parameters(), lr=args.lr, betas=(0.8, 0.99)
    )
    optim_d = optim.AdamW(
        list(mpd.parameters()) + list(msd.parameters()),
        lr=args.lr, betas=(0.8, 0.99),
    )

    # LR schedulers
    sched_g = optim.lr_scheduler.ExponentialLR(optim_g, gamma=0.999)
    sched_d = optim.lr_scheduler.ExponentialLR(optim_d, gamma=0.999)

    # Mixed precision
    scaler_g = GradScaler("cuda") if args.use_fp16 else None
    scaler_d = GradScaler("cuda") if args.use_fp16 else None

    # Resume
    start_epoch = 0
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    latest_ckpt = checkpoint_dir / "vocoder_latest.pt"
    if latest_ckpt.exists() and not args.fresh:
        ckpt = torch.load(str(latest_ckpt), map_location=device, weights_only=False)
        generator.load_state_dict(ckpt["generator"])
        mpd.load_state_dict(ckpt["mpd"])
        msd.load_state_dict(ckpt["msd"])
        optim_g.load_state_dict(ckpt["optim_g"])
        optim_d.load_state_dict(ckpt["optim_d"])
        start_epoch = ckpt.get("epoch", 0) + 1
        logger.info(f"Resuming from epoch {start_epoch}")

    logger.info(f"Training HiFi-GAN V2 for {args.epochs} epochs")
    logger.info(f"Batch size: {args.batch_size}, LR: {args.lr}, FP16: {args.use_fp16}")
    print_vram_usage("Before training")

    # Training
    lambda_mel = 45.0
    lambda_feat = 2.0

    for epoch in range(start_epoch, args.epochs):
        generator.train()
        mpd.train()
        msd.train()

        total_g_loss = 0
        total_d_loss = 0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for audio_real, mel_real in pbar:
            audio_real = audio_real.to(device)  # (B, 1, segment_size)
            mel_real = mel_real.to(device)       # (B, 80, T_mel)

            # ===== Train Discriminator =====
            optim_d.zero_grad()

            if args.use_fp16:
                with autocast("cuda"):
                    audio_fake = generator(mel_real)
                    # Trim to match lengths
                    min_len = min(audio_real.size(2), audio_fake.size(2))
                    audio_real_t = audio_real[:, :, :min_len]
                    audio_fake_t = audio_fake[:, :, :min_len].detach()

                    # MPD
                    mpd_real, _ = mpd(audio_real_t)
                    mpd_fake, _ = mpd(audio_fake_t)
                    loss_mpd = discriminator_loss(mpd_real, mpd_fake)

                    # MSD
                    msd_real, _ = msd(audio_real_t)
                    msd_fake, _ = msd(audio_fake_t)
                    loss_msd = discriminator_loss(msd_real, msd_fake)

                    loss_d = loss_mpd + loss_msd

                scaler_d.scale(loss_d).backward()
                scaler_d.step(optim_d)
                scaler_d.update()
            else:
                audio_fake = generator(mel_real)
                min_len = min(audio_real.size(2), audio_fake.size(2))
                audio_real_t = audio_real[:, :, :min_len]
                audio_fake_t = audio_fake[:, :, :min_len].detach()

                mpd_real, _ = mpd(audio_real_t)
                mpd_fake, _ = mpd(audio_fake_t)
                msd_real, _ = msd(audio_real_t)
                msd_fake, _ = msd(audio_fake_t)

                loss_d = discriminator_loss(mpd_real, mpd_fake) + discriminator_loss(msd_real, msd_fake)
                loss_d.backward()
                optim_d.step()

            # ===== Train Generator =====
            optim_g.zero_grad()

            if args.use_fp16:
                with autocast("cuda"):
                    audio_fake = generator(mel_real)
                    min_len = min(audio_real.size(2), audio_fake.size(2))
                    audio_real_t = audio_real[:, :, :min_len]
                    audio_fake_t = audio_fake[:, :, :min_len]

                    # Mel reconstruction loss
                    mel_fake = mel_extractor.audio_to_mel_tensor(
                        audio_fake_t.squeeze(1)[0].detach().cpu().numpy()
                    ).unsqueeze(0).to(device)
                    mel_real_t = mel_real[:1, :, :mel_fake.size(2)]
                    loss_mel = mel_spectrogram_loss(mel_real_t, mel_fake) * lambda_mel

                    # Adversarial + feature matching
                    mpd_fake, mpd_fake_feat = mpd(audio_fake_t)
                    msd_fake, msd_fake_feat = msd(audio_fake_t)
                    _, mpd_real_feat = mpd(audio_real_t)
                    _, msd_real_feat = msd(audio_real_t)

                    loss_gen = generator_loss(mpd_fake) + generator_loss(msd_fake)
                    loss_fm = (
                        feature_matching_loss(mpd_real_feat, mpd_fake_feat) +
                        feature_matching_loss(msd_real_feat, msd_fake_feat)
                    ) * lambda_feat

                    loss_g = loss_gen + loss_fm + loss_mel

                scaler_g.scale(loss_g).backward()
                scaler_g.step(optim_g)
                scaler_g.update()
            else:
                audio_fake = generator(mel_real)
                min_len = min(audio_real.size(2), audio_fake.size(2))
                audio_real_t = audio_real[:, :, :min_len]
                audio_fake_t = audio_fake[:, :, :min_len]

                mel_fake = mel_extractor.audio_to_mel_tensor(
                    audio_fake_t.squeeze(1)[0].detach().cpu().numpy()
                ).unsqueeze(0).to(device)
                mel_real_t = mel_real[:1, :, :mel_fake.size(2)]
                loss_mel = mel_spectrogram_loss(mel_real_t, mel_fake) * lambda_mel

                mpd_fake, mpd_fake_feat = mpd(audio_fake_t)
                msd_fake, msd_fake_feat = msd(audio_fake_t)
                _, mpd_real_feat = mpd(audio_real_t)
                _, msd_real_feat = msd(audio_real_t)

                loss_gen = generator_loss(mpd_fake) + generator_loss(msd_fake)
                loss_fm = (
                    feature_matching_loss(mpd_real_feat, mpd_fake_feat) +
                    feature_matching_loss(msd_real_feat, msd_fake_feat)
                ) * lambda_feat

                loss_g = loss_gen + loss_fm + loss_mel
                loss_g.backward()
                optim_g.step()

            total_g_loss += loss_g.item()
            total_d_loss += loss_d.item()
            num_batches += 1

            pbar.set_postfix(g_loss=f"{loss_g.item():.4f}", d_loss=f"{loss_d.item():.4f}")

        sched_g.step()
        sched_d.step()

        avg_g = total_g_loss / max(num_batches, 1)
        avg_d = total_d_loss / max(num_batches, 1)
        logger.info(f"Epoch {epoch+1}: g_loss={avg_g:.4f}, d_loss={avg_d:.4f}")

        # Save
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            torch.save({
                "generator": generator.state_dict(),
                "mpd": mpd.state_dict(),
                "msd": msd.state_dict(),
                "optim_g": optim_g.state_dict(),
                "optim_d": optim_d.state_dict(),
                "epoch": epoch,
            }, str(checkpoint_dir / f"vocoder_epoch{epoch+1}.pt"))

            torch.save({
                "generator": generator.state_dict(),
                "mpd": mpd.state_dict(),
                "msd": msd.state_dict(),
                "optim_g": optim_g.state_dict(),
                "optim_d": optim_d.state_dict(),
                "epoch": epoch,
            }, str(latest_ckpt))

    logger.info("HiFi-GAN V2 training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train HiFi-GAN V2 Vocoder")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--segment_size", type=int, default=8192)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--use_fp16", action="store_true", default=True)
    parser.add_argument("--fresh", action="store_true")

    args = parser.parse_args()
    train_vocoder(args)
