"""
End-to-End Inference Pipeline
==============================
Connects Speaker Encoder → Tacotron 2 → HiFi-GAN to generate
cloned speech from text + voice samples.

This module loads all three models and provides a simple API:

    cloner = VoiceCloner(checkpoint_dir="checkpoints")
    audio = cloner.clone_voice(
        text="Hello, this is a test.",
        voice_samples=["sample1.wav", "sample2.wav"]
    )

The inference pipeline:
    1. Load and preprocess voice samples
    2. Extract speaker embedding (Speaker Encoder)
    3. Convert text to phonemes
    4. Generate mel spectrogram (Tacotron 2)
    5. Convert mel to audio waveform (HiFi-GAN)
    6. Return audio as numpy array
"""

import sys
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.speaker_encoder import SpeakerEncoder
from models.tacotron2 import Tacotron2
from models.hifigan import Generator
from preprocessing.audio import load_audio, preprocess_audio, save_audio
from preprocessing.mel import MelSpectrogramExtractor, create_mel_extractor
from preprocessing.text import text_to_sequence, VOCAB_SIZE
from utils.device import get_device, print_vram_usage
from utils.logger import get_logger

logger = get_logger(__name__)


class VoiceCloner:
    """
    High-level voice cloning API.

    Loads all three models and provides a simple interface for
    generating cloned speech.

    Usage:
        cloner = VoiceCloner(checkpoint_dir="checkpoints")
        audio = cloner.clone_voice("Hello!", ["voice_sample.wav"])
        save_audio(audio, "output.wav")
    """

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        device: torch.device = None,
    ):
        """
        Initialize the voice cloner by loading all models.

        Args:
            checkpoint_dir: Directory containing model checkpoints
            device: Device to run on (auto-detect if None)
        """
        self.device = device or get_device()
        self.checkpoint_dir = Path(checkpoint_dir)
        self.mel_extractor = create_mel_extractor()

        # Load models
        self._load_speaker_encoder()
        self._load_tacotron2()
        self._load_vocoder()

        print_vram_usage("Models loaded")

    def _load_speaker_encoder(self):
        """Load the speaker encoder model."""
        self.speaker_encoder = SpeakerEncoder(
            input_dim=80,
            lstm_hidden_size=768,
            lstm_num_layers=3,
            embedding_dim=256,
        ).to(self.device)

        ckpt_path = self.checkpoint_dir / "speaker_encoder_latest.pt"
        if ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
            self.speaker_encoder.load_state_dict(ckpt["model_state_dict"])
            logger.info("Speaker encoder loaded from checkpoint")
        else:
            logger.warning(
                f"No speaker encoder checkpoint found at {ckpt_path}. "
                "Using randomly initialized weights (will not produce good embeddings)."
            )

        self.speaker_encoder.eval()

    def _load_tacotron2(self):
        """Load the Tacotron 2 Lite model."""
        self.tacotron2 = Tacotron2(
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
        ).to(self.device)

        ckpt_path = self.checkpoint_dir / "tacotron2_latest.pt"
        if ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
            self.tacotron2.load_state_dict(ckpt["model_state_dict"])
            logger.info("Tacotron 2 loaded from checkpoint")
        else:
            logger.warning(
                f"No Tacotron 2 checkpoint found at {ckpt_path}. "
                "Using randomly initialized weights."
            )

        self.tacotron2.eval()

    def _load_vocoder(self):
        """Load the HiFi-GAN V2 generator."""
        self.vocoder = Generator(
            input_channels=80,
            upsample_initial_channel=128,
            upsample_rates=[8, 8, 2, 2],
            upsample_kernel_sizes=[16, 16, 4, 4],
            resblock_kernel_sizes=[3, 7, 11],
            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        ).to(self.device)

        ckpt_path = self.checkpoint_dir / "vocoder_latest.pt"
        if ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
            self.vocoder.load_state_dict(ckpt["generator"])
            logger.info("HiFi-GAN vocoder loaded from checkpoint")
        else:
            logger.warning(
                f"No vocoder checkpoint found at {ckpt_path}. "
                "Using randomly initialized weights."
            )

        self.vocoder.eval()
        # Remove weight norm for faster inference
        try:
            self.vocoder.remove_weight_norm()
        except Exception:
            pass

    @torch.no_grad()
    def extract_speaker_embedding(
        self,
        audio_paths: List[str],
    ) -> torch.Tensor:
        """
        Extract speaker embedding from one or more voice samples.

        Multiple samples are processed individually and their
        embeddings are averaged for a more robust representation.

        Args:
            audio_paths: List of paths to WAV files

        Returns:
            Speaker embedding tensor (1, 256)
        """
        embeddings = []

        for path in audio_paths:
            # Preprocess audio
            audio = preprocess_audio(path, target_sr=22050)

            # Convert to mel spectrogram
            mel = self.mel_extractor.audio_to_mel(audio)
            mel_tensor = torch.FloatTensor(mel).unsqueeze(0).to(self.device)

            # Extract embedding using sliding window
            embedding = self.speaker_encoder.compute_partial_embeddings(mel_tensor)
            embeddings.append(embedding)

        # Average all embeddings
        avg_embedding = torch.mean(torch.stack(embeddings), dim=0)
        avg_embedding = torch.nn.functional.normalize(avg_embedding, p=2, dim=1)

        logger.info(f"Speaker embedding extracted from {len(audio_paths)} samples")
        return avg_embedding

    @torch.no_grad()
    def synthesize_mel(
        self,
        text: str,
        speaker_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generate mel spectrogram from text and speaker embedding.

        Args:
            text: Input text string
            speaker_embedding: Speaker embedding (1, 256)

        Returns:
            Mel spectrogram tensor (1, 80, T)
        """
        # Text to phoneme IDs
        text_ids = text_to_sequence(text)
        text_tensor = torch.LongTensor(text_ids).unsqueeze(0).to(self.device)

        # Generate mel
        mel_output, alignments = self.tacotron2.inference(
            text_tensor, speaker_embedding
        )

        logger.info(
            f"Synthesized mel: {mel_output.shape[2]} frames "
            f"({mel_output.shape[2] * 256 / 22050:.2f}s)"
        )
        return mel_output

    @torch.no_grad()
    def mel_to_audio(self, mel: torch.Tensor) -> np.ndarray:
        """
        Convert mel spectrogram to audio waveform using the vocoder.

        Args:
            mel: Mel spectrogram (1, 80, T)

        Returns:
            Audio waveform as numpy array
        """
        audio = self.vocoder(mel)
        audio = audio.squeeze().cpu().numpy()

        # Clip to [-1, 1] and ensure no artifacts
        audio = np.clip(audio, -1.0, 1.0)

        return audio

    def clone_voice(
        self,
        text: str,
        voice_samples: List[str],
        output_path: Optional[str] = None,
    ) -> np.ndarray:
        """
        Complete voice cloning pipeline.

        Takes text and voice samples, returns generated audio.

        Args:
            text: Text to speak
            voice_samples: List of paths to voice sample WAV files
            output_path: Optional path to save the output WAV file

        Returns:
            Generated audio as numpy array (22,050 Hz, mono)
        """
        logger.info(f"Cloning voice: '{text[:50]}...' with {len(voice_samples)} samples")

        # Step 1: Extract speaker embedding
        speaker_embedding = self.extract_speaker_embedding(voice_samples)

        # Step 2: Generate mel spectrogram
        mel = self.synthesize_mel(text, speaker_embedding)

        # Step 3: Convert to audio
        audio = self.mel_to_audio(mel)

        # Step 4: Save if requested
        if output_path:
            save_audio(audio, output_path, sr=22050)
            logger.info(f"Audio saved to {output_path}")

        return audio
