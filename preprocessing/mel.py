"""
Mel Spectrogram Extraction Module
==================================
Converts audio waveforms into mel spectrograms — the core representation
used by both the TTS model (output) and vocoder (input).

A mel spectrogram is a time-frequency representation where:
  - X axis = time (frames)
  - Y axis = frequency (mel-scaled, 80 channels)
  - Values = energy in dB

Why mel scale?
  The mel scale approximates human hearing: frequencies are spaced
  logarithmically, matching how our ears perceive pitch. This makes
  mel spectrograms more perceptually meaningful than linear spectrograms.

Why 80 channels?
  Standard for Tacotron-family models. Enough detail for high-quality
  speech reconstruction, compact enough for efficient processing.
"""

import torch
import numpy as np
import librosa
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class MelSpectrogramExtractor:
    """
    Extracts mel spectrograms from audio waveforms.

    This class encapsulates all mel spectrogram parameters to ensure
    consistency across the entire pipeline (preprocessing, training,
    inference). All modules use the SAME extractor instance.

    Attributes:
        sr: Sample rate (22,050 Hz)
        n_fft: FFT window size (1024)
        hop_length: Hop between frames (256 samples ≈ 11.6ms)
        win_length: Window length (1024 samples ≈ 46.4ms)
        n_mels: Number of mel channels (80)
        fmin: Minimum frequency (0 Hz)
        fmax: Maximum frequency (8000 Hz)
    """

    def __init__(
        self,
        sr: int = 22050,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        n_mels: int = 80,
        fmin: float = 0,
        fmax: float = 8000,
        ref_level_db: float = 20,
        min_level_db: float = -100,
    ):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.ref_level_db = ref_level_db
        self.min_level_db = min_level_db

        # Pre-compute the mel filterbank matrix (80 x 513)
        # This is a fixed matrix, computed once and reused
        self.mel_basis = librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        )

    def audio_to_mel(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert audio waveform to mel spectrogram.

        Pipeline:
        1. STFT → complex spectrogram
        2. |STFT|² → power spectrogram
        3. Mel filterbank → mel spectrogram
        4. Log scale → log mel spectrogram
        5. Normalize → values in [-1, 1] range

        Args:
            audio: Audio waveform (float32, [-1, 1])

        Returns:
            Mel spectrogram: numpy array of shape (n_mels, n_frames)
            Values are normalized to approximately [-1, 1] range
        """
        # Step 1-3: librosa.feature.melspectrogram does STFT + mel filterbank
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=self.fmax,
            power=2.0,  # Power spectrogram (magnitude squared)
        )

        # Step 4: Convert to dB scale (log)
        mel_spec_db = self._amplitude_to_db(mel_spec)

        # Step 5: Normalize to approximately [-1, 1]
        mel_spec_norm = self._normalize(mel_spec_db)

        return mel_spec_norm.astype(np.float32)

    def audio_to_mel_tensor(self, audio: np.ndarray) -> torch.Tensor:
        """
        Convert audio to mel spectrogram as a PyTorch tensor.
        Convenience method for use in training pipelines.

        Returns:
            Tensor of shape (n_mels, n_frames)
        """
        mel = self.audio_to_mel(audio)
        return torch.FloatTensor(mel)

    def _amplitude_to_db(self, mel_spec: np.ndarray) -> np.ndarray:
        """
        Convert amplitude/power spectrogram to dB scale.

        Why dB?
          Human perception of loudness is logarithmic. Converting to dB
          makes the values more perceptually uniform, which helps the
          neural network learn more effectively.
        """
        # 10 * log10(S) with a floor to prevent log(0)
        mel_db = 10.0 * np.log10(np.maximum(1e-10, mel_spec))
        mel_db = mel_db - self.ref_level_db
        return mel_db

    def _normalize(self, mel_db: np.ndarray) -> np.ndarray:
        """
        Normalize dB values to approximately [-1, 1] range.

        This makes training more stable by keeping values in a
        bounded range. The min_level_db acts as the floor.
        """
        # Clip to [min_level_db, 0] then scale to [-1, 1]
        mel_clipped = np.clip(mel_db, self.min_level_db, 0)
        mel_norm = mel_clipped / (-self.min_level_db)  # Scale to [0, 1]
        mel_norm = 2 * mel_norm - 1  # Scale to [-1, 1]
        return mel_norm

    def denormalize(self, mel_norm: np.ndarray) -> np.ndarray:
        """
        Reverse the normalization (for vocoder input).
        Maps from [-1, 1] back to dB scale.
        """
        mel_01 = (mel_norm + 1) / 2  # [-1, 1] → [0, 1]
        mel_db = mel_01 * (-self.min_level_db)  # [0, 1] → [0, |min_level_db|]
        mel_db = mel_db + self.min_level_db  # Shift to [min_level_db, 0]
        mel_db = mel_db + self.ref_level_db
        return mel_db

    def get_num_frames(self, audio_length: int) -> int:
        """
        Calculate number of mel frames for a given audio length.
        Useful for pre-allocating tensors.
        """
        return (audio_length - self.n_fft) // self.hop_length + 1


def create_mel_extractor(config: dict = None) -> MelSpectrogramExtractor:
    """
    Factory function to create a MelSpectrogramExtractor from a config dict.
    If no config provided, uses default values.
    """
    if config is None:
        return MelSpectrogramExtractor()

    mel_config = config.get("mel", {})
    audio_config = config.get("audio", {})

    return MelSpectrogramExtractor(
        sr=audio_config.get("sample_rate", 22050),
        n_fft=mel_config.get("n_fft", 1024),
        hop_length=mel_config.get("hop_length", 256),
        win_length=mel_config.get("win_length", 1024),
        n_mels=mel_config.get("n_mels", 80),
        fmin=mel_config.get("fmin", 0),
        fmax=mel_config.get("fmax", 8000),
        ref_level_db=mel_config.get("ref_level_db", 20),
        min_level_db=mel_config.get("min_level_db", -100),
    )
