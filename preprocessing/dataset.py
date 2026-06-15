"""
PyTorch Dataset Classes
=======================
Custom Dataset implementations for each training phase:

1. SpeakerEncoderDataset — For GE2E speaker encoder training
2. TTSDataset — For Tacotron 2 training (text + audio → mel)
3. MelDataset — For HiFi-GAN vocoder training (mel → audio)

Each dataset handles its own data loading and preprocessing,
returning tensors ready for the corresponding model.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import random

from preprocessing.audio import load_audio, preprocess_audio
from preprocessing.mel import MelSpectrogramExtractor, create_mel_extractor
from preprocessing.text import text_to_sequence
from utils.logger import get_logger

logger = get_logger(__name__)


class SpeakerEncoderDataset(Dataset):
    """
    Dataset for GE2E speaker encoder training.

    For each sample, returns a random slice of mel spectrogram
    from a random utterance. The DataLoader groups utterances
    by speaker for the GE2E loss.

    The dataset expects:
    - A directory of WAV files per speaker
    - Structure: data_dir/speaker_id/utterance.wav

    For single-speaker fine-tuning, use the processed utterances
    directory directly.
    """

    def __init__(
        self,
        data_dir: str,
        mel_extractor: MelSpectrogramExtractor,
        utterance_duration: float = 1.6,
        sr: int = 22050,
    ):
        """
        Args:
            data_dir: Directory containing audio files
            mel_extractor: MelSpectrogramExtractor instance
            utterance_duration: Duration of each mel slice in seconds
            sr: Sample rate
        """
        self.mel_extractor = mel_extractor
        self.sr = sr
        self.utterance_duration = utterance_duration

        # Number of mel frames for the target duration
        self.n_frames = int(utterance_duration * sr / mel_extractor.hop_length)

        # Find all audio files
        data_path = Path(data_dir)
        self.audio_files = sorted(
            list(data_path.glob("*.wav")) + list(data_path.glob("**/*.wav"))
        )

        if len(self.audio_files) == 0:
            raise ValueError(f"No WAV files found in {data_dir}")

        logger.info(
            f"SpeakerEncoderDataset: {len(self.audio_files)} files, "
            f"{self.n_frames} frames per sample"
        )

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Returns a mel spectrogram slice of shape (n_mels, n_frames).

        If the audio is shorter than utterance_duration, it's padded.
        If longer, a random slice is taken.
        """
        audio, _ = load_audio(str(self.audio_files[idx]), self.sr)
        mel = self.mel_extractor.audio_to_mel(audio)  # (n_mels, total_frames)

        # Random slice or pad
        if mel.shape[1] >= self.n_frames:
            # Random start position
            start = random.randint(0, mel.shape[1] - self.n_frames)
            mel_slice = mel[:, start:start + self.n_frames]
        else:
            # Pad with zeros (silence)
            pad_width = self.n_frames - mel.shape[1]
            mel_slice = np.pad(mel, ((0, 0), (0, pad_width)), mode="constant")

        return torch.FloatTensor(mel_slice)


class TTSDataset(Dataset):
    """
    Dataset for Tacotron 2 training.

    Each sample contains:
    - Phoneme sequence (text input)
    - Mel spectrogram (target output)
    - Speaker embedding (conditioning vector)

    Expects a metadata.csv file with format:
        filename.wav|transcript text
    """

    def __init__(
        self,
        data_dir: str,
        metadata_file: str,
        mel_extractor: MelSpectrogramExtractor,
        speaker_embedding: Optional[np.ndarray] = None,
        sr: int = 22050,
    ):
        """
        Args:
            data_dir: Directory containing WAV files
            metadata_file: Path to metadata.csv
            mel_extractor: MelSpectrogramExtractor instance
            speaker_embedding: Pre-computed speaker embedding (256-d)
            sr: Sample rate
        """
        self.data_dir = Path(data_dir)
        self.mel_extractor = mel_extractor
        self.sr = sr

        # Default speaker embedding (zeros if not provided)
        if speaker_embedding is not None:
            self.speaker_embedding = torch.FloatTensor(speaker_embedding)
        else:
            self.speaker_embedding = torch.zeros(256)

        # Parse metadata
        self.samples = []
        with open(metadata_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and "|" in line:
                    parts = line.split("|", 1)
                    filename = parts[0].strip()
                    transcript = parts[1].strip()
                    if transcript and transcript != "[TRANSCRIPT NEEDED]":
                        self.samples.append((filename, transcript))

        if len(self.samples) == 0:
            raise ValueError(
                f"No valid samples found in {metadata_file}. "
                "Make sure transcripts are filled in (not '[TRANSCRIPT NEEDED]')."
            )

        logger.info(f"TTSDataset: {len(self.samples)} samples loaded")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """
        Returns a dict with:
            - 'text': phoneme ID tensor (L,)
            - 'mel': mel spectrogram tensor (n_mels, T)
            - 'speaker_embedding': speaker embedding tensor (256,)
            - 'gate': stop token target (T,) — 0s with 1 at the end
        """
        filename, transcript = self.samples[idx]
        audio_path = self.data_dir / filename

        # Text → phoneme IDs
        text_ids = text_to_sequence(transcript)
        text_tensor = torch.LongTensor(text_ids)

        # Audio → mel spectrogram
        audio = preprocess_audio(str(audio_path), self.sr)
        mel = self.mel_extractor.audio_to_mel(audio)
        mel_tensor = torch.FloatTensor(mel)

        # Gate target: all 0s except 1 at the last frame (stop signal)
        gate = torch.zeros(mel.shape[1])
        gate[-1] = 1.0

        return {
            "text": text_tensor,
            "mel": mel_tensor,
            "speaker_embedding": self.speaker_embedding,
            "gate": gate,
        }


class MelDataset(Dataset):
    """
    Dataset for HiFi-GAN vocoder training.

    Each sample contains:
    - Audio waveform segment
    - Corresponding mel spectrogram

    The model learns: mel spectrogram → audio waveform.
    """

    def __init__(
        self,
        data_dir: str,
        mel_extractor: MelSpectrogramExtractor,
        segment_size: int = 8192,
        sr: int = 22050,
    ):
        """
        Args:
            data_dir: Directory containing WAV files
            mel_extractor: MelSpectrogramExtractor instance
            segment_size: Audio segment length for training
            sr: Sample rate
        """
        self.data_dir = Path(data_dir)
        self.mel_extractor = mel_extractor
        self.segment_size = segment_size
        self.sr = sr

        # Find all WAV files
        self.audio_files = sorted(list(self.data_dir.glob("*.wav")))

        if len(self.audio_files) == 0:
            raise ValueError(f"No WAV files found in {data_dir}")

        logger.info(f"MelDataset: {len(self.audio_files)} files")

    def __len__(self):
        return len(self.audio_files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            - audio: waveform tensor (1, segment_size)
            - mel: mel spectrogram tensor (n_mels, n_frames)
        """
        audio, _ = load_audio(str(self.audio_files[idx]), self.sr)

        # Random segment of fixed size
        if len(audio) >= self.segment_size:
            start = random.randint(0, len(audio) - self.segment_size)
            audio = audio[start:start + self.segment_size]
        else:
            # Pad if too short
            audio = np.pad(audio, (0, self.segment_size - len(audio)))

        # Compute mel from the audio segment
        mel = self.mel_extractor.audio_to_mel(audio)

        audio_tensor = torch.FloatTensor(audio).unsqueeze(0)  # (1, segment_size)
        mel_tensor = torch.FloatTensor(mel)

        return audio_tensor, mel_tensor


def tts_collate_fn(batch: List[dict]) -> dict:
    """
    Custom collate function for TTSDataset.

    Pads text and mel sequences to the longest in the batch.
    This is needed because text and mel have variable lengths.

    Why custom collate?
        Default PyTorch collate expects all tensors to have the
        same shape. TTS data has variable-length text and audio,
        so we need to pad each batch manually.
    """
    # Find max lengths
    max_text_len = max(sample["text"].size(0) for sample in batch)
    max_mel_len = max(sample["mel"].size(1) for sample in batch)
    n_mels = batch[0]["mel"].size(0)

    # Pre-allocate padded tensors
    text_padded = torch.zeros(len(batch), max_text_len, dtype=torch.long)
    mel_padded = torch.zeros(len(batch), n_mels, max_mel_len)
    gate_padded = torch.zeros(len(batch), max_mel_len)
    speaker_embeddings = torch.stack([s["speaker_embedding"] for s in batch])

    # Track actual lengths (needed for masking in the model)
    text_lengths = torch.zeros(len(batch), dtype=torch.long)
    mel_lengths = torch.zeros(len(batch), dtype=torch.long)

    for i, sample in enumerate(batch):
        text_len = sample["text"].size(0)
        mel_len = sample["mel"].size(1)

        text_padded[i, :text_len] = sample["text"]
        mel_padded[i, :, :mel_len] = sample["mel"]
        gate_padded[i, :mel_len] = sample["gate"]

        text_lengths[i] = text_len
        mel_lengths[i] = mel_len

    return {
        "text": text_padded,
        "text_lengths": text_lengths,
        "mel": mel_padded,
        "mel_lengths": mel_lengths,
        "gate": gate_padded,
        "speaker_embedding": speaker_embeddings,
    }
