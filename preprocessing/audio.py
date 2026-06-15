"""
Audio Preprocessing Module
==========================
Handles all raw audio operations:
  - Loading audio files
  - Resampling to target sample rate (22,050 Hz)
  - Converting to mono
  - Volume normalization
  - Silence trimming
  - Splitting long recordings into utterances

This is the FIRST step in the pipeline. Raw recordings go in,
clean, normalized audio clips come out.

Design choice: We use librosa for loading/resampling and scipy for
WAV writing because librosa handles format conversion gracefully
while scipy writes clean 16-bit PCM WAV files.
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple, List

from utils.logger import get_logger

logger = get_logger(__name__)


def load_audio(filepath: str, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
    """
    Load an audio file and resample to target sample rate.

    Args:
        filepath: Path to the audio file (WAV, MP3, FLAC, etc.)
        target_sr: Target sample rate (default 22,050 Hz)

    Returns:
        Tuple of (audio_array, sample_rate)
        audio_array is float32 in range [-1, 1], mono

    Why 22,050 Hz?
        Standard for TTS. Higher rates (44.1k, 48k) waste compute
        without improving speech quality. Lower rates lose fidelity.
    """
    # librosa.load automatically:
    #   1. Converts to mono (if stereo)
    #   2. Resamples to target_sr
    #   3. Returns float32 in [-1, 1]
    audio, sr = librosa.load(filepath, sr=target_sr, mono=True)
    logger.debug(f"Loaded {filepath}: {len(audio)/sr:.2f}s at {sr} Hz")
    return audio, sr


def normalize_volume(audio: np.ndarray, target_peak_db: float = -3.0) -> np.ndarray:
    """
    Normalize audio volume so the peak reaches target_peak_db.

    Args:
        audio: Audio array (float32)
        target_peak_db: Target peak level in dB (default -3 dB)

    Returns:
        Volume-normalized audio array

    Why -3 dB?
        Leaves headroom to prevent clipping during processing.
        0 dB = absolute maximum, so -3 dB is a safe peak target.
    """
    peak = np.max(np.abs(audio))
    if peak == 0:
        logger.warning("Audio is silent (all zeros), skipping normalization")
        return audio

    target_peak = 10 ** (target_peak_db / 20)  # Convert dB to linear
    audio = audio * (target_peak / peak)
    return audio


def trim_silence(audio: np.ndarray, sr: int, top_db: int = 20) -> np.ndarray:
    """
    Remove leading and trailing silence from audio.

    Args:
        audio: Audio array
        sr: Sample rate
        top_db: Threshold in dB below the peak to consider as silence

    Returns:
        Trimmed audio array

    Why top_db=20?
        20 dB below peak is a good threshold for detecting silence
        in clean recordings. Lower values (10) keep more silence,
        higher values (30) trim more aggressively.
    """
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    original_len = len(audio) / sr
    trimmed_len = len(trimmed) / sr
    logger.debug(
        f"Trimmed silence: {original_len:.2f}s -> {trimmed_len:.2f}s "
        f"(removed {original_len - trimmed_len:.2f}s)"
    )
    return trimmed


def split_into_utterances(
    audio: np.ndarray,
    sr: int,
    min_length: float = 1.0,
    max_length: float = 10.0,
    top_db: int = 25,
) -> List[np.ndarray]:
    """
    Split a long audio recording into shorter utterance clips.

    Uses silence detection to find natural break points, then
    ensures each clip is within the min/max length bounds.

    Args:
        audio: Full audio recording
        sr: Sample rate
        min_length: Minimum clip length in seconds
        max_length: Maximum clip length in seconds
        top_db: Silence detection threshold

    Returns:
        List of audio arrays (each is one utterance)

    Why split by silence?
        Cutting at silence boundaries produces natural-sounding clips.
        Cutting mid-word would create artifacts and hurt model training.
    """
    # Find non-silent intervals
    intervals = librosa.effects.split(audio, top_db=top_db)

    utterances = []
    current_chunk = np.array([], dtype=np.float32)
    min_samples = int(min_length * sr)
    max_samples = int(max_length * sr)

    for start, end in intervals:
        segment = audio[start:end]

        # If adding this segment would exceed max_length, save current chunk
        if len(current_chunk) + len(segment) > max_samples and len(current_chunk) >= min_samples:
            utterances.append(current_chunk)
            current_chunk = segment
        else:
            # Concatenate with a tiny silence gap between segments
            if len(current_chunk) > 0:
                gap = np.zeros(int(0.1 * sr), dtype=np.float32)  # 100ms gap
                current_chunk = np.concatenate([current_chunk, gap, segment])
            else:
                current_chunk = segment

    # Don't forget the last chunk
    if len(current_chunk) >= min_samples:
        utterances.append(current_chunk)

    logger.info(f"Split into {len(utterances)} utterances")
    return utterances


def preprocess_audio(
    filepath: str,
    target_sr: int = 22050,
    target_peak_db: float = -3.0,
    trim_top_db: int = 20,
) -> np.ndarray:
    """
    Complete preprocessing pipeline for a single audio file:
    Load → Resample → Normalize → Trim silence.

    This is the convenience function most other modules should call.
    """
    audio, sr = load_audio(filepath, target_sr)
    audio = normalize_volume(audio, target_peak_db)
    audio = trim_silence(audio, sr, trim_top_db)
    return audio


def save_audio(audio: np.ndarray, filepath: str, sr: int = 22050):
    """
    Save audio array as a WAV file.

    Args:
        audio: Audio array (float32, [-1, 1])
        filepath: Output path
        sr: Sample rate
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr, subtype="PCM_16")
    logger.debug(f"Saved audio: {path} ({len(audio)/sr:.2f}s)")


def preprocess_dataset(
    input_dir: str,
    output_dir: str,
    target_sr: int = 22050,
):
    """
    Preprocess an entire directory of raw recordings.

    Reads all WAV/MP3/FLAC files from input_dir, preprocesses each,
    splits into utterances, and saves to output_dir with a metadata.csv.

    Args:
        input_dir: Directory containing raw recordings
        output_dir: Directory to save processed utterances
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all audio files
    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    audio_files = [
        f for f in input_path.iterdir()
        if f.suffix.lower() in audio_extensions
    ]

    if not audio_files:
        logger.warning(f"No audio files found in {input_dir}")
        return

    logger.info(f"Found {len(audio_files)} audio files in {input_dir}")

    metadata_lines = []
    utterance_idx = 0

    for audio_file in sorted(audio_files):
        logger.info(f"Processing: {audio_file.name}")

        # Full preprocessing
        audio = preprocess_audio(str(audio_file), target_sr)

        # Split into utterances
        utterances = split_into_utterances(audio, target_sr)

        for utt in utterances:
            filename = f"utterance_{utterance_idx:04d}.wav"
            save_audio(utt, str(output_path / filename), target_sr)
            # Placeholder transcript — user needs to provide real transcripts
            metadata_lines.append(f"{filename}|[TRANSCRIPT NEEDED]")
            utterance_idx += 1

    # Write metadata file
    metadata_path = output_path / "metadata.csv"
    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write("\n".join(metadata_lines))

    logger.info(
        f"Preprocessing complete: {utterance_idx} utterances saved to {output_dir}"
    )
    logger.info(
        f"IMPORTANT: Edit {metadata_path} to add transcripts for each utterance"
    )
