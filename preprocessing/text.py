"""
Text Processing Module
======================
Converts raw text into phoneme sequences for the TTS model.

Why phonemes instead of characters?
  - Characters are ambiguous: "read" can be /riːd/ or /rɛd/
  - Phonemes represent actual sounds, reducing ambiguity
  - Models converge faster and produce fewer pronunciation errors
  - Standard approach in modern TTS systems

Pipeline:
  Raw text → Normalize → Grapheme-to-Phoneme (G2P) → Phoneme IDs

We use the `g2p_en` library for English grapheme-to-phoneme conversion.
It uses CMU Pronouncing Dictionary + neural fallback for unknown words.
"""

import re
from typing import List

from utils.logger import get_logger

logger = get_logger(__name__)

# --- Phoneme Vocabulary ---
# ARPAbet phoneme set (used by CMU dict / g2p_en) plus special tokens.
# Each phoneme gets a unique integer ID for the model.

# Padding token (index 0) — used to pad sequences to equal length
# Space token — represents word boundaries
# Special tokens for punctuation that affects prosody

PAD = "_"
SOS = "^"  # Start of sequence
EOS = "$"  # End of sequence

# ARPAbet phonemes (39 phonemes + stress markers)
_ARPABET = [
    "AA", "AA0", "AA1", "AA2",
    "AE", "AE0", "AE1", "AE2",
    "AH", "AH0", "AH1", "AH2",
    "AO", "AO0", "AO1", "AO2",
    "AW", "AW0", "AW1", "AW2",
    "AY", "AY0", "AY1", "AY2",
    "B",
    "CH",
    "D", "DH",
    "EH", "EH0", "EH1", "EH2",
    "ER", "ER0", "ER1", "ER2",
    "EY", "EY0", "EY1", "EY2",
    "F",
    "G",
    "HH",
    "IH", "IH0", "IH1", "IH2",
    "IY", "IY0", "IY1", "IY2",
    "JH",
    "K",
    "L",
    "M",
    "N", "NG",
    "OW", "OW0", "OW1", "OW2",
    "OY", "OY0", "OY1", "OY2",
    "P",
    "R",
    "S", "SH",
    "T", "TH",
    "UH", "UH0", "UH1", "UH2",
    "UW", "UW0", "UW1", "UW2",
    "V",
    "W",
    "Y",
    "Z", "ZH",
]

# Punctuation that affects speech prosody (pauses, intonation)
_PUNCTUATION = [" ", ".", ",", "!", "?", ";", ":", "-", "\"", "'"]

# Build the complete symbol list
SYMBOLS = [PAD, SOS, EOS] + _PUNCTUATION + _ARPABET

# Create lookup tables
SYMBOL_TO_ID = {s: i for i, s in enumerate(SYMBOLS)}
ID_TO_SYMBOL = {i: s for i, s in enumerate(SYMBOLS)}

# Vocabulary size (needed by the embedding layer in Tacotron 2)
VOCAB_SIZE = len(SYMBOLS)


def text_to_phonemes(text: str) -> List[str]:
    """
    Convert English text to a list of ARPAbet phonemes.

    Args:
        text: Input text string (e.g., "Hello world")

    Returns:
        List of phoneme strings (e.g., ["HH", "AH0", "L", "OW1", " ", "W", "ER1", "L", "D"])
    """
    # Lazy import to avoid slow startup (g2p_en loads a model)
    from g2p_en import G2p

    # g2p_en is a singleton-like; creating multiple instances is fine
    # but we cache it for efficiency
    if not hasattr(text_to_phonemes, "_g2p"):
        text_to_phonemes._g2p = G2p()
        logger.info("G2P engine initialized")

    g2p = text_to_phonemes._g2p

    # Normalize text
    text = _normalize_text(text)

    # Convert to phonemes
    phonemes = g2p(text)

    # Filter out any phonemes not in our vocabulary
    phonemes = [p for p in phonemes if p in SYMBOL_TO_ID]

    return phonemes


def phonemes_to_ids(phonemes: List[str]) -> List[int]:
    """
    Convert a list of phoneme strings to integer IDs.

    Args:
        phonemes: List of phoneme strings

    Returns:
        List of integer IDs (ready for model input)
    """
    # Wrap with SOS and EOS tokens
    ids = [SYMBOL_TO_ID[SOS]]
    for p in phonemes:
        if p in SYMBOL_TO_ID:
            ids.append(SYMBOL_TO_ID[p])
        else:
            logger.warning(f"Unknown phoneme '{p}', skipping")
    ids.append(SYMBOL_TO_ID[EOS])
    return ids


def ids_to_phonemes(ids: List[int]) -> List[str]:
    """Reverse mapping: integer IDs back to phoneme strings."""
    return [ID_TO_SYMBOL.get(i, "?") for i in ids]


def text_to_sequence(text: str) -> List[int]:
    """
    Full pipeline: text → phonemes → integer IDs.
    This is the main entry point for the TTS model.

    Args:
        text: Raw English text

    Returns:
        List of integer IDs representing the phoneme sequence
    """
    phonemes = text_to_phonemes(text)
    ids = phonemes_to_ids(phonemes)
    logger.debug(f"Text: '{text}' → {len(ids)} tokens")
    return ids


def _normalize_text(text: str) -> str:
    """
    Normalize text before phoneme conversion:
    - Lowercase
    - Expand common abbreviations
    - Remove unsupported characters
    - Collapse whitespace

    Why normalize?
        Consistent input → consistent phoneme output.
        Without normalization, "Mr." and "Mister" would produce
        different phoneme sequences despite meaning the same thing.
    """
    text = text.strip()

    # Expand common abbreviations
    abbreviations = {
        "mr.": "mister",
        "mrs.": "missis",
        "dr.": "doctor",
        "st.": "saint",
        "jr.": "junior",
        "sr.": "senior",
        "prof.": "professor",
        "vs.": "versus",
        "etc.": "etcetera",
    }
    text_lower = text.lower()
    for abbr, expansion in abbreviations.items():
        text_lower = text_lower.replace(abbr, expansion)

    # Remove characters not in our vocabulary (keep letters, digits, basic punctuation)
    text_clean = re.sub(r"[^a-z0-9\s.,!?;:'\"-]", "", text_lower)

    # Collapse multiple spaces
    text_clean = re.sub(r"\s+", " ", text_clean).strip()

    return text_clean
