# VAANI — AI Voice Cloning Studio

A complete **voice cloning system** built from scratch using PyTorch, FastAPI, and vanilla JavaScript.  
Clone any voice by uploading audio samples and generating speech with text.

> **⚠️ Educational & Research Purpose Only** — This project demonstrates generative AI for speech synthesis. Do not use it for impersonation or deceptive purposes.

---

## System Architecture

```
Voice Samples → [Speaker Encoder] → Speaker Embedding (256-d)
                                            ↓
            Text → [Phoneme Converter] → [Tacotron 2 Lite] → Mel Spectrogram
                                                                    ↓
                                                            [HiFi-GAN V2] → Audio WAV
```

| Component | Architecture | Parameters | VRAM |
|-----------|-------------|------------|------|
| Speaker Encoder | 3-layer LSTM (GE2E) | ~5M | ~200 MB |
| TTS Synthesizer | Tacotron 2 Lite | ~8M | ~1.5 GB |
| Neural Vocoder | HiFi-GAN V2 | ~0.9M | ~500 MB |

**Total inference VRAM: ~2.7 GB** (fits easily on RTX 4050 8GB)

---

## Quick Start

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate      # Windows

# Install PyTorch with CUDA (visit pytorch.org for your CUDA version)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

Record 10-20 minutes of clear speech, save as WAV files in `datasets/raw/`.

```bash
# Preprocess recordings
python -c "from preprocessing.audio import preprocess_dataset; preprocess_dataset('datasets/raw', 'datasets/processed')"
```

Edit `datasets/processed/metadata.csv` to add transcripts for each utterance.

### 3. Train Models

```bash
# Phase 1: Speaker Encoder
python -m training.train_speaker_encoder --data_dir datasets/processed --epochs 500

# Phase 2: Tacotron 2 Lite (requires speaker embedding)
python -m training.train_tacotron2 --data_dir datasets/processed --metadata datasets/processed/metadata.csv --use_fp16

# Phase 3: HiFi-GAN Vocoder
python -m training.train_vocoder --data_dir datasets/processed --use_fp16
```

### 4. Run the Web App

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser.

---

## Project Structure

```
vaani/
├── configs/              # YAML configuration files
├── models/               # Neural network architectures
│   ├── speaker_encoder.py    # GE2E speaker encoder
│   ├── tacotron2.py          # Tacotron 2 Lite TTS
│   ├── hifigan.py            # HiFi-GAN V2 vocoder
│   └── layers.py             # Shared NN layers
├── preprocessing/        # Audio & text processing
│   ├── audio.py              # Audio loading, normalization, trimming
│   ├── mel.py                # Mel spectrogram extraction
│   ├── text.py               # Text → phoneme conversion
│   └── dataset.py            # PyTorch Dataset classes
├── training/             # Training scripts
│   ├── losses.py             # Loss functions (GE2E, Tacotron, HiFi-GAN)
│   ├── train_speaker_encoder.py
│   ├── train_tacotron2.py
│   └── train_vocoder.py
├── inference/            # Inference pipeline
│   └── voice_cloner.py       # End-to-end cloning API
├── backend/              # FastAPI web server
│   └── main.py
├── frontend/             # Web interface
│   ├── index.html
│   ├── style.css
│   └── app.js
├── utils/                # Shared utilities
├── datasets/             # Audio data
├── checkpoints/          # Model weights
└── outputs/              # Generated audio
```

---

## Hardware Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU VRAM | 6 GB | 8 GB |
| RAM | 16 GB | 24 GB |
| Disk | 5 GB | 10 GB |
| CUDA | 11.8+ | 12.1+ |

Optimized for **NVIDIA RTX 4050 Laptop GPU (8 GB VRAM)**.

---

## Recording Guidelines

- **Duration**: 10-20 minutes total
- **Format**: WAV, 22050 Hz, mono
- **Environment**: Quiet room, no echo
- **Style**: Clear, natural pace, consistent volume
- **Content**: Diverse sentences with varied phonemes

---

## License

This project is for educational and research purposes only.
