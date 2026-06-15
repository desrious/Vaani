"""
FastAPI Backend — VAANI API
=====================================
Provides HTTP endpoints for the voice cloning web application.

Endpoints:
    POST /api/clone       - Upload voice samples + text, get audio
    GET  /api/health      - Health check
    GET  /                - Serve frontend

The backend loads the VoiceCloner on startup and serves requests.
Uploaded files are temporarily stored, processed, and cleaned up.

NOTE: pydub + ffmpeg are required for audio format conversion.
      Install pydub: pip install pydub
      Install ffmpeg: https://ffmpeg.org or `choco install ffmpeg`
"""

import sys
import os
import uuid
import shutil
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference.voice_cloner import VoiceCloner
from preprocessing.audio import save_audio
from utils.logger import get_logger

logger = get_logger(__name__)

# ===== App Setup =====

app = FastAPI(
    title="VAANI API",
    description="VAANI — Clone voices using Generative AI — educational project",
    version="1.0.0",
)

# CORS — allow frontend to call API from same origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
TEMP_DIR = PROJECT_ROOT / "outputs" / "temp"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Global voice cloner (loaded on startup)
cloner: VoiceCloner = None


@app.on_event("startup")
async def startup_event():
    """Load models when the server starts."""
    global cloner
    logger.info("Loading voice cloning models...")
    try:
        cloner = VoiceCloner(
            checkpoint_dir=str(PROJECT_ROOT / "checkpoints"),
        )
        logger.info("Models loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        logger.warning("Server starting without models — clone endpoint will fail")


# ===== Audio Conversion =====

def convert_to_wav(input_path: str, output_path: str) -> str:
    """
    Convert any audio file to WAV format using pydub + ffmpeg.

    Handles WebM/Opus (from browser MediaRecorder), OGG, MP3, FLAC, etc.
    Output is mono, 22050 Hz, 16-bit PCM WAV.

    Args:
        input_path: Path to the source audio file
        output_path: Path to write the converted WAV

    Returns:
        output_path on success

    Raises:
        RuntimeError: If conversion fails (e.g. ffmpeg not installed)
    """
    try:
        from pydub import AudioSegment
    except ImportError:
        raise RuntimeError(
            "pydub is required for audio conversion. "
            "Install it with: pip install pydub"
        )

    try:
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_channels(1).set_frame_rate(22050).set_sample_width(2)
        audio.export(output_path, format="wav")
        logger.debug(f"Converted {input_path} → {output_path}")
        return output_path
    except Exception as e:
        raise RuntimeError(
            f"Audio conversion failed: {e}. "
            "Ensure ffmpeg is installed and available in PATH."
        )


def _is_wav(filename: str, content_type: str) -> bool:
    """Check if the uploaded file is already a WAV."""
    if content_type and "wav" in content_type.lower():
        return True
    if filename and filename.lower().endswith(".wav"):
        return True
    return False


# ===== API Endpoints =====

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": cloner is not None,
    }


@app.post("/api/clone")
async def clone_voice(
    text: str = Form(..., description="Text to synthesize"),
    voice_samples: List[UploadFile] = File(..., description="Voice sample audio files"),
):
    """
    Clone a voice.

    Upload one or more voice samples (WAV, WebM, MP3, etc.) and provide text.
    Non-WAV files are automatically converted to WAV before processing.
    The API will generate speech in the cloned voice and return a WAV audio file.

    Args:
        text: The text to speak in the cloned voice
        voice_samples: One or more audio files of the target voice

    Returns:
        WAV audio file of the cloned speech
    """
    if cloner is None:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Please ensure checkpoints are available.",
        )

    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if len(text) > 1000:
        raise HTTPException(status_code=400, detail="Text too long (max 1000 chars)")

    # Create temp directory for this request
    request_id = str(uuid.uuid4())[:8]
    request_dir = TEMP_DIR / request_id
    request_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Save and convert uploaded files
        sample_paths = []
        for i, sample in enumerate(voice_samples):
            # Save raw upload to temp
            raw_ext = Path(sample.filename).suffix.lower() if sample.filename else ".webm"
            if not raw_ext:
                raw_ext = ".webm"
            raw_path = request_dir / f"raw_{i}{raw_ext}"

            with open(raw_path, "wb") as f:
                content = await sample.read()
                f.write(content)

            # Convert to WAV if needed
            wav_path = request_dir / f"sample_{i}.wav"

            if _is_wav(sample.filename, sample.content_type):
                # Already WAV — just rename/move
                raw_path.rename(wav_path)
                logger.debug(f"[{request_id}] Sample {i}: WAV (no conversion)")
            else:
                # Convert non-WAV → WAV (handles webm, ogg, mp3, flac, etc.)
                convert_to_wav(str(raw_path), str(wav_path))
                logger.debug(f"[{request_id}] Sample {i}: converted {raw_ext} → WAV")

            sample_paths.append(str(wav_path))

        logger.info(
            f"[{request_id}] Cloning: {len(sample_paths)} samples, "
            f"text='{text[:50]}...'"
        )

        # Run voice cloning
        output_filename = f"cloned_{request_id}.wav"
        output_path = OUTPUT_DIR / output_filename

        audio = cloner.clone_voice(
            text=text,
            voice_samples=sample_paths,
            output_path=str(output_path),
        )

        logger.info(f"[{request_id}] Generated audio: {len(audio)/22050:.2f}s")

        # Return the audio file
        return FileResponse(
            str(output_path),
            media_type="audio/wav",
            filename=output_filename,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Clone failed: {e}")
        raise HTTPException(status_code=500, detail=f"Voice cloning failed: {str(e)}")
    finally:
        # Clean up temp files
        if request_dir.exists():
            shutil.rmtree(request_dir, ignore_errors=True)


# ===== Frontend Serving =====

# Serve static frontend files
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main frontend page."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Frontend not found</h1><p>Place index.html in the frontend/ directory.</p>")
