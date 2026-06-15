"""
Checkpoint Utility
==================
Save and load model checkpoints with training state.
Handles both full training checkpoints (model + optimizer + epoch)
and inference-only checkpoints (model weights only).
"""

import torch
from pathlib import Path
from utils.logger import get_logger

logger = get_logger(__name__)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    filepath: str,
    extra: dict = None,
):
    """
    Saves a full training checkpoint.

    Args:
        model: The PyTorch model
        optimizer: The optimizer
        epoch: Current epoch number
        loss: Current loss value
        filepath: Where to save the checkpoint
        extra: Any additional data to store (e.g., learning rate, config)
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }
    if extra:
        checkpoint.update(extra)

    torch.save(checkpoint, str(path))
    logger.info(f"Checkpoint saved: {path} (epoch {epoch}, loss {loss:.4f})")


def load_checkpoint(
    filepath: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer = None,
    device: torch.device = None,
) -> dict:
    """
    Loads a checkpoint and restores model (and optionally optimizer) state.

    Args:
        filepath: Path to the checkpoint file
        model: The model to load weights into
        optimizer: Optional optimizer to restore state
        device: Device to map tensors to

    Returns:
        The full checkpoint dict (for accessing epoch, loss, etc.)
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    map_location = device if device else "cpu"
    checkpoint = torch.load(str(path), map_location=map_location, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info(f"Model weights loaded from {path}")

    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        logger.info("Optimizer state restored")

    return checkpoint


def save_model_weights(model: torch.nn.Module, filepath: str):
    """
    Saves only the model weights (for inference deployment).
    Smaller file size than full checkpoint.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(path))
    logger.info(f"Model weights saved: {path}")


def load_model_weights(
    model: torch.nn.Module,
    filepath: str,
    device: torch.device = None,
):
    """Loads model weights only (no optimizer state)."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Weights file not found: {path}")

    map_location = device if device else "cpu"
    state_dict = torch.load(str(path), map_location=map_location, weights_only=True)
    model.load_state_dict(state_dict)
    logger.info(f"Model weights loaded from {path}")
