"""
Device Management Utility
=========================
Centralizes GPU/CPU device selection and memory monitoring.
All modules import `get_device()` from here instead of hardcoding device strings.
"""

import torch


def get_device() -> torch.device:
    """
    Returns the best available device (CUDA GPU if available, else CPU).
    Prints device info on first call for debugging.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"[Device] Using GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
    else:
        device = torch.device("cpu")
        print("[Device] CUDA not available, using CPU")
    return device


def get_vram_usage() -> dict:
    """
    Returns current VRAM usage stats in MB.
    Useful for monitoring memory during training.
    """
    if not torch.cuda.is_available():
        return {"allocated": 0, "reserved": 0, "total": 0}

    return {
        "allocated": torch.cuda.memory_allocated() / (1024 ** 2),
        "reserved": torch.cuda.memory_reserved() / (1024 ** 2),
        "total": torch.cuda.get_device_properties(0).total_mem / (1024 ** 2),
    }


def print_vram_usage(label: str = ""):
    """Prints a formatted VRAM usage line."""
    stats = get_vram_usage()
    prefix = f"[{label}] " if label else ""
    print(
        f"{prefix}VRAM: {stats['allocated']:.0f} MB allocated, "
        f"{stats['reserved']:.0f} MB reserved, "
        f"{stats['total']:.0f} MB total"
    )


def empty_cache():
    """Frees unused VRAM. Call between training phases."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
