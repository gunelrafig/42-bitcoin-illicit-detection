"""Save and restore trusted training checkpoints."""

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, model, optimizer, training_state, config):
    """Save a complete epoch boundary using atomic replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "training_state": training_state,
        "config": config,
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }

    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
    )

    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_checkpoint(path, model, optimizer, expected_config):
    """Restore a checkpoint created by this project's trusted code.

    Loading uses pickle because Python and NumPy RNG states are stored.
    Only load checkpoints from trusted sources.
    """
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint["config"] != expected_config:
        raise ValueError(
            "Checkpoint configuration does not match the current run"
        )

    cuda_rng = checkpoint["cuda_rng"]
    if cuda_rng is not None:
        if not torch.cuda.is_available():
            raise ValueError("This checkpoint requires CUDA to resume")
        if len(cuda_rng) != torch.cuda.device_count():
            raise ValueError("CUDA device count differs from checkpoint")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    random.setstate(checkpoint["python_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])

    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)

    return checkpoint["training_state"]
