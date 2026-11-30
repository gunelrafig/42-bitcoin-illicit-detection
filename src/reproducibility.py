"""Set random seeds used by the project."""

import random

import numpy as np
import torch


DEFAULT_SEEDS = (42, 43, 44)


def set_seed(seed):
    """Seed Python, NumPy and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
