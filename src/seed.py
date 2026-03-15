"""
Reproducibility: set seeds across all libraries to control nondeterminism.
"""
import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set seed for reproducibility across Python, NumPy, and PyTorch.

    Remaining nondeterminism sources:
    - CUDA convolution algorithm selection (mitigated by cudnn settings below)
    - Multi-worker DataLoader ordering (mitigated by worker_init_fn)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Seed each DataLoader worker for reproducible data loading."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
