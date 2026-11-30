"""Device selection, seeding, and CIFAR input normalization."""

import random

import numpy as np
import torch


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_to_model_range(images: torch.Tensor) -> torch.Tensor:
    return images * 2.0 - 1.0
