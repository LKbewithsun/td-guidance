"""Shared model/data/generator configuration for the CIFAR-10 experiment."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import diffusers
import torch
import torchvision


SCHEMA = "td_guidance_cifar10_base_v1"
EXPECTED_PARAMETER_COUNT = 10_206_922


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("schema_version") != SCHEMA:
        raise ValueError("unexpected CIFAR-10 base configuration schema")
    if int(protocol["model"]["parameter_count"]) != EXPECTED_PARAMETER_COUNT:
        raise ValueError("guidance-classifier size changed")
    if protocol["generation"]["generator"].get("joint_training") is not False:
        raise ValueError("the pretrained generator must remain frozen")
    return protocol


def verify_data(protocol: dict, data_root: Path) -> None:
    """Check the torchvision CIFAR-10 training files against frozen checksums."""
    for relative, expected in protocol["data"]["dataset_files_sha256"].items():
        path = Path(data_root) / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"CIFAR data asset mismatch: {relative}")


def runtime_identity(device: torch.device) -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "diffusers": diffusers.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(device),
    }


def verify_generator(protocol: dict, *, scheduler_only: bool = False) -> Path:
    """Fetch the required pinned DDPM files and verify their checksums."""
    from huggingface_hub import snapshot_download

    generator = protocol["generation"]["generator"]
    assets = generator["assets_sha256"]
    if scheduler_only:
        assets = {"scheduler_config.json": assets["scheduler_config.json"]}
    root = Path(snapshot_download(repo_id=generator["model_id"], revision=generator["revision"],
                                  allow_patterns=list(assets)))
    for relative, expected in assets.items():
        path = root / relative
        if not path.is_file() or sha256_file(path) != expected:
            raise RuntimeError(f"generator asset mismatch: {relative}")
    return root
