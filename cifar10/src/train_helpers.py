"""Data split, model configuration, learning-rate schedule and hashing helpers for CIFAR-10 training."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import torch
from torchvision import datasets, transforms

from utils import normalize_to_model_range


def model_config(protocol: dict) -> SimpleNamespace:
    return SimpleNamespace(
        architecture=protocol["model"]["architecture"],
        hub_model="unused_for_adm",
        resnet_head="unused_for_adm",
        pretrained=False,
        freeze_backbone=False,
        base_channels=64,
        time_embed_dim=256,
        num_classes=int(protocol["model"]["num_classes"]),
    )


def ece(probabilities: torch.Tensor, labels: torch.Tensor, bins: int = 15) -> float:
    confidence, prediction = probabilities.max(dim=-1)
    correct = prediction.eq(labels).float()
    edges = torch.linspace(0, 1, bins + 1, device=probabilities.device)
    result = torch.zeros((), device=probabilities.device)
    for index in range(bins):
        mask = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if mask.any():
            result += mask.float().mean() * (
                confidence[mask].mean() - correct[mask].mean()
            ).abs()
    return float(result)


def lr_for_update(
    update_number: int,
    *,
    updates_per_epoch: int,
    schedule_horizon_epochs: int,
    warmup_epochs: int,
    peak_lr: float,
) -> float:
    """Return the LR for a one-indexed optimizer update."""

    total_updates = int(updates_per_epoch) * int(schedule_horizon_epochs)
    warmup_updates = int(updates_per_epoch) * int(warmup_epochs)
    if not 1 <= int(update_number) <= total_updates:
        raise ValueError("update number lies outside the frozen LR horizon")
    if warmup_updates < 1 or warmup_updates >= total_updates:
        raise ValueError("invalid warmup horizon")
    if update_number <= warmup_updates:
        multiplier = update_number / float(warmup_updates)
    else:
        progress = (update_number - warmup_updates) / float(
            total_updates - warmup_updates
        )
        multiplier = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(peak_lr) * multiplier


CHECKPOINT_SCHEMA = "cifar_deep_earlystop_checkpoint_v1"


def canonical_sha256(value) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def time_bin_ranges(total_steps: int = 1000, gap: int = 10, bins: int = 8) -> tuple[tuple[int, int], ...]:
    if total_steps <= gap or bins < 1:
        raise ValueError("invalid time-bin request")
    support = total_steps - gap
    edges = [gap + 1 + (index * support) // bins for index in range(bins + 1)]
    edges[-1] = total_steps + 1
    ranges = tuple((edges[index], edges[index + 1] - 1) for index in range(bins))
    sizes = [right - left + 1 for left, right in ranges]
    if ranges[0][0] != gap + 1 or ranges[-1][1] != total_steps:
        raise AssertionError("time bins do not cover the internal support")
    if any(right + 1 != next_left for (_, right), (next_left, _) in zip(ranges, ranges[1:])):
        raise AssertionError("time bins are not contiguous")
    if max(sizes) - min(sizes) > 1:
        raise AssertionError("time bins are not equal-mass up to integer support")
    return ranges


def time_bin_for_update(completed_updates: int, total_updates: int = 70400, bins: int = 8) -> int:
    if completed_updates < 0 or completed_updates >= total_updates:
        raise ValueError("completed update is outside the training horizon")
    if total_updates % bins:
        raise ValueError("total updates must split exactly across bins")
    return completed_updates // (total_updates // bins)


def canonical_json_sha256(value) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def validate_split_manifest(manifest: dict, targets: Iterable[int]) -> None:
    if manifest.get("schema_version") != "cifar_loss_arch_class_balanced_split_v1":
        raise ValueError("unexpected CIFAR split schema")
    unsigned = dict(manifest)
    claimed = unsigned.pop("manifest_hash", None)
    if claimed != canonical_json_sha256(unsigned):
        raise ValueError("CIFAR split manifest hash mismatch")
    train = [int(value) for value in manifest["train_indices"]]
    validation = [int(value) for value in manifest["validation_indices"]]
    if len(train) != 45000 or len(validation) != 5000:
        raise ValueError("Wave A requires the frozen 45k/5k split")
    if len(set(train)) != len(train) or len(set(validation)) != len(validation):
        raise ValueError("duplicate CIFAR split index")
    if set(train).intersection(validation):
        raise ValueError("CIFAR train/validation overlap")
    if sorted(train + validation) != list(range(50000)):
        raise ValueError("CIFAR split does not partition the training set")
    target_values = [int(value) for value in targets]
    if canonical_json_sha256(target_values) != manifest["dataset_targets_hash"]:
        raise ValueError("CIFAR labels differ from the frozen split")
    counts = Counter(target_values[index] for index in validation)
    if counts != Counter({label: 500 for label in range(10)}):
        raise ValueError("CIFAR validation split is not class balanced")


def load_split_and_dataset(data_root: Path, split_path: Path):
    raw = datasets.CIFAR10(root=str(data_root), train=True, download=False)
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    validate_split_manifest(manifest, raw.targets)
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Lambda(normalize_to_model_range)]
    )
    dataset = datasets.CIFAR10(
        root=str(data_root),
        train=True,
        download=False,
        transform=transform,
    )
    return manifest, dataset, [int(value) for value in raw.targets]


def class_balanced_indices(
    candidate_indices: Iterable[int],
    targets: list[int],
    per_class: int,
) -> list[int]:
    if per_class < 1:
        raise ValueError("per_class must be positive")
    selected = []
    by_class = {label: [] for label in range(10)}
    for index in candidate_indices:
        label = int(targets[int(index)])
        if len(by_class[label]) < per_class:
            by_class[label].append(int(index))
    for label in range(10):
        if len(by_class[label]) != per_class:
            raise ValueError(f"insufficient validation support for class {label}")
    for offset in range(per_class):
        for label in range(10):
            selected.append(by_class[label][offset])
    return selected


def state_dict_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        cpu = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(json.dumps(list(cpu.shape)).encode("ascii"))
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    cpu = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(cpu.dtype).encode("ascii"))
    digest.update(json.dumps(list(cpu.shape)).encode("ascii"))
    digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def vector_gradients(loss: torch.Tensor, parameters: list[torch.nn.Parameter]) -> list[torch.Tensor | None]:
    return list(
        torch.autograd.grad(
            loss,
            parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
    )


def gradient_geometry(
    left: list[torch.Tensor | None],
    right: list[torch.Tensor | None],
) -> dict:
    left_sq = torch.zeros((), dtype=torch.float64)
    right_sq = torch.zeros((), dtype=torch.float64)
    dot = torch.zeros((), dtype=torch.float64)
    for left_value, right_value in zip(left, right):
        if left_value is not None:
            left_cpu = left_value.detach().double().cpu()
            left_sq += left_cpu.square().sum()
        if right_value is not None:
            right_cpu = right_value.detach().double().cpu()
            right_sq += right_cpu.square().sum()
        if left_value is not None and right_value is not None:
            dot += (left_cpu * right_cpu).sum()
    left_norm = float(left_sq.sqrt())
    right_norm = float(right_sq.sqrt())
    cosine = float(dot / (left_sq.sqrt() * right_sq.sqrt()).clamp_min(1e-30))
    return {"left_norm": left_norm, "right_norm": right_norm, "cosine": cosine}
