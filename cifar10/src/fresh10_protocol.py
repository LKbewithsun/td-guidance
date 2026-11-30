"""Configuration validation for CIFAR-10 guidance training and sampling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

SCHEMA = "cifar_large_pure_td_fresh10_confirmation_v1"
ARMS = (
    "DirectC10",
    "HybridCE025",
    "HybridCE050",
    "HybridCE100",
    "PureSingleNetSGTD",
)
TRAIN_ARMS = ARMS
ARM_SPECS = {
    "DirectC10": {"noisy_ce_weight": 1.0, "boundary_brier_weight": 1.0, "td_weight": 0.0},
    "HybridCE025": {"noisy_ce_weight": 0.25, "boundary_brier_weight": 1.0, "td_weight": 0.37348472923044074},
    "HybridCE050": {"noisy_ce_weight": 0.5, "boundary_brier_weight": 1.0, "td_weight": 0.37348472923044074},
    "HybridCE100": {"noisy_ce_weight": 1.0, "boundary_brier_weight": 1.0, "td_weight": 0.37348472923044074},
    "PureSingleNetSGTD": {"noisy_ce_weight": 0.0, "boundary_brier_weight": 1.0, "td_weight": 0.37348472923044074},
}
SEED_SLOTS = tuple(range(10))
VALIDATION_EPOCHS = tuple(range(0, 201, 5))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_protocol(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != SCHEMA:
        raise ValueError("unexpected fresh-10 protocol schema")
    if tuple(value["confirmation"]["arms"]) != ARMS:
        raise ValueError("fresh-10 arm order changed")
    if tuple(map(int, value["confirmation"]["seed_slots_order"])) != SEED_SLOTS:
        raise ValueError("fresh-10 seed slots changed")
    if tuple(value["validation"]["epochs"]) != VALIDATION_EPOCHS:
        raise ValueError("validation interval changed")
    if int(value["training"]["max_epochs"]) != 200:
        raise ValueError("training horizon changed")
    if value["training"].get("fixed_generation_epochs") != [20, 200]:
        raise ValueError("generated checkpoint epochs changed")
    for arm, expected in ARM_SPECS.items():
        if value["training"]["arm_objectives"].get(arm) != expected:
            raise ValueError(f"frozen objective changed: {arm}")
    return value


def seed_spec(protocol: dict, seed_slot: int) -> dict:
    if seed_slot not in SEED_SLOTS:
        raise ValueError("seed slot outside frozen fresh-10 matrix")
    return dict(protocol["seed_slots"][str(seed_slot)])
