"""Stable scheduler provenance for corrected CIFAR experiments.

diffusers records ``_use_default_values`` as a set.  Sorting that metadata
before hashing prevents identical schedulers from receiving different hashes
under different ``PYTHONHASHSEED`` values.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import torch


FINGERPRINT_SCHEMA = "cifar_corrected_td_scheduler_fingerprint_v2"


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        converted = {
            str(key): _jsonable(item) for key, item in sorted(value.items())
        }
        if isinstance(converted.get("_use_default_values"), list):
            converted["_use_default_values"] = sorted(
                converted["_use_default_values"], key=str
            )
        return converted
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Sequence):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return str(value)


def canonical_json_sha256(value: Any) -> str:
    encoded = json.dumps(
        _jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    tensor = value.detach().cpu().to(dtype=torch.float64).contiguous()
    return hashlib.sha256(tensor.numpy().tobytes(order="C")).hexdigest()


def scheduler_fingerprint(scheduler) -> dict[str, Any]:
    config = _jsonable(dict(scheduler.config))
    payload: dict[str, Any] = {
        "schema_version": FINGERPRINT_SCHEMA,
        "scheduler_class": (
            f"{scheduler.__class__.__module__}.{scheduler.__class__.__qualname__}"
        ),
        "config": config,
        "config_sha256": canonical_json_sha256(config),
    }
    for name in ("betas", "alphas", "alphas_cumprod", "timesteps"):
        value = getattr(scheduler, name, None)
        if isinstance(value, torch.Tensor):
            payload[name] = {
                "count": int(value.numel()),
                "shape": list(value.shape),
                "sha256_float64": tensor_sha256(value),
                "first": float(value.flatten()[0].item()) if value.numel() else None,
                "last": float(value.flatten()[-1].item()) if value.numel() else None,
            }
    payload["fingerprint_sha256"] = canonical_json_sha256(payload)
    return payload


def assert_scheduler_fingerprints_equal(expected: dict, actual: dict) -> None:
    for fingerprint in (expected, actual):
        if fingerprint.get("schema_version") != FINGERPRINT_SCHEMA:
            raise ValueError("unexpected scheduler fingerprint schema")
    if expected.get("fingerprint_sha256") != actual.get("fingerprint_sha256"):
        raise ValueError(
            "training and evaluation scheduler fingerprints differ: "
            f"{expected.get('fingerprint_sha256')} != "
            f"{actual.get('fingerprint_sha256')}"
        )
