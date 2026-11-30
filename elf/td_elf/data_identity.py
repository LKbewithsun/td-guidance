"""Shard and model provenance for ELF training labels."""

import hashlib
from pathlib import Path

import numpy as np

ENCODER_ID = "google-t5/t5-small"
ENCODER_REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
LABELER_ID = "textattack/roberta-base-ag-news"
LABELER_REVISION = "80f0a42b53970634dc15f4b59342978410585b46"


def shard_sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def label_path(shard, directory):
    return Path(directory) / f"labels_{Path(shard).stem}.npz"


def load_labels(path, digest, count, classes):
    with np.load(path, allow_pickle=False) as labels:
        expected = {
            "shard_sha256": digest,
            "encoder_revision": ENCODER_REVISION,
            "labeler_revision": LABELER_REVISION,
        }
        if any(key not in labels or labels[key].item() != value
               for key, value in expected.items()):
            raise ValueError(f"{path.name} does not match this shard and labeler. Regenerate the labels.")
        probs = labels["probs"]
    if (probs.shape != (count, classes) or not np.isfinite(probs).all()
            or np.any(probs < 0) or not np.allclose(probs.sum(1), 1, rtol=0, atol=2e-3)):
        raise ValueError(f"invalid label probabilities in {path.name}")
    return probs
