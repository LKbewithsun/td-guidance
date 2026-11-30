"""Checks that training rejects stale or misaligned cached labels."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from td_elf.data_identity import ENCODER_REVISION, LABELER_REVISION, load_labels


class LabelIdentityTests(unittest.TestCase):
    def test_cache_binds_labels_to_shard(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "labels_train.npz"
            probs = np.array([[0.75, 0.25], [0.5, 0.5]], dtype=np.float16)
            np.savez(path, probs=probs, shard_sha256="test-shard",
                     encoder_revision=ENCODER_REVISION, labeler_revision=LABELER_REVISION)
            np.testing.assert_array_equal(load_labels(path, "test-shard", 2, 2), probs)
            with self.assertRaisesRegex(ValueError, "Regenerate"):
                load_labels(path, "other-shard", 2, 2)
            with self.assertRaisesRegex(ValueError, "invalid label probabilities"):
                load_labels(path, "test-shard", 3, 2)


if __name__ == "__main__":
    unittest.main()
