"""Check cache behavior using a stub extractor and real NumPy archives."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from src import feature_extraction as features


class FeatureCacheTest(unittest.TestCase):
    def test_invalidates_changes_and_preserves_unkeyed_results(self):
        with TemporaryDirectory() as root, patch.object(features, "FEATURE_DIR", Path(root)):
            paths = [Path(root) / name for name in ("a.wav", "b.wav")]
            for path in paths:
                path.write_bytes(b"v1")
            legacy = Path(root) / "train_features.npz"
            legacy.write_bytes(b"published")
            value = np.ones(features.INPUT_DIM, dtype=np.float32)
            with patch.object(features, "extract_features_from_file", return_value=value) as extract:
                build = features.build_feature_dataset
                build(paths, [0, 1], "train_features")
                build(paths, [0, 1], "train_features")
                self.assertEqual(extract.call_count, 2)
                build(paths[::-1], [0, 1], "train_features")
                build(paths[::-1], [1, 0], "train_features")
                paths[0].write_bytes(b"v2")
                build(paths[::-1], [1, 0], "train_features")
                with patch.object(features, "N_FFT", features.N_FFT * 2):
                    build(paths[::-1], [1, 0], "train_features")
                self.assertEqual(extract.call_count, 10)
                self.assertEqual(legacy.read_bytes(), b"published")
                with self.assertRaises(ValueError):
                    build(paths, [0], "train_features")
