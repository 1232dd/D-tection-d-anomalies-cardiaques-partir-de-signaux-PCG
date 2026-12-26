import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from pcg_project.features import (
    MFCC_COUNT,
    extract_mfcc_summary,
    extract_recording_features,
    extract_signal_summary,
    SIGNAL_FEATURE_COUNT,
)


class FeatureExtractionTests(unittest.TestCase):
    def test_extracts_finite_fixed_size_summary(self):
        samples = np.sin(
            2 * np.pi * 100 * np.arange(4000, dtype=np.float32) / 2000
        )

        features = extract_mfcc_summary(samples)

        self.assertEqual(features.shape, (2 * MFCC_COUNT,))
        self.assertTrue(np.all(np.isfinite(features)))

    def test_rejects_empty_signal(self):
        with self.assertRaisesRegex(ValueError, "empty recording"):
            extract_mfcc_summary(np.array([], dtype=np.float32))

    def test_extracts_finite_fixed_size_signal_summary(self):
        samples = np.sin(
            2 * np.pi * 100 * np.arange(4000, dtype=np.float32) / 2000
        )

        features = extract_signal_summary(samples)

        self.assertEqual(features.shape, (SIGNAL_FEATURE_COUNT,))
        self.assertTrue(np.all(np.isfinite(features)))

    def test_signal_summary_is_finite_for_silence(self):
        features = extract_signal_summary(np.zeros(1000, dtype=np.float32))

        self.assertEqual(features.shape, (SIGNAL_FEATURE_COUNT,))
        self.assertTrue(np.all(np.isfinite(features)))

    def test_reads_challenge_format_wav(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sample.wav"
            samples = np.zeros(4000, dtype="<i2")
            with wave.open(str(path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(2000)
                wav_file.writeframes(samples.tobytes())

            features = extract_recording_features(path)

        self.assertEqual(features.shape, (2 * MFCC_COUNT,))
        self.assertTrue(np.all(np.isfinite(features)))


if __name__ == "__main__":
    unittest.main()
