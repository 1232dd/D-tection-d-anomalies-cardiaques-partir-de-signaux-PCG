import tempfile
import unittest
from pathlib import Path

from pcg_project.dataset import load_recordings


class LoadRecordingsTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_root = Path(self.temp_dir.name)
        self.source_dir = self.data_root / "training-a"
        self.source_dir.mkdir()

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_reference(self, contents):
        (self.source_dir / "REFERENCE.csv").write_text(
            contents, encoding="utf-8"
        )

    def touch_recordings(self, *record_ids):
        for record_id in record_ids:
            (self.source_dir / f"{record_id}.wav").touch()

    def test_maps_official_labels_and_keeps_source(self):
        self.write_reference("a0001,-1\na0002,1\n")
        self.touch_recordings("a0001", "a0002")

        recordings = load_recordings(self.data_root)

        self.assertEqual(
            [(recording.record_id, recording.label) for recording in recordings],
            [("a0001", 0), ("a0002", 1)],
        )
        self.assertTrue(all(r.source == "training-a" for r in recordings))

    def test_rejects_unsure_or_unknown_labels(self):
        self.write_reference("a0001,0\n")
        self.touch_recordings("a0001")

        with self.assertRaisesRegex(ValueError, "expected -1 or 1"):
            load_recordings(self.data_root)

    def test_rejects_reference_to_missing_wav(self):
        self.write_reference("a0001,-1\n")

        with self.assertRaisesRegex(FileNotFoundError, "Missing PCG WAV"):
            load_recordings(self.data_root)

    def test_rejects_malformed_reference_rows(self):
        self.write_reference("a0001,-1,extra\n")

        with self.assertRaisesRegex(ValueError, "two columns"):
            load_recordings(self.data_root)


if __name__ == "__main__":
    unittest.main()
