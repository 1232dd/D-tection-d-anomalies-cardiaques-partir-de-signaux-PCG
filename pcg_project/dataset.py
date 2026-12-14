"""Load and audit the labelled PhysioNet Challenge 2016 PCG recordings."""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


_LABEL_MAP = {"-1": 0, "1": 1}


@dataclass(frozen=True)
class Recording:
    """A labelled PCG recording and its source dataset."""

    record_id: str
    source: str
    path: Path
    label: int


def load_recordings(data_root: Path) -> list[Recording]:
    """Load references from training-* folders and map -1/1 to 0/1.

    A missing file, malformed row, duplicate record ID, or unsupported label
    raises an explicit error instead of silently excluding a recording.
    """
    if not data_root.is_dir():
        raise NotADirectoryError(f"Dataset directory does not exist: {data_root}")

    source_dirs = sorted(
        path for path in data_root.glob("training-*") if path.is_dir()
    )
    if not source_dirs:
        raise FileNotFoundError(
            f"No training-* directories found in {data_root}"
        )

    recordings = []
    seen_ids = set()
    for source_dir in source_dirs:
        reference_path = source_dir / "REFERENCE.csv"
        if not reference_path.is_file():
            raise FileNotFoundError(f"Missing reference file: {reference_path}")

        with reference_path.open(encoding="utf-8", newline="") as reference_file:
            for line_number, row in enumerate(csv.reader(reference_file), start=1):
                if len(row) != 2:
                    raise ValueError(
                        f"Expected two columns in {reference_path} "
                        f"at line {line_number}"
                    )

                record_id, raw_label = (value.strip() for value in row)
                if not record_id or Path(record_id).name != record_id:
                    raise ValueError(
                        f"Invalid recording ID in {reference_path} "
                        f"at line {line_number}"
                    )
                if raw_label not in _LABEL_MAP:
                    raise ValueError(
                        f"Unsupported label {raw_label!r} in {reference_path} "
                        f"at line {line_number}; expected -1 or 1"
                    )
                if record_id in seen_ids:
                    raise ValueError(f"Duplicate recording ID: {record_id}")

                recording_path = source_dir / f"{record_id}.wav"
                if not recording_path.is_file():
                    raise FileNotFoundError(
                        f"Missing PCG WAV file: {recording_path}"
                    )

                recordings.append(
                    Recording(
                        record_id=record_id,
                        source=source_dir.name,
                        path=recording_path,
                        label=_LABEL_MAP[raw_label],
                    )
                )
                seen_ids.add(record_id)

    if not recordings:
        raise ValueError(f"No labelled recordings found in {data_root}")
    return recordings


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the PCG training set.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing training-* folders (default: data/raw)",
    )
    args = parser.parse_args()

    recordings = load_recordings(args.data_root)
    print(f"Total recordings: {len(recordings)}")
    for source in sorted({recording.source for recording in recordings}):
        source_recordings = [
            recording for recording in recordings if recording.source == source
        ]
        counts = Counter(recording.label for recording in source_recordings)
        print(
            f"{source}: {len(source_recordings)} records "
            f"(normal={counts[0]}, abnormal={counts[1]})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
