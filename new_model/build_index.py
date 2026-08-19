"""
Build Sequence Index.

Creates a lightweight CSV/JSON index of all valid sequences without
saving the actual frame data. The index records:

    sequence_id, video_path, start_sample, label, split

This index is later consumed by a PyTorch/TensorFlow DataLoader that
dynamically loads and processes frames on-the-fly during training.

Usage:
    python -m new_model.build_index --root PATH [--split-file PATH]
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from collections import Counter

from new_model.config import (
    LABEL_FAKE,
    LABEL_REAL,
    OUTPUT_DIR,
    SEQUENCE_LENGTH,
    SEQUENCE_STRIDE,
    TARGET_FPS,
)
from new_model.dataset_inspector import find_dataset_root
from new_model.sequence_builder import SequenceBuilder


def load_split_metadata(split_file: Path) -> list[dict]:
    """Load split metadata from JSON or CSV."""
    if split_file.suffix == ".json":
        with open(split_file, "r") as f:
            return json.load(f)
    elif split_file.suffix == ".csv":
        with open(split_file, "r") as f:
            return list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported split file format: {split_file.suffix}")


def build_sequence_index(
    split_records: list[dict],
    output_dir: Path = OUTPUT_DIR,
    max_videos: int | None = None,
) -> tuple[list[dict], list[dict]]:
    """
    Build the sequence index for all (or a subset of) videos.

    This processes each video to determine which sequences are valid,
    but does NOT store the actual frame arrays.

    Args:
        split_records: List of {video_path, label, split, category} dicts.
        output_dir: Where to save the index files.
        max_videos: If set, only process this many videos (for testing).

    Returns:
        Tuple of (valid_index_records, rejection_records).
    """
    builder = SequenceBuilder(keep_frames=False)  # No frame storage
    builder.reset_counter()

    valid_records = []
    rejected_records = []
    errors = []

    records_to_process = split_records[:max_videos] if max_videos else split_records
    total = len(records_to_process)

    for i, rec in enumerate(records_to_process, 1):
        video_path = rec["video_path"]
        label = int(rec["label"])
        split = rec["split"]
        category = rec.get("category", "unknown")

        print(f"  [{i}/{total}] Processing: {Path(video_path).name} ({category}, {split})")

        try:
            result = builder.build_sequences_from_video(
                video_path, label=label, split=split, keep_frames=False
            )
        except Exception as e:
            errors.append({"video_path": video_path, "error": str(e)})
            print(f"    ERROR: {e}")
            continue

        for seq in result.valid_sequences:
            valid_records.append({
                "sequence_id": seq.sequence_id,
                "video_path": seq.video_path,
                "start_sample": seq.start_sample,
                "end_sample": seq.end_sample,
                "label": seq.label,
                "split": seq.split,
                "face_detected_frames": seq.face_detected_frames,
                "face_ratio": seq.face_ratio,
            })

        for seq in result.rejected_sequences:
            rejected_records.append({
                "sequence_id": seq.sequence_id,
                "video_path": seq.video_path,
                "start_sample": seq.start_sample,
                "label": seq.label,
                "split": seq.split,
                "face_detected_frames": seq.face_detected_frames,
                "face_ratio": seq.face_ratio,
                "rejection_reason": seq.rejection_reason,
            })

        if result.errors:
            errors.extend([{"video_path": video_path, "error": e} for e in result.errors])

        print(
            f"    Sampled: {result.total_sampled_frames} | "
            f"Faces: {result.total_face_detected} | "
            f"Valid seqs: {len(result.valid_sequences)} | "
            f"Rejected: {len(result.rejected_sequences)}"
        )

    # Save valid index
    index_csv = output_dir / "sequence_index.csv"
    index_json = output_dir / "sequence_index.json"

    if valid_records:
        fieldnames = list(valid_records[0].keys())
        with open(index_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(valid_records)
        with open(index_json, "w") as f:
            json.dump(valid_records, f, indent=2)

    # Save rejections
    if rejected_records:
        reject_csv = output_dir / "rejected_sequences.csv"
        reject_json = output_dir / "rejected_sequences.json"
        fieldnames = list(rejected_records[0].keys())
        with open(reject_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rejected_records)
        with open(reject_json, "w") as f:
            json.dump(rejected_records, f, indent=2)

    # Save errors
    if errors:
        error_path = output_dir / "processing_errors.json"
        with open(error_path, "w") as f:
            json.dump(errors, f, indent=2)

    # Print summary
    print("\n" + "=" * 70)
    print("  SEQUENCE INDEX BUILD SUMMARY")
    print("=" * 70)
    print(f"  Total videos processed: {total}")
    print(f"  Valid sequences: {len(valid_records)}")
    print(f"  Rejected sequences: {len(rejected_records)}")
    print(f"  Processing errors: {len(errors)}")

    if valid_records:
        split_counts = Counter(r["split"] for r in valid_records)
        label_counts = Counter(r["label"] for r in valid_records)
        print(f"\n  Valid sequences by split:")
        for s, c in sorted(split_counts.items()):
            print(f"    {s}: {c}")
        print(f"\n  Valid sequences by label:")
        print(f"    Real (0): {label_counts.get(0, 0)}")
        print(f"    Fake (1): {label_counts.get(1, 0)}")

    print(f"\n  Index saved to:")
    print(f"    CSV:  {index_csv}")
    print(f"    JSON: {index_json}")
    print("=" * 70 + "\n")

    return valid_records, rejected_records


def main():
    parser = argparse.ArgumentParser(description="Build sequence index")
    parser.add_argument("--split-file", type=str, default=None,
                        help="Path to split_metadata.json or .csv")
    parser.add_argument("--max-videos", type=int, default=None,
                        help="Max videos to process (for testing)")
    args = parser.parse_args()

    split_file = Path(args.split_file) if args.split_file else OUTPUT_DIR / "split_metadata.json"

    if not split_file.exists():
        print(f"ERROR: Split file not found: {split_file}")
        print("Run split_dataset.py first.")
        sys.exit(1)

    split_records = load_split_metadata(split_file)
    print(f"Loaded {len(split_records)} video records from {split_file}")

    build_sequence_index(
        split_records,
        output_dir=OUTPUT_DIR,
        max_videos=args.max_videos,
    )


if __name__ == "__main__":
    main()
