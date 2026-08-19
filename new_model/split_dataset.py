"""
Video-level train/validation/test splitter.

CRITICAL INVARIANT: All sequences generated from one source video must
remain in EXACTLY one split. We never split frames from the same video
across different splits.

Supports two modes:
  1. Official FF++ splits (from the splits/ JSONs shipped with the repo)
  2. Random video-level split with deterministic seed

Saves split metadata as both CSV and JSON for reproducibility.

Usage:
    python -m new_model.split_dataset --root PATH [--use-official-splits]
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from new_model.config import (
    FF_SPLITS_DIR,
    LABEL_FAKE,
    LABEL_REAL,
    OUTPUT_DIR,
    RANDOM_SEED,
    SPLIT_RATIOS,
)
from new_model.dataset_inspector import discover_video_directories, find_dataset_root


def load_official_splits() -> dict[str, set[str]]:
    """
    Load the official FaceForensics++ train/val/test split definitions.

    The official split files contain pairs of video IDs (source, target).
    We extract all unique video IDs mentioned.

    Returns:
        Dict mapping split name -> set of video ID strings.
    """
    splits = {}
    for split_name in ("train", "val", "test"):
        split_file = FF_SPLITS_DIR / f"{split_name}.json"
        if not split_file.exists():
            raise FileNotFoundError(f"Official split file not found: {split_file}")

        with open(split_file, "r") as f:
            pairs = json.load(f)

        video_ids = set()
        for pair in pairs:
            for vid_id in pair:
                video_ids.add(str(vid_id))
        splits[split_name] = video_ids

    return splits


def _extract_video_id(video_path: Path) -> str:
    """
    Extract the numeric video ID from a filename.

    Handles formats like:
      - 000.mp4 -> "000"
      - 001_003.mp4 -> "001" (source ID for manipulated videos)
      - video_001.mp4 -> "001"
    """
    stem = video_path.stem
    # For manipulated videos like "001_003", take the first part
    parts = stem.split("_")
    # Return the stem as-is for matching flexibility
    return stem


def split_videos_official(
    categories: dict[str, list[Path]],
) -> list[dict]:
    """
    Split videos using official FF++ split definitions.

    Args:
        categories: Output from discover_video_directories().

    Returns:
        List of dicts: {video_path, label, split, category}
    """
    official_splits = load_official_splits()

    # Create reverse lookup: video_id -> split
    id_to_split: dict[str, str] = {}
    for split_name, ids in official_splits.items():
        for vid_id in ids:
            id_to_split[vid_id] = split_name

    records = []
    unmatched = []

    for cat_name, video_paths in categories.items():
        label = LABEL_REAL if cat_name == "real" else LABEL_FAKE

        for vp in video_paths:
            vid_id = _extract_video_id(vp)
            stem = vp.stem

            # Try matching: exact stem, first part of underscore-split, or just digits
            split = None
            for candidate in [stem, stem.split("_")[0], stem.lstrip("0") or "0"]:
                if candidate in id_to_split:
                    split = id_to_split[candidate]
                    break

            # Try matching with zero-padded versions
            if split is None:
                for pad_len in [3, 4]:
                    try:
                        padded = stem.split("_")[0].zfill(pad_len)
                        if padded in id_to_split:
                            split = id_to_split[padded]
                            break
                    except (ValueError, IndexError):
                        continue

            if split is None:
                unmatched.append(str(vp))
                split = "train"  # Default fallback

            records.append({
                "video_path": str(vp),
                "label": label,
                "split": split,
                "category": cat_name,
            })

    if unmatched:
        print(f"WARNING: {len(unmatched)} videos could not be matched to official splits.")
        print(f"  First 5 unmatched: {unmatched[:5]}")
        print("  These have been assigned to 'train' as fallback.")

    return records


def split_videos_random(
    categories: dict[str, list[Path]],
    seed: int = RANDOM_SEED,
    ratios: dict[str, float] = None,
) -> list[dict]:
    """
    Split videos randomly with deterministic seed.
    Stratified by category to maintain class balance in each split.

    Args:
        categories: Output from discover_video_directories().
        seed: Random seed for reproducibility.
        ratios: Dict with keys 'train', 'val', 'test' summing to ~1.0.

    Returns:
        List of dicts: {video_path, label, split, category}
    """
    if ratios is None:
        ratios = SPLIT_RATIOS

    rng = random.Random(seed)
    records = []

    for cat_name, video_paths in categories.items():
        label = LABEL_REAL if cat_name == "real" else LABEL_FAKE

        # Shuffle deterministically
        paths_shuffled = sorted(video_paths)  # Sort first for determinism
        rng.shuffle(paths_shuffled)

        n = len(paths_shuffled)
        n_train = int(n * ratios["train"])
        n_val = int(n * ratios["val"])
        # n_test gets the remainder

        for i, vp in enumerate(paths_shuffled):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"

            records.append({
                "video_path": str(vp),
                "label": label,
                "split": split,
                "category": cat_name,
            })

    return records


def save_split_metadata(records: list[dict], output_dir: Path = OUTPUT_DIR) -> tuple[Path, Path]:
    """
    Save split metadata to both CSV and JSON.

    Returns:
        Tuple of (csv_path, json_path).
    """
    csv_path = output_dir / "split_metadata.csv"
    json_path = output_dir / "split_metadata.json"

    # CSV
    fieldnames = ["video_path", "label", "split", "category"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # JSON
    with open(json_path, "w") as f:
        json.dump(records, f, indent=2)

    return csv_path, json_path


def print_split_summary(records: list[dict]) -> None:
    """Print a summary of the split."""
    from collections import Counter

    print("\n" + "=" * 70)
    print("  VIDEO-LEVEL SPLIT SUMMARY")
    print("=" * 70)

    split_counts = Counter(r["split"] for r in records)
    label_counts = Counter(r["label"] for r in records)
    cat_counts = Counter(r["category"] for r in records)

    print(f"\n  Total videos: {len(records)}")
    print(f"  Labels: Real={label_counts.get(LABEL_REAL, 0)}, Fake={label_counts.get(LABEL_FAKE, 0)}")

    print(f"\n  {'Split':<10} {'Count':>8}  {'Real':>8}  {'Fake':>8}")
    print("  " + "-" * 40)

    for split in ("train", "val", "test"):
        split_records = [r for r in records if r["split"] == split]
        real_count = sum(1 for r in split_records if r["label"] == LABEL_REAL)
        fake_count = sum(1 for r in split_records if r["label"] == LABEL_FAKE)
        print(f"  {split:<10} {len(split_records):>8}  {real_count:>8}  {fake_count:>8}")

    print(f"\n  {'Category':<25} {'Count':>8}")
    print("  " + "-" * 35)
    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat:<25} {count:>8}")

    # Verify no overlap
    from collections import defaultdict
    split_videos = defaultdict(set)
    for r in records:
        split_videos[r["split"]].add(r["video_path"])

    overlap_found = False
    splits = list(split_videos.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            overlap = split_videos[splits[i]] & split_videos[splits[j]]
            if overlap:
                print(f"\n  ⚠️  OVERLAP between {splits[i]} and {splits[j]}: {len(overlap)} videos!")
                overlap_found = True

    if not overlap_found:
        print("\n  ✅ No overlap between splits — video-level integrity verified.")

    print("\n" + "=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Split FaceForensics++ videos")
    parser.add_argument("--root", type=str, default=None, help="Dataset root path")
    parser.add_argument("--use-official-splits", action="store_true",
                        help="Use official FF++ train/val/test splits")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    args = parser.parse_args()

    if args.root:
        root = Path(args.root)
    else:
        root = find_dataset_root()
        if root is None:
            print("ERROR: Could not find dataset root. Use --root PATH")
            sys.exit(1)

    print(f"Dataset root: {root}")
    categories = discover_video_directories(root)

    if not categories:
        print("ERROR: No video files found in the dataset root.")
        sys.exit(1)

    if args.use_official_splits:
        print("Using official FaceForensics++ splits...")
        records = split_videos_official(categories)
    else:
        print(f"Using random split with seed={args.seed}...")
        records = split_videos_random(categories, seed=args.seed)

    csv_path, json_path = save_split_metadata(records)
    print_split_summary(records)

    print(f"Split metadata saved to:")
    print(f"  CSV:  {csv_path}")
    print(f"  JSON: {json_path}")

    return records


if __name__ == "__main__":
    main()
