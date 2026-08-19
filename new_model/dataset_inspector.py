"""
Dataset Inspector for FaceForensics++ C23.

Detects the dataset root, lists available manipulation/real-video directories,
counts videos per category, identifies supported extensions, reports totals,
and provides approximate duration/frame information WITHOUT loading every
video into memory.

Usage:
    python -m new_model.dataset_inspector [--root PATH]

If --root is not provided, the script attempts auto-detection from common
locations.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import cv2

from new_model.config import SUPPORTED_VIDEO_EXTENSIONS


# ============================================================
# Common FaceForensics++ directory naming patterns
# ============================================================

# Directories that indicate "real" videos
REAL_DIR_PATTERNS = {
    "original_sequences",
    "original",
    "orignial",   # Known typo in some FF++ distributions
    "youtube",
    "actors",
    "real",
}

# Known FF++ manipulation method names (including common variants)
MANIPULATION_NAMES = {
    "Deepfakes",
    "Deepfake",       # Variant without 's'
    "Face2Face",
    "FaceSwap",
    "NeuralTextures",
    "NeuralText",      # Abbreviated variant
    "FaceShifter",
    "Faceshifter",     # Lowercase 'S' variant
    "DeepFakeDetection",
}

# ============================================================
# Auto-Detection Candidates
# ============================================================

_AUTO_DETECT_ROOTS = [
    Path(r"C:\Users\Shree\Downloads"),
    Path("D:\\"),
    Path("E:\\"),
    Path("C:\\"),
]


def find_dataset_root(hint_path: str | None = None) -> Path | None:
    """
    Attempt to locate the FaceForensics++ dataset root.

    The function looks for directories named 'original_sequences' and/or
    'manipulated_sequences' which is the standard FF++ layout.

    Args:
        hint_path: Optional explicit path to start searching from.

    Returns:
        Path to the dataset root, or None if not found.
    """
    candidates: list[Path] = []

    if hint_path:
        candidates.append(Path(hint_path))
    candidates.extend(_AUTO_DETECT_ROOTS)

    for base in candidates:
        if not base.exists():
            continue
        # Direct match
        if (base / "original_sequences").exists() or (base / "manipulated_sequences").exists():
            return base
        # One level deep
        for child in base.iterdir():
            if child.is_dir():
                if (child / "original_sequences").exists() or (child / "manipulated_sequences").exists():
                    return child
                # Two levels deep
                try:
                    for grandchild in child.iterdir():
                        if grandchild.is_dir():
                            if (grandchild / "original_sequences").exists() or (grandchild / "manipulated_sequences").exists():
                                return grandchild
                except PermissionError:
                    continue

    return None


def discover_video_directories(root: Path) -> dict[str, list[Path]]:
    """
    Walk the dataset root and discover all directories containing video files.

    Returns:
        Dictionary mapping category names to lists of video file paths.
        Categories are inferred from the directory structure.
    """
    categories: dict[str, list[Path]] = defaultdict(list)

    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        videos_in_dir = [
            current / f for f in filenames
            if Path(f).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        ]
        if not videos_in_dir:
            continue

        # Determine category name from directory hierarchy
        category = _infer_category(current, root)
        categories[category].extend(videos_in_dir)

    return dict(categories)


def _infer_category(video_dir: Path, root: Path) -> str:
    """
    Infer a human-readable category name from a video directory's path
    relative to the dataset root.
    """
    rel = video_dir.relative_to(root)
    parts = rel.parts

    # Standard FF++ layout: {original,manipulated}_sequences/<method>/c23/videos
    if len(parts) >= 1:
        if parts[0] == "original_sequences":
            return "real"
        elif parts[0] == "manipulated_sequences" and len(parts) >= 2:
            return parts[1]  # e.g. "Deepfakes", "Face2Face"

    # Flat layout: just use directory name
    for part in parts:
        if part in MANIPULATION_NAMES:
            return part
        if part.lower() in REAL_DIR_PATTERNS:
            return "real"

    # Fallback
    return "_".join(parts)


def get_video_metadata_fast(video_path: Path) -> dict:
    """
    Get basic metadata for a video file WITHOUT decoding all frames.

    Uses OpenCV to read the header only (frame count, fps, resolution).

    Returns:
        Dict with keys: total_frames, fps, duration_sec, width, height
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "total_frames": -1,
            "fps": -1,
            "duration_sec": -1,
            "width": -1,
            "height": -1,
            "error": f"Cannot open: {video_path}",
        }

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_sec = total_frames / fps if fps > 0 else -1

    cap.release()

    return {
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "duration_sec": round(duration_sec, 2),
        "width": width,
        "height": height,
    }


def inspect_dataset(root: Path, sample_metadata_count: int = 5) -> dict:
    """
    Full inspection of the dataset at the given root.

    Args:
        root: Dataset root path.
        sample_metadata_count: Number of videos per category to read metadata from
                               (for approximate stats without reading everything).

    Returns:
        Comprehensive inspection report as a dict.
    """
    categories = discover_video_directories(root)

    report = {
        "dataset_root": str(root),
        "categories": {},
        "total_videos": 0,
        "extensions_found": set(),
        "summary": {},
    }

    for cat_name, video_paths in sorted(categories.items()):
        # Count extensions
        exts = set(v.suffix.lower() for v in video_paths)
        report["extensions_found"].update(exts)

        # Sample metadata from a few videos
        sampled_meta = []
        for vp in video_paths[:sample_metadata_count]:
            sampled_meta.append(get_video_metadata_fast(vp))

        avg_frames = -1
        avg_fps = -1
        avg_duration = -1
        valid_metas = [m for m in sampled_meta if m.get("total_frames", -1) > 0]
        if valid_metas:
            avg_frames = round(sum(m["total_frames"] for m in valid_metas) / len(valid_metas), 1)
            avg_fps = round(sum(m["fps"] for m in valid_metas) / len(valid_metas), 2)
            avg_duration = round(sum(m["duration_sec"] for m in valid_metas) / len(valid_metas), 2)

        cat_info = {
            "video_count": len(video_paths),
            "extensions": sorted(exts),
            "sample_avg_frames": avg_frames,
            "sample_avg_fps": avg_fps,
            "sample_avg_duration_sec": avg_duration,
            "sample_videos": [str(v.name) for v in video_paths[:3]],
        }
        report["categories"][cat_name] = cat_info
        report["total_videos"] += len(video_paths)

    # Convert set to sorted list for JSON serialization
    report["extensions_found"] = sorted(report["extensions_found"])

    # Summary
    report["summary"] = {
        "total_categories": len(categories),
        "total_videos": report["total_videos"],
        "real_videos": report["categories"].get("real", {}).get("video_count", 0),
        "fake_videos": report["total_videos"] - report["categories"].get("real", {}).get("video_count", 0),
    }

    return report


def print_report(report: dict) -> None:
    """Pretty-print the dataset inspection report."""
    print("\n" + "=" * 70)
    print("  FACEFORENSICS++ DATASET INSPECTION REPORT")
    print("=" * 70)
    print(f"\n  Dataset Root : {report['dataset_root']}")
    print(f"  Total Videos : {report['total_videos']}")
    print(f"  Extensions   : {', '.join(report['extensions_found'])}")
    print(f"  Categories   : {report['summary']['total_categories']}")
    print(f"  Real Videos  : {report['summary']['real_videos']}")
    print(f"  Fake Videos  : {report['summary']['fake_videos']}")

    print("\n" + "-" * 70)
    print(f"  {'Category':<25} {'Count':>8}  {'Avg Frames':>12}  {'Avg FPS':>8}  {'Avg Dur (s)':>12}")
    print("-" * 70)

    for cat_name, info in sorted(report["categories"].items()):
        print(
            f"  {cat_name:<25} {info['video_count']:>8}  "
            f"{info['sample_avg_frames']:>12}  "
            f"{info['sample_avg_fps']:>8}  "
            f"{info['sample_avg_duration_sec']:>12}"
        )

    print("-" * 70)

    print("\n  Sample videos per category:")
    for cat_name, info in sorted(report["categories"].items()):
        print(f"    {cat_name}: {info['sample_videos']}")

    print("\n" + "=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Inspect FaceForensics++ dataset")
    parser.add_argument("--root", type=str, default=None, help="Dataset root path")
    parser.add_argument("--sample-count", type=int, default=5, help="Videos to sample per category for metadata")
    args = parser.parse_args()

    if args.root:
        root = Path(args.root)
        if not root.exists():
            print(f"ERROR: Provided path does not exist: {root}")
            sys.exit(1)
    else:
        print("Auto-detecting FaceForensics++ dataset root...")
        root = find_dataset_root()
        if root is None:
            print("ERROR: Could not auto-detect dataset root.")
            print("Please provide the dataset path with --root PATH")
            print("\nSearched in:")
            for p in _AUTO_DETECT_ROOTS:
                print(f"  {p}")
            sys.exit(1)

    print(f"Dataset root found: {root}")
    report = inspect_dataset(root, sample_metadata_count=args.sample_count)
    print_report(report)

    # Save report to JSON
    from new_model.config import OUTPUT_DIR
    report_path = OUTPUT_DIR / "dataset_inspection_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to: {report_path}")

    return report


if __name__ == "__main__":
    main()
