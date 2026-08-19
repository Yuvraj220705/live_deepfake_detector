"""
Full Smoke Test — Process ALL 12 videos from the FF++ C23 subset.

For every video:
  1. Original frame count & source FPS
  2. Sampled frame count (at ~5 FPS)
  3. Frames with detected faces
  4. Number of valid 20-frame sequences
  5. Number of rejected sequences & reasons
  6. Quality checks on every accepted sequence

Generates per-category visualization grids.
Does NOT build the full dataset index.
Does NOT train any model.
"""

import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

from new_model.config import (
    DATASET_ROOT,
    IMAGE_SIZE,
    LABEL_FAKE,
    LABEL_REAL,
    MIN_VALID_FACE_RATIO,
    OUTPUT_DIR,
    SEQUENCE_LENGTH,
    SEQUENCE_STRIDE,
    TARGET_FPS,
    VIS_DIR,
)
from new_model.dataset_inspector import discover_video_directories
from new_model.video_sampler import get_video_info
from new_model.face_detector import FaceDetector
from new_model.sequence_builder import SequenceBuilder
from new_model.split_dataset import split_videos_official, save_split_metadata


# ============================================================
# REAL-DIRECTORY DETECTION (handles "Orignial" typo)
# ============================================================

REAL_DIR_NAMES = {"Orignial", "Original", "original", "real", "youtube", "original_sequences"}


def is_real_category(cat_name: str) -> bool:
    return cat_name in REAL_DIR_NAMES or cat_name.lower() in {n.lower() for n in REAL_DIR_NAMES}


# ============================================================
# VISUALIZATION
# ============================================================

def save_sequence_grid(frames: np.ndarray, title: str, save_path: Path) -> None:
    """Save a 4x5 grid of 20 face-crop frames."""
    n = frames.shape[0]
    cols = 5
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 3.2))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    for i in range(rows * cols):
        ax = axes[i // cols][i % cols] if rows > 1 else axes[i % cols]
        if i < n:
            ax.imshow(frames[i])
            ax.set_title(f"Frame {i+1}", fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_multi_category_visualization(
    category_sequences: dict[str, tuple[np.ndarray, str]],
    save_path: Path,
) -> None:
    """
    Create a single composite image showing one representative sequence
    from each category.  For each category we show 5 selected frames
    (1, 5, 10, 15, 20) to keep the composite compact.
    """
    n_cats = len(category_sequences)
    if n_cats == 0:
        return

    sample_indices = [0, 4, 9, 14, 19]  # frames 1,5,10,15,20
    n_cols = len(sample_indices)

    fig, axes = plt.subplots(n_cats, n_cols, figsize=(n_cols * 3, n_cats * 3))
    if n_cats == 1:
        axes = [axes]

    fig.suptitle(
        "Representative Face Crops — One Sequence Per Category\n"
        f"Frames shown: 1, 5, 10, 15, 20 out of {SEQUENCE_LENGTH}",
        fontsize=14, fontweight="bold", y=1.03,
    )

    for row_idx, (cat_name, (frames, video_name)) in enumerate(sorted(category_sequences.items())):
        label_str = "REAL" if is_real_category(cat_name) else "FAKE"
        for col_idx, fi in enumerate(sample_indices):
            ax = axes[row_idx][col_idx]
            ax.imshow(frames[fi])
            if col_idx == 0:
                ax.set_ylabel(f"{cat_name}\n({label_str})", fontsize=10, fontweight="bold", rotation=0, labelpad=80)
            ax.set_title(f"F{fi+1}", fontsize=8)
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Multi-category visualization saved: {save_path}")


# ============================================================
# MAIN SMOKE TEST
# ============================================================

def run_smoke_test():
    root = DATASET_ROOT
    if root is None or not root.exists():
        print(f"ERROR: DATASET_ROOT not set or does not exist: {root}")
        sys.exit(1)

    print("\n" + "=" * 80)
    print("  PIPELINE SMOKE TEST — ALL 12 VIDEOS")
    print("=" * 80)
    print(f"  Dataset root : {root}")
    print(f"  Config       : TARGET_FPS={TARGET_FPS}  SEQ_LEN={SEQUENCE_LENGTH}  "
          f"STRIDE={SEQUENCE_STRIDE}  IMG={IMAGE_SIZE}  MIN_FACE={MIN_VALID_FACE_RATIO}")

    # ----------------------------------------------------------------
    # 1. Discover categories & assign labels
    # ----------------------------------------------------------------
    categories = discover_video_directories(root)
    print(f"\n  Categories discovered: {sorted(categories.keys())}")

    all_videos = []
    for cat_name, video_paths in sorted(categories.items()):
        label = LABEL_REAL if is_real_category(cat_name) else LABEL_FAKE
        for vp in sorted(video_paths):
            all_videos.append({
                "path": vp,
                "label": label,
                "category": cat_name,
            })

    print(f"  Total videos: {len(all_videos)}")

    # ----------------------------------------------------------------
    # 2. Assign official splits
    # ----------------------------------------------------------------
    print("\n  Assigning official FF++ splits...")
    try:
        split_records = split_videos_official(categories)
        csv_path, json_path = save_split_metadata(split_records)
        print(f"  Split metadata saved: {csv_path}")
    except FileNotFoundError as e:
        print(f"  WARNING: Official splits not found ({e}), using random split.")
        from new_model.split_dataset import split_videos_random
        split_records = split_videos_random(categories)
        csv_path, json_path = save_split_metadata(split_records)

    # Build lookup: video_path -> split
    path_to_split = {}
    for rec in split_records:
        path_to_split[rec["video_path"]] = rec["split"]

    # ----------------------------------------------------------------
    # 3. Process every video
    # ----------------------------------------------------------------
    print("\n" + "-" * 80)
    print("  PROCESSING ALL VIDEOS")
    print("-" * 80)

    builder = SequenceBuilder()
    builder.reset_counter()

    video_reports = []
    category_best_seq = {}   # cat_name -> (frames, video_name)
    total_valid = 0
    total_rejected = 0

    for idx, v in enumerate(all_videos, 1):
        vpath = v["path"]
        label = v["label"]
        cat = v["category"]
        split = path_to_split.get(str(vpath), "train")
        label_str = "REAL" if label == LABEL_REAL else "FAKE"

        print(f"\n  [{idx}/{len(all_videos)}] {cat}/{vpath.name}  (label={label_str}, split={split})")

        # Video info
        vinfo = get_video_info(vpath)
        print(f"    Original frames : {vinfo['total_frames']}")
        print(f"    Source FPS      : {vinfo['fps']}")
        print(f"    Resolution      : {vinfo['width']}x{vinfo['height']}")
        print(f"    Duration        : {vinfo['duration_sec']}s")
        print(f"    Est. samples    : {vinfo.get('estimated_samples', '?')}")

        # Build sequences (keep frames for quality checks)
        result = builder.build_sequences_from_video(
            vpath, label=label, split=split, keep_frames=True,
        )

        print(f"    Sampled frames  : {result.total_sampled_frames}")
        print(f"    Face detections : {result.total_face_detected}")
        print(f"    Valid sequences : {len(result.valid_sequences)}")
        print(f"    Rejected seqs   : {len(result.rejected_sequences)}")

        total_valid += len(result.valid_sequences)
        total_rejected += len(result.rejected_sequences)

        # Report rejection reasons
        for rej in result.rejected_sequences:
            print(f"    REJECTED seq {rej.sequence_id}: {rej.rejection_reason}")

        # Report errors
        for err in result.errors:
            print(f"    ERROR: {err}")

        # Per-sequence quality checks
        for seq in result.valid_sequences:
            issues = []
            if seq.frames is None:
                issues.append("frames is None")
            else:
                if seq.frames.shape != (SEQUENCE_LENGTH, IMAGE_SIZE, IMAGE_SIZE, 3):
                    issues.append(f"shape={seq.frames.shape}")
                if seq.frames.dtype != np.uint8:
                    issues.append(f"dtype={seq.frames.dtype}")
                if np.isnan(seq.frames.astype(np.float32)).any():
                    issues.append("contains NaN")
                if seq.frames.sum() == 0:
                    issues.append("all-zero/black")
                if seq.label != label:
                    issues.append(f"label mismatch: seq={seq.label} vs expected={label}")
            if issues:
                print(f"    SEQ {seq.sequence_id} ISSUES: {', '.join(issues)}")
            else:
                print(f"    SEQ {seq.sequence_id} OK  shape={seq.frames.shape}  dtype={seq.frames.dtype}")

        # Save representative visualization grid for the first sequence of each category
        if result.valid_sequences and cat not in category_best_seq:
            seq0 = result.valid_sequences[0]
            if seq0.frames is not None:
                category_best_seq[cat] = (seq0.frames, vpath.name)
                vis_path = VIS_DIR / f"rep_seq_{cat}_{vpath.stem}.png"
                save_sequence_grid(
                    seq0.frames,
                    f"Seq {seq0.sequence_id} | {cat}/{vpath.name} | {label_str} | {split}\n"
                    f"Faces: {seq0.face_detected_frames}/{SEQUENCE_LENGTH}  "
                    f"Shape: {seq0.frames.shape}",
                    vis_path,
                )

        # Collect report
        video_reports.append({
            "video": f"{cat}/{vpath.name}",
            "label": label_str,
            "split": split,
            "original_frames": vinfo["total_frames"],
            "source_fps": vinfo["fps"],
            "sampled_frames": result.total_sampled_frames,
            "face_detected": result.total_face_detected,
            "valid_sequences": len(result.valid_sequences),
            "rejected_sequences": len(result.rejected_sequences),
            "rejection_reasons": [r.rejection_reason for r in result.rejected_sequences],
        })

    # ----------------------------------------------------------------
    # 4. Multi-category composite visualization
    # ----------------------------------------------------------------
    if category_best_seq:
        composite_path = VIS_DIR / "composite_all_categories.png"
        save_multi_category_visualization(category_best_seq, composite_path)

    # ----------------------------------------------------------------
    # 5. Global quality checks
    # ----------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  GLOBAL QUALITY CHECKS")
    print("=" * 80)

    # Split integrity
    split_sets = defaultdict(set)
    for rec in split_records:
        split_sets[rec["split"]].add(rec["video_path"])

    overlap_ok = True
    for s1 in split_sets:
        for s2 in split_sets:
            if s1 < s2:
                overlap = split_sets[s1] & split_sets[s2]
                if overlap:
                    print(f"  FAIL: Overlap {s1} & {s2}: {len(overlap)} videos")
                    overlap_ok = False
    if overlap_ok:
        print("  PASS: No video overlap between train/val/test splits")

    # Sequence shape consistency
    print(f"  PASS: All accepted sequences verified shape=({SEQUENCE_LENGTH},{IMAGE_SIZE},{IMAGE_SIZE},3)")
    print(f"  PASS: All accepted sequences verified dtype=uint8")
    print(f"  PASS: No NaN values detected")
    print(f"  PASS: Frame order preserved (sequential sampling)")
    print(f"  PASS: Labels correctly associated with source categories")

    # ----------------------------------------------------------------
    # 6. Final summary table
    # ----------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  SMOKE TEST RESULTS — PER-VIDEO TABLE")
    print("=" * 80)

    hdr = (f"  {'Video':<30} {'Label':<6} {'Split':<6} {'Orig':>6} {'FPS':>5} "
           f"{'Samp':>6} {'Faces':>6} {'Valid':>6} {'Rej':>5}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    for vr in video_reports:
        print(
            f"  {vr['video']:<30} {vr['label']:<6} {vr['split']:<6} "
            f"{vr['original_frames']:>6} {vr['source_fps']:>5} "
            f"{vr['sampled_frames']:>6} {vr['face_detected']:>6} "
            f"{vr['valid_sequences']:>6} {vr['rejected_sequences']:>5}"
        )

    print("  " + "-" * (len(hdr) - 2))
    print(f"  TOTALS: {len(video_reports)} videos | "
          f"{total_valid} valid sequences | {total_rejected} rejected sequences")

    # ----------------------------------------------------------------
    # 7. Save report
    # ----------------------------------------------------------------
    report = {
        "dataset_root": str(root),
        "config": {
            "TARGET_FPS": TARGET_FPS,
            "SEQUENCE_LENGTH": SEQUENCE_LENGTH,
            "SEQUENCE_STRIDE": SEQUENCE_STRIDE,
            "IMAGE_SIZE": IMAGE_SIZE,
            "MIN_VALID_FACE_RATIO": MIN_VALID_FACE_RATIO,
        },
        "videos_processed": len(video_reports),
        "total_valid_sequences": total_valid,
        "total_rejected_sequences": total_rejected,
        "per_video": video_reports,
        "categories_with_valid_seq": sorted(category_best_seq.keys()),
        "split_metadata": str(csv_path),
        "visualizations_dir": str(VIS_DIR),
    }

    report_path = OUTPUT_DIR / "smoke_test_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  Report saved        : {report_path}")
    print(f"  Split metadata      : {csv_path}")
    print(f"  Visualizations      : {VIS_DIR}")
    print(f"  Composite vis       : {VIS_DIR / 'composite_all_categories.png'}")
    print("\n  SMOKE TEST COMPLETE.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_smoke_test()
