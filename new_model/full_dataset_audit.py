"""
Full Dataset Audit Script for FaceForensics++ C23.
Path: C:\\Users\\Shree\\Downloads\\archive\\FaceForensics++_C23

Fast, memory-efficient inspection of all video headers and splits.
Does NOT decode full videos or create any sequence files.
"""

import json
import os
import sys
import numpy as np
import cv2
from pathlib import Path
from collections import defaultdict, Counter

DATASET_ROOT = Path(r"C:\Users\Shree\Downloads\archive\FaceForensics++_C23")
FF_REPO_SPLITS = Path(r"C:\Users\Shree\Downloads\FaceForensics-master\FaceForensics-master\dataset\splits")


def main():
    print("=" * 80)
    print("  FACEFORENSICS++ C23 FULL DATASET AUDIT")
    print("=" * 80)
    print(f"Dataset Root: {DATASET_ROOT}")

    if not DATASET_ROOT.exists():
        print(f"ERROR: Path does not exist: {DATASET_ROOT}")
        sys.exit(1)

    # 1. Folder structure
    print("\n1. FOLDER STRUCTURE:")
    root_dirs = []
    root_files = []
    for item in sorted(DATASET_ROOT.iterdir()):
        if item.is_dir():
            root_dirs.append(item.name)
            count = len(list(item.iterdir()))
            print(f"  +-- {item.name}/ ({count} items)")
        else:
            root_files.append(item.name)
            print(f"  +-- {item.name}")

    # 2. Discover video categories & count videos
    print("\n2. CATEGORY AUDIT & VIDEO COUNTS:")
    category_videos = {}
    video_extensions = set()
    total_videos = 0

    for cat_name in root_dirs:
        cat_dir = DATASET_ROOT / cat_name
        if cat_name == "csv":
            continue
        vids = [
            f for f in cat_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov", ".webm"}
        ]
        category_videos[cat_name] = vids
        total_videos += len(vids)
        for v in vids:
            video_extensions.add(v.suffix.lower())
        print(f"  - {cat_name:<20}: {len(vids)} videos")

    print(f"\n3. TOTAL NUMBER OF VIDEOS: {total_videos}")
    print(f"\n4. VIDEO EXTENSIONS FOUND: {sorted(list(video_extensions))}")

    # 5-8. Header audit (FPS, Resolution, Duration, Readability)
    print("\n5-8. VIDEO HEADER AUDIT (Readability, FPS, Resolution, Duration):")
    print("Inspecting video headers across dataset...")

    unreadable_count = 0
    fps_list = []
    res_list = []
    dur_list = []
    frame_counts = []

    cat_stats = {}

    for cat_name, vids in category_videos.items():
        cat_unreadable = 0
        cat_fps = []
        cat_res = []
        cat_dur = []

        for v in vids:
            cap = cv2.VideoCapture(str(v))
            if not cap.isOpened():
                unreadable_count += 1
                cat_unreadable += 1
                continue

            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Test reading 1st frame
            ret, frame = cap.read()
            cap.release()

            if not ret or frame is None:
                unreadable_count += 1
                cat_unreadable += 1
                continue

            dur = frames / fps if fps > 0 else 0

            fps_list.append(fps)
            res_list.append((w, h))
            dur_list.append(dur)
            frame_counts.append(frames)

            cat_fps.append(fps)
            cat_res.append((w, h))
            cat_dur.append(dur)

        res_counts = Counter(cat_res)
        fps_counts = Counter(cat_fps)

        cat_stats[cat_name] = {
            "total": len(vids),
            "unreadable": cat_unreadable,
            "fps_modes": fps_counts.most_common(2),
            "res_modes": res_counts.most_common(2),
            "dur_range": (round(min(cat_dur), 2), round(max(cat_dur), 2)) if cat_dur else (0, 0),
            "dur_mean": round(float(np.mean(cat_dur)), 2) if cat_dur else 0,
        }

    print(f"\n  UNREADABLE/CORRUPT VIDEOS: {unreadable_count} / {total_videos}")

    fps_counter = Counter([round(f, 2) for f in fps_list])
    res_counter = Counter(res_list)

    print(f"\n  FPS RANGE & REPRESENTATIVE VALUES:")
    print(f"    Min FPS: {min(fps_list):.2f}, Max FPS: {max(fps_list):.2f}")
    print(f"    Most Common FPS Values:")
    for fps_val, count in fps_counter.most_common(5):
        pct = (count / len(fps_list)) * 100
        print(f"      - {fps_val} FPS: {count} videos ({pct:.1f}%)")

    print(f"\n  RESOLUTION RANGE:")
    print(f"    Unique Resolutions Found: {len(res_counter)}")
    print(f"    Most Common Resolutions:")
    for res_val, count in res_counter.most_common(5):
        pct = (count / len(res_list)) * 100
        print(f"      - {res_val[0]}x{res_val[1]}: {count} videos ({pct:.1f}%)")

    print(f"\n  DURATION RANGE:")
    print(f"    Min Duration: {min(dur_list):.2f} seconds")
    print(f"    Max Duration: {max(dur_list):.2f} seconds")
    print(f"    Mean Duration: {np.mean(dur_list):.2f} seconds")
    print(f"    Median Duration: {np.median(dur_list):.2f} seconds")

    # 9-12. Splits Audit
    print("\n" + "=" * 80)
    print("9-12. OFFICIAL TRAIN / VALIDATION / TEST SPLITS AUDIT")
    print("=" * 80)

    # Check splits files in repo and csv dir
    repo_splits_exist = FF_REPO_SPLITS.exists()
    csv_dir = DATASET_ROOT / "csv"
    csv_dir_exist = csv_dir.exists()

    print(f"Repo Splits Dir ({FF_REPO_SPLITS}): {'EXISTS' if repo_splits_exist else 'NOT FOUND'}")
    print(f"Dataset CSV Dir ({csv_dir}): {'EXISTS' if csv_dir_exist else 'NOT FOUND'}")

    splits_data = {}
    for split_name in ["train", "val", "test"]:
        sf = FF_REPO_SPLITS / f"{split_name}.json"
        if sf.exists():
            with open(sf) as f:
                pairs = json.load(f)
            splits_data[split_name] = pairs
            print(f"  - Official {split_name}.json: {len(pairs)} video pairs")
        else:
            print(f"  - Official {split_name}.json: NOT FOUND")

    # Mapping videos to splits and checking duplicates
    split_ids = defaultdict(set)
    all_split_ids = []

    for split_name, pairs in splits_data.items():
        for pair in pairs:
            # Pair has [id1, id2] or [id]
            for vid_id in pair:
                split_ids[split_name].add(vid_id)
                all_split_ids.append(vid_id)

    print("\n11. DUPLICATE VIDEO ID CHECK ACROSS SPLITS:")
    train_ids = split_ids.get("train", set())
    val_ids = split_ids.get("val", set())
    test_ids = split_ids.get("test", set())

    train_val_overlap = train_ids & val_ids
    train_test_overlap = train_ids & test_ids
    val_test_overlap = val_ids & test_ids

    total_overlap = len(train_val_overlap) + len(train_test_overlap) + len(val_test_overlap)

    if total_overlap == 0:
        print("  PASS: 0 duplicate video IDs across train, val, and test splits.")
    else:
        print(f"  FAIL: Overlap detected! Train-Val: {len(train_val_overlap)}, Train-Test: {len(train_test_overlap)}, Val-Test: {len(val_test_overlap)}")

    print("\n10 & 12. SPLIT DISTRIBUTION & VIDEO MAPPING:")
    print(f"  - Unique Train Video IDs: {len(train_ids)}")
    print(f"  - Unique Val Video IDs:   {len(val_ids)}")
    print(f"  - Unique Test Video IDs:  {len(test_ids)}")
    print(f"  - Total Unique Video IDs: {len(set(all_split_ids))}")

    # Check mapping against actual videos in category directories
    print("\n  Mapping actual videos in categories to official split IDs:")
    all_found_ids = set()
    for cat_name, vids in category_videos.items():
        cat_split_counts = defaultdict(int)
        unmapped = 0
        for v in vids:
            stem = v.stem
            # ID is usually stem (e.g., '001') or first part before underscore (e.g., '001_002' -> '001')
            parts = stem.split("_")
            primary_id = parts[0]
            all_found_ids.add(primary_id)

            mapped_split = None
            if primary_id in train_ids:
                mapped_split = "train"
            elif primary_id in val_ids:
                mapped_split = "val"
            elif primary_id in test_ids:
                mapped_split = "test"

            if mapped_split:
                cat_split_counts[mapped_split] += 1
            else:
                unmapped += 1

        print(f"    - Category '{cat_name}': Train={cat_split_counts['train']}, Val={cat_split_counts['val']}, Test={cat_split_counts['test']}, Unmapped={unmapped}")

    # Total assigned videos per split
    # For standard FF++, each original ID appears as 1 original video + 1 video per manipulation method.
    total_train_videos = len(train_ids) * len(category_videos)
    total_val_videos = len(val_ids) * len(category_videos)
    total_test_videos = len(test_ids) * len(category_videos)

    print("\n  SUMMARY OF ASSIGNED VIDEOS PER SPLIT ACROSS ALL 7 CATEGORIES:")
    print(f"    - Train Split:      {len(train_ids)} IDs × {len(category_videos)} categories = {total_train_videos} videos")
    print(f"    - Validation Split: {len(val_ids)} IDs × {len(category_videos)} categories = {total_val_videos} videos")
    print(f"    - Test Split:       {len(test_ids)} IDs × {len(category_videos)} categories = {total_test_videos} videos")
    print(f"    - Total Videos:     {total_train_videos + total_val_videos + total_test_videos}")

    # Save detailed json report
    output_json = Path(r"c:\live_deepfake_detector\new_model\output\full_dataset_audit_report.json")
    audit_data = {
        "dataset_root": str(DATASET_ROOT),
        "total_categories": len(category_videos),
        "total_videos": total_videos,
        "extensions": sorted(list(video_extensions)),
        "unreadable_videos": unreadable_count,
        "fps": {
            "min": float(min(fps_list)),
            "max": float(max(fps_list)),
            "most_common": [(float(k), v) for k, v in fps_counter.most_common(5)],
        },
        "resolution": {
            "unique_count": len(res_counter),
            "most_common": [([r[0], r[1]], count) for r, count in res_counter.most_common(5)],
        },
        "duration": {
            "min_sec": float(min(dur_list)),
            "max_sec": float(max(dur_list)),
            "mean_sec": float(np.mean(dur_list)),
            "median_sec": float(np.median(dur_list)),
        },
        "splits": {
            "train_unique_ids": len(train_ids),
            "val_unique_ids": len(val_ids),
            "test_unique_ids": len(test_ids),
            "duplicate_ids_across_splits": total_overlap,
            "train_total_videos": total_train_videos,
            "val_total_videos": total_val_videos,
            "test_total_videos": total_test_videos,
        },
        "per_category_stats": cat_stats,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(audit_data, f, indent=2)

    print(f"\nDetailed Audit JSON saved to: {output_json}")
    print("\n" + "=" * 80)
    print("  FULL DATASET AUDIT COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
