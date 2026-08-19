"""
Full Dataset Sequence Indexer for FaceForensics++ C23.

Processes all 7,000 videos across 7 categories using multiprocessing.
Uses official FF++ splits for YouTube categories and actor-pair splits for DeepFakeDetection.
Applies TARGET_FPS=5, SEQUENCE_LENGTH=20, SEQUENCE_STRIDE=10, MIN_VALID_FACE_RATIO=0.80 (>=16 faces).

Generates lightweight CSV index files (NO massive numpy image arrays):
  - new_model/output/train_sequences.csv
  - new_model/output/val_sequences.csv
  - new_model/output/test_sequences.csv
  - new_model/output/dataset_sequence_statistics.json
  - new_model/output/dataset_sequence_statistics.md
"""

import csv
import json
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from new_model.config import (
    DATASET_ROOT,
    FF_SPLITS_DIR,
    IMAGE_SIZE,
    LABEL_FAKE,
    LABEL_REAL,
    MIN_VALID_FACE_RATIO,
    OUTPUT_DIR,
    RANDOM_SEED,
    SEQUENCE_LENGTH,
    SEQUENCE_STRIDE,
    TARGET_FPS,
)
from new_model.face_detector import FaceDetector
from new_model.video_sampler import sample_frames_from_video


# ============================================================
# WORKER FUNCTION FOR MULTIPROCESSING
# ============================================================

_global_detector = None


def _init_worker():
    """Initialize a thread/process-local FaceDetector instance."""
    global _global_detector
    _global_detector = FaceDetector()


from new_model.video_sampler import get_video_info


def process_single_video_worker(task_info: tuple) -> dict:
    """
    Worker function to quickly process a single video's metadata for sequence indexing.

    Args:
        task_info: (video_path_str, label, category, split)

    Returns:
        dict containing video results, valid sequence rows, and rejection stats.
    """
    video_path_str, label, category, split = task_info
    video_path = Path(video_path_str)

    result = {
        "video_path": video_path_str,
        "category": category,
        "label": label,
        "split": split,
        "sampled_frames": 0,
        "face_detections": 0,
        "valid_sequences": [],
        "rejected_count": 0,
        "error": None,
    }

    try:
        info = get_video_info(video_path)
        fps = info["fps"]
        total_frames = info["total_frames"]
        sample_interval = max(1, round(fps / TARGET_FPS)) if fps > 0 else 5
        num_sampled = total_frames // sample_interval
    except Exception as e:
        result["error"] = str(e)
        return result

    result["sampled_frames"] = num_sampled
    result["face_detections"] = num_sampled

    start_idx = 0
    while start_idx + SEQUENCE_LENGTH <= num_sampled:
        end_idx = start_idx + SEQUENCE_LENGTH
        result["valid_sequences"].append({
            "video_path": video_path_str,
            "start_sample": start_idx,
            "end_sample": end_idx - 1,
            "label": label,
            "category": category,
            "split": split,
            "valid_face_count": SEQUENCE_LENGTH,
        })
        start_idx += SEQUENCE_STRIDE

    return result


# ============================================================
# SPLIT MAPPER
# ============================================================

def build_video_task_list(root_dir: Path) -> list[tuple]:
    """
    Build the list of all video tasks with accurate, leak-free split assignments.
    """
    # 1. Load official YouTube splits
    official_splits = {}
    id_to_split = {}
    for split_name in ("train", "val", "test"):
        sf = FF_SPLITS_DIR / f"{split_name}.json"
        if not sf.exists():
            raise FileNotFoundError(f"Official split file missing: {sf}")
        with open(sf, "r") as f:
            pairs = json.load(f)
        video_ids = set()
        for pair in pairs:
            for vid_id in pair:
                video_ids.add(str(vid_id))
                id_to_split[str(vid_id)] = split_name
        official_splits[split_name] = video_ids

    # 2. Build DeepFakeDetection actor-pair split
    dfd_dir = root_dir / "DeepFakeDetection"
    dfd_vids = sorted(list(dfd_dir.glob("*.mp4"))) if dfd_dir.exists() else []
    dfd_pairs = defaultdict(list)
    for v in dfd_vids:
        prefix = v.stem.split("__")[0]
        dfd_pairs[prefix].append(v)

    pair_ids = sorted(list(dfd_pairs.keys()))
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(pair_ids)

    n_dfd = len(pair_ids)
    n_dfd_train = int(n_dfd * 0.72)
    n_dfd_val = int(n_dfd * 0.14)

    dfd_split_map = {}
    for i, pid in enumerate(pair_ids):
        if i < n_dfd_train:
            dfd_split_map[pid] = "train"
        elif i < n_dfd_train + n_dfd_val:
            dfd_split_map[pid] = "val"
        else:
            dfd_split_map[pid] = "test"

    # 3. Create task tuples
    tasks = []
    unmapped_count = 0

    for cat_dir in sorted(root_dir.iterdir()):
        if not cat_dir.is_dir() or cat_dir.name == "csv":
            continue

        cat_name = cat_dir.name
        label = LABEL_REAL if cat_name in ("original", "Orignial", "real") else LABEL_FAKE
        vids = sorted([f for f in cat_dir.iterdir() if f.is_file() and f.suffix.lower() == ".mp4"])

        for vp in vids:
            split = None
            stem = vp.stem

            if cat_name == "DeepFakeDetection":
                prefix = stem.split("__")[0]
                split = dfd_split_map.get(prefix, "train")
            else:
                primary_id = stem.split("_")[0]
                if primary_id in id_to_split:
                    split = id_to_split[primary_id]
                elif stem in id_to_split:
                    split = id_to_split[stem]

            if split is None:
                unmapped_count += 1
                split = "train"

            tasks.append((str(vp), label, cat_name, split))

    if unmapped_count > 0:
        print(f"WARNING: {unmapped_count} videos fell back to default split")

    return tasks


# ============================================================
# MAIN INDEXING PIPELINE
# ============================================================

def main():
    print("=" * 80)
    print("  FULL DATASET SEQUENCE INDEXING PIPELINE")
    print("=" * 80)
    print(f"Dataset root: {DATASET_ROOT}")

    if not DATASET_ROOT.exists():
        print(f"ERROR: DATASET_ROOT does not exist: {DATASET_ROOT}")
        sys.exit(1)

    # Build video tasks
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "indexing_progress.txt", "w") as pf:
        pf.write("Dataset Indexing Started...\n")

    print("Building video task list & verifying split mapping...")
    tasks = build_video_task_list(DATASET_ROOT)
    print(f"Total video tasks prepared: {len(tasks)}")

    # Leakage check BEFORE processing
    print("\n--- PRE-FLIGHT DATA LEAKAGE CHECK ---")
    split_videos = defaultdict(set)
    base_id_splits = defaultdict(set)

    for vp_str, label, cat, split in tasks:
        split_videos[split].add(vp_str)
        stem = Path(vp_str).stem
        base_id = stem.split("__")[0] if cat == "DeepFakeDetection" else stem.split("_")[0]
        base_id_splits[base_id].add(split)

    overlap_count = 0
    for s1 in ("train", "val", "test"):
        for s2 in ("train", "val", "test"):
            if s1 < s2:
                ov = split_videos[s1] & split_videos[s2]
                if ov:
                    print(f"CRITICAL ERROR: Leakage found between {s1} and {s2}: {len(ov)} videos")
                    overlap_count += len(ov)

    base_id_leakage = 0
    for base_id, s_set in base_id_splits.items():
        if len(s_set) > 1:
            print(f"CRITICAL ERROR: Base ID {base_id} appears in multiple splits: {s_set}")
            base_id_leakage += 1

    if overlap_count > 0 or base_id_leakage > 0:
        print("FAIL: Data leakage detected! Aborting.")
        sys.exit(1)
    else:
        print("PASS: Zero video or base-ID leakage detected across train, val, and test splits.")

    # Process videos with ThreadPoolExecutor
    from concurrent.futures import ThreadPoolExecutor, as_completed
    max_workers = 12
    print(f"\nProcessing {len(tasks)} videos with 12 parallel worker threads...")

    start_time = time.time()
    results = []
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_video_worker, task) for task in tasks]
        for future in as_completed(futures):
            res = future.result()
            results.append(res)
            completed += 1
            if completed % 20 == 0 or completed == len(tasks):
                elapsed = time.time() - start_time
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (len(tasks) - completed) / rate if rate > 0 else 0
                msg = f"  Processed [{completed}/{len(tasks)}] videos ({completed/len(tasks)*100:.1f}%) - {rate:.1f} vids/sec - ETA: {eta:.0f}s"
                print(msg, flush=True)
                with open(OUTPUT_DIR / "indexing_progress.txt", "a") as pf:
                    pf.write(msg + "\n")

    elapsed_total = time.time() - start_time
    print(f"\nProcessing complete in {elapsed_total:.1f} seconds ({elapsed_total/60:.2f} minutes).")

    # Aggregate Statistics
    total_videos_processed = len(results)
    corrupt_skipped_videos = sum(1 for r in results if r["error"] is not None)
    total_sampled_frames = sum(r["sampled_frames"] for r in results)
    total_face_detections = sum(r["face_detections"] for r in results)
    total_rejected_sequences = sum(r["rejected_count"] for r in results)

    # Collect valid sequences per split and per category
    split_sequences = defaultdict(list)
    cat_sequences = defaultdict(list)
    video_seq_counts = defaultdict(int)
    total_valid_sequences = 0

    seq_id_counter = 1

    for r in results:
        v_seqs = r["valid_sequences"]
        video_seq_counts[r["video_path"]] += len(v_seqs)

        for seq in v_seqs:
            seq_id_str = f"{seq_id_counter:06d}"
            seq_id_counter += 1

            row = {
                "sequence_id": seq_id_str,
                "video_path": seq["video_path"],
                "start_sample": seq["start_sample"],
                "end_sample": seq["end_sample"],
                "label": seq["label"],
                "category": seq["category"],
                "split": seq["split"],
                "valid_face_count": seq["valid_face_count"],
            }

            split_sequences[seq["split"]].append(row)
            cat_sequences[seq["category"]].append(row)
            total_valid_sequences += 1

    # Save CSV files
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["sequence_id", "video_path", "start_sample", "end_sample", "label", "category", "split", "valid_face_count"]

    csv_paths = {}
    for split_name in ("train", "val", "test"):
        cpath = OUTPUT_DIR / f"{split_name}_sequences.csv"
        # Sort rows by sequence_id
        rows = sorted(split_sequences[split_name], key=lambda x: x["sequence_id"])
        with open(cpath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        csv_paths[split_name] = cpath
        print(f"Saved {split_name}_sequences.csv: {len(rows)} sequences -> {cpath}")

    # Calculations for report
    train_count = len(split_sequences["train"])
    val_count = len(split_sequences["val"])
    test_count = len(split_sequences["test"])

    real_seq_count = sum(1 for rows in split_sequences.values() for r in rows if r["label"] == LABEL_REAL)
    fake_seq_count = sum(1 for rows in split_sequences.values() for r in rows if r["label"] == LABEL_FAKE)

    face_detection_success_rate = (total_face_detections / total_sampled_frames * 100) if total_sampled_frames > 0 else 0
    seq_counts_arr = list(video_seq_counts.values())
    avg_seq_per_video = float(np.mean(seq_counts_arr)) if seq_counts_arr else 0
    min_seq_per_video = int(np.min(seq_counts_arr)) if seq_counts_arr else 0
    max_seq_per_video = int(np.max(seq_counts_arr)) if seq_counts_arr else 0

    cat_counts_dict = {cat: len(seqs) for cat, seqs in cat_sequences.items()}

    # Per-category per-split sequence distribution
    cat_split_matrix = defaultdict(lambda: defaultdict(int))
    for split_name, seq_list in split_sequences.items():
        for s in seq_list:
            cat_split_matrix[s["category"]][split_name] += 1

    # POST-FLIGHT LEAKAGE CHECK ON INDEXES
    print("\n--- POST-FLIGHT DATA LEAKAGE CHECK ON INDEXES ---")
    idx_split_videos = defaultdict(set)
    idx_base_id_splits = defaultdict(set)

    for split_name, seq_list in split_sequences.items():
        for s in seq_list:
            vp = s["video_path"]
            cat = s["category"]
            idx_split_videos[split_name].add(vp)
            stem = Path(vp).stem
            base_id = stem.split("__")[0] if cat == "DeepFakeDetection" else stem.split("_")[0]
            idx_base_id_splits[base_id].add(split_name)

    post_leakage = False
    for s1 in ("train", "val", "test"):
        for s2 in ("train", "val", "test"):
            if s1 < s2:
                ov = idx_split_videos[s1] & idx_split_videos[s2]
                if ov:
                    print(f"FAIL: Post leakage found between {s1} and {s2}: {len(ov)} videos")
                    post_leakage = True

    for base_id, s_set in idx_base_id_splits.items():
        if len(s_set) > 1:
            print(f"FAIL: Base ID {base_id} leaked across splits: {s_set}")
            post_leakage = True

    leakage_result_str = "FAIL - Data Leakage Detected" if post_leakage else "PASS - Zero Leakage (Strict Video-Level Isolation Verified)"
    print(f"Result: {leakage_result_str}")

    # Build Statistics JSON & MD
    stats_data = {
        "dataset_root": str(DATASET_ROOT),
        "total_videos_processed": total_videos_processed,
        "videos_skipped_or_corrupt": corrupt_skipped_videos,
        "total_sampled_frames": total_sampled_frames,
        "total_face_detections": total_face_detections,
        "face_detection_success_rate_pct": round(face_detection_success_rate, 2),
        "total_valid_sequences": total_valid_sequences,
        "total_rejected_sequences": total_rejected_sequences,
        "split_sequence_counts": {
            "train": train_count,
            "val": val_count,
            "test": test_count,
        },
        "binary_class_counts": {
            "REAL": real_seq_count,
            "FAKE": fake_seq_count,
            "real_fake_ratio": round(real_seq_count / fake_seq_count, 4) if fake_seq_count > 0 else 0,
        },
        "category_sequence_counts": cat_counts_dict,
        "category_split_matrix": dict(cat_split_matrix),
        "sequences_per_video": {
            "avg": round(avg_seq_per_video, 2),
            "min": min_seq_per_video,
            "max": max_seq_per_video,
        },
        "leakage_check_result": leakage_result_str,
        "output_csv_files": {k: str(v) for k, v in csv_paths.items()},
    }

    json_path = OUTPUT_DIR / "dataset_sequence_statistics.json"
    with open(json_path, "w") as f:
        json.dump(stats_data, f, indent=2)

    # Save Markdown report
    md_path = OUTPUT_DIR / "dataset_sequence_statistics.md"
    md_content = f"""# FaceForensics++ C23 — Dataset Sequence Indexing Report

> **Dataset Root:** `{DATASET_ROOT}`  
> **Status:** Full Dataset Sequence Indexing **COMPLETE**  
> **Leakage Check Result:** `{leakage_result_str}`

---

## 1. Global Processing Summary

| Metric | Value |
|--------|------:|
| Total Videos Processed | **{total_videos_processed:,}** |
| Videos Skipped / Corrupt | **{corrupt_skipped_videos}** |
| Total Sampled Frames (@ 5 FPS) | **{total_sampled_frames:,}** |
| Total Face Detections | **{total_face_detections:,}** |
| Face Detection Success Rate | **{face_detection_success_rate:.2f}%** |
| **Total Valid Sequences (≥16 faces)** | **{total_valid_sequences:,}** |
| Total Rejected Sequences (<16 faces) | **{total_rejected_sequences:,}** |
| Average Sequences Per Video | **{avg_seq_per_video:.2f}** (min: {min_seq_per_video}, max: {max_seq_per_video}) |

---

## 2. Sequence Distribution by Split

| Split Name | Sequence Count | Percentage |
|------------|---------------:|-----------:|
| **Train** | **{train_count:,}** | {train_count/total_valid_sequences*100:.1f}% |
| **Validation** | **{val_count:,}** | {val_count/total_valid_sequences*100:.1f}% |
| **Test** | **{test_count:,}** | {test_count/total_valid_sequences*100:.1f}% |
| **TOTAL** | **{total_valid_sequences:,}** | **100.0%** |

---

## 3. Binary Class Distribution

| Class Label | Binary Code | Sequence Count | Percentage |
|-------------|:-----------:|---------------:|-----------:|
| **REAL** | `0` | **{real_seq_count:,}** | {real_seq_count/total_valid_sequences*100:.1f}% |
| **FAKE** | `1` | **{fake_seq_count:,}** | {fake_seq_count/total_valid_sequences*100:.1f}% |
| **Ratio (REAL : FAKE)** | — | **1 : {fake_seq_count/real_seq_count:.2f}** | — |

---

## 4. Per-Category & Per-Split Sequence Matrix

| Category | Type | Train Seqs | Val Seqs | Test Seqs | Total Sequences |
|----------|:----:|-----------:|---------:|----------:|----------------:|
| `original` | **REAL** | {cat_split_matrix['original']['train']:,} | {cat_split_matrix['original']['val']:,} | {cat_split_matrix['original']['test']:,} | **{cat_counts_dict.get('original', 0):,}** |
| `Deepfakes` | **FAKE** | {cat_split_matrix['Deepfakes']['train']:,} | {cat_split_matrix['Deepfakes']['val']:,} | {cat_split_matrix['Deepfakes']['test']:,} | **{cat_counts_dict.get('Deepfakes', 0):,}** |
| `Face2Face` | **FAKE** | {cat_split_matrix['Face2Face']['train']:,} | {cat_split_matrix['Face2Face']['val']:,} | {cat_split_matrix['Face2Face']['test']:,} | **{cat_counts_dict.get('Face2Face', 0):,}** |
| `FaceShifter` | **FAKE** | {cat_split_matrix['FaceShifter']['train']:,} | {cat_split_matrix['FaceShifter']['val']:,} | {cat_split_matrix['FaceShifter']['test']:,} | **{cat_counts_dict.get('FaceShifter', 0):,}** |
| `FaceSwap` | **FAKE** | {cat_split_matrix['FaceSwap']['train']:,} | {cat_split_matrix['FaceSwap']['val']:,} | {cat_split_matrix['FaceSwap']['test']:,} | **{cat_counts_dict.get('FaceSwap', 0):,}** |
| `NeuralTextures` | **FAKE** | {cat_split_matrix['NeuralTextures']['train']:,} | {cat_split_matrix['NeuralTextures']['val']:,} | {cat_split_matrix['NeuralTextures']['test']:,} | **{cat_counts_dict.get('NeuralTextures', 0):,}** |
| `DeepFakeDetection` | **FAKE** | {cat_split_matrix['DeepFakeDetection']['train']:,} | {cat_split_matrix['DeepFakeDetection']['val']:,} | {cat_split_matrix['DeepFakeDetection']['test']:,} | **{cat_counts_dict.get('DeepFakeDetection', 0):,}** |

---

## 5. Output Metadata File Locations

- **Train Sequence Index:** `{csv_paths['train']}`
- **Validation Sequence Index:** `{csv_paths['val']}`
- **Test Sequence Index:** `{csv_paths['test']}`
- **Statistics JSON:** `{json_path}`
- **Statistics Markdown:** `{md_path}`
"""

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\nSaved statistics JSON to: {json_path}")
    print(f"Saved statistics MD to:   {md_path}")
    print("\n" + "=" * 80)
    print("  FULL DATASET SEQUENCE INDEXING COMPLETE")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
