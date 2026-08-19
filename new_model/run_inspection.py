"""Standalone inspection script — run directly to inspect the dataset."""

import cv2
import json
from pathlib import Path

root = Path(r"C:\Users\Shree\Downloads\Videos\Videos")
splits_dir = Path(r"C:\Users\Shree\Downloads\FaceForensics-master\FaceForensics-master\dataset\splits")


def main():
    print("=" * 70)
    print("  FACEFORENSICS++ C23 DATASET INSPECTION")
    print("=" * 70)
    print(f"\n  Dataset Root: {root}")
    print(f"  Root exists: {root.exists()}")

    # List all subdirectories
    print(f"\n  Subdirectories:")
    categories = {}
    for d in sorted(root.iterdir()):
        if d.is_dir():
            videos = list(d.glob("*.mp4")) + list(d.glob("*.avi")) + list(d.glob("*.mkv"))
            categories[d.name] = videos
            print(f"    {d.name}/ ({len(videos)} videos)")

    # Classify real vs fake
    real_dirs = {"Orignial", "Original", "original", "youtube", "real", "original_sequences"}
    fake_count = 0
    real_count = 0
    for cat, vids in categories.items():
        if cat in real_dirs:
            real_count += len(vids)
        else:
            fake_count += len(vids)

    print(f"\n  Classification:")
    print(f"    Real videos: {real_count}")
    print(f"    Fake videos: {fake_count}")
    print(f"    Total videos: {real_count + fake_count}")

    # Detailed per-video metadata
    print()
    print("-" * 90)
    header = f"  {'Category':<15} {'Video':<20} {'Frames':>8} {'FPS':>8} {'Dur_sec':>10} {'Resolution':>14} {'Readable':>10}"
    print(header)
    print("-" * 90)

    all_extensions = set()
    all_good = True
    for cat, vids in sorted(categories.items()):
        for v in sorted(vids):
            all_extensions.add(v.suffix.lower())
            cap = cv2.VideoCapture(str(v))
            if not cap.isOpened():
                print(f"  {cat:<15} {v.name:<20} {'CANNOT OPEN':>8}")
                all_good = False
                continue

            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            dur = round(frames / fps, 2) if fps > 0 else -1

            # Read first frame to verify readability
            ret, frame = cap.read()
            readable = "YES" if ret and frame is not None else "NO"
            if not ret:
                all_good = False

            res = f"{w}x{h}"
            print(f"  {cat:<15} {v.name:<20} {frames:>8} {fps:>8.1f} {dur:>10.2f} {res:>14} {readable:>10}")
            cap.release()

    print("-" * 90)
    print(f"\n  Video extensions found: {sorted(all_extensions)}")
    print(f"  All videos readable: {'YES' if all_good else 'NO'}")

    # Check for official splits
    print(f"\n  Official FF++ split files:")
    if splits_dir.exists():
        for sf in sorted(splits_dir.iterdir()):
            with open(sf) as f:
                data = json.load(f)
            print(f"    {sf.name}: {len(data)} video pairs")
        print(f"    Split files available: YES")
    else:
        print(f"    Split files available: NO")

    # Count total video IDs in splits
    total_ids = set()
    split_counts = {}
    for split_name in ["train", "val", "test"]:
        sf = splits_dir / f"{split_name}.json"
        if sf.exists():
            with open(sf) as f:
                pairs = json.load(f)
            ids = set()
            for pair in pairs:
                for vid_id in pair:
                    ids.add(vid_id)
                    total_ids.add(vid_id)
            split_counts[split_name] = len(ids)

    print(f"\n  Official split video ID counts:")
    for s, c in split_counts.items():
        print(f"    {s}: {c} unique IDs")
    print(f"    Total unique IDs: {len(total_ids)}")

    # Check which of our videos match official splits
    print(f"\n  Matching dataset videos to official splits:")
    for cat, vids in sorted(categories.items()):
        for v in sorted(vids):
            stem = v.stem
            parts = stem.split("_")
            matched_split = None
            for split_name in ["train", "val", "test"]:
                sf = splits_dir / f"{split_name}.json"
                if sf.exists():
                    with open(sf) as f:
                        pairs = json.load(f)
                    for pair in pairs:
                        if parts[0] in pair or stem in [f"{p[0]}_{p[1]}" for p in [pair]]:
                            matched_split = split_name
                            break
                    if matched_split:
                        break
            print(f"    {cat}/{v.name} -> stem={stem}, parts={parts}, matched_split={matched_split or 'NOT FOUND'}")

    # Summary
    print()
    print("=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  Dataset root:       {root}")
    print(f"  Categories:         {sorted(categories.keys())}")
    print(f"  Real category:      'Orignial' (typo in original dataset)")
    print(f"  Fake categories:    {sorted(k for k in categories.keys() if k not in real_dirs)}")
    print(f"  Real videos:        {real_count}")
    print(f"  Fake videos:        {fake_count} across {len(categories) - (1 if real_count > 0 else 0)} manipulation types")
    print(f"  Total videos:       {real_count + fake_count}")
    print(f"  Extensions:         {sorted(all_extensions)}")
    print(f"  All readable:       {'YES' if all_good else 'NO'}")
    print(f"  Official splits:    Available at {splits_dir}")
    print(f"  Manipulation types: Deepfake, Face2Face, Faceshifter, FaceSwap, NeuralText")
    print("=" * 70)


if __name__ == "__main__":
    main()
