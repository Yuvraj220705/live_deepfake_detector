"""
Path Resolution & Portable Dataset Index Verification Test.

Tests relative CSV sequence indexes (train_sequences_relative.csv, val_sequences_relative.csv, test_sequences_relative.csv)
against local DATASET_ROOT to ensure 100% path resolution and cross-platform portability.
"""

import random
import pandas as pd
from pathlib import Path
from new_model.config import DATASET_ROOT


def test_path_resolution():
    print("=" * 80)
    print("  PORTABLE DATASET INDEX & PATH RESOLUTION TEST")
    print("=" * 80 + "\n")

    print(f"Configured DATASET_ROOT: {DATASET_ROOT}")
    print(f"DATASET_ROOT exists locally: {DATASET_ROOT.exists()}\n")

    output_dir = Path("new_model/output")
    files = [
        ("Train", output_dir / "train_sequences_relative.csv"),
        ("Validation", output_dir / "val_sequences_relative.csv"),
        ("Test", output_dir / "test_sequences_relative.csv"),
    ]

    total_all_rows = 0
    total_unique_paths = 0
    total_resolved_paths = 0
    total_missing_paths = 0

    results_table = []

    for name, csv_path in files:
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing CSV file: {csv_path}")

        df = pd.read_csv(csv_path)
        row_count = len(df)
        total_all_rows += row_count

        unique_rel_paths = df["video_path"].unique()
        n_unique = len(unique_rel_paths)
        total_unique_paths += n_unique

        # Resolve paths against DATASET_ROOT
        resolved_count = 0
        missing_count = 0
        missing_examples = []

        for rel_p_str in unique_rel_paths:
            resolved_p = DATASET_ROOT / rel_p_str
            if resolved_p.exists():
                resolved_count += 1
            else:
                missing_count += 1
                if len(missing_examples) < 3:
                    missing_examples.append(rel_p_str)

        total_resolved_paths += resolved_count
        total_missing_paths += missing_count

        sample_examples = list(unique_rel_paths[:3])

        results_table.append(
            {
                "split": name,
                "csv_file": csv_path.name,
                "total_rows": row_count,
                "unique_videos": n_unique,
                "resolved_videos": resolved_count,
                "missing_videos": missing_count,
                "resolution_rate": f"{(resolved_count / n_unique) * 100:.2f}%",
                "examples": sample_examples,
            }
        )

    # Output detailed report
    for item in results_table:
        print(f"--- Split: {item['split']} ({item['csv_file']}) ---")
        print(f"  Total Sequence Rows:  {item['total_rows']:,}")
        print(f"  Unique Video Paths:   {item['unique_videos']:,}")
        print(f"  Successfully Resolved: {item['resolved_videos']:,} ({item['resolution_rate']})")
        print(f"  Missing Video Paths:  {item['missing_videos']}")
        print("  Example Relative Paths:")
        for ex in item["examples"]:
            print(f"    - {ex}")
        print()

    print("=" * 80)
    print("SUMMARY RESULTS:")
    print(f"  Total Sequence Index Rows Across All Splits: {total_all_rows:,}")
    print(f"  Total Unique Video Paths Tested:             {total_unique_paths:,}")
    print(f"  Total Successfully Resolved Paths:          {total_resolved_paths:,}")
    print(f"  Total Missing Paths:                        {total_missing_paths}")
    print(f"  Overall Path Resolution Success Rate:       {(total_resolved_paths / total_unique_paths) * 100:.2f}%")
    print("=" * 80 + "\n")

    assert total_missing_paths == 0, f"Failed: {total_missing_paths} video paths could not be resolved!"
    print("[PASS] All sequence index relative paths resolved 100% successfully against DATASET_ROOT.\n")


if __name__ == "__main__":
    test_path_resolution()
