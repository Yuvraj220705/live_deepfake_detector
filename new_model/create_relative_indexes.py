"""
Create Dataset-Relative Sequence Index CSVs for Portable Cross-Platform & GPU Training.

Transforms absolute Windows paths into portable dataset-relative paths.
Example:
  Input:  C:\\Users\\Shree\\Downloads\\archive\\FaceForensics++_C23\\DeepFakeDetection\\01_02.mp4
  Output: DeepFakeDetection/01_02.mp4
"""

import pandas as pd
from pathlib import Path

DATASET_ROOT_STR = r"C:\Users\Shree\Downloads\archive\FaceForensics++_C23"


def make_path_relative(abs_path_str: str, root_str: str = DATASET_ROOT_STR) -> str:
    """Converts absolute video path to a dataset-relative forward-slash path string."""
    abs_p = Path(abs_path_str)
    root_p = Path(root_str)

    try:
        rel_p = abs_p.relative_to(root_p)
    except ValueError:
        # Fallback if root does not match prefix: find first known category subfolder
        parts = abs_p.parts
        categories = {"original", "Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures", "DeepFakeDetection"}
        found_idx = None
        for i, part in enumerate(parts):
            if part in categories:
                found_idx = i
                break
        if found_idx is not None:
            rel_p = Path(*parts[found_idx:])
        else:
            rel_p = abs_p

    # Convert backslashes to forward slashes for cross-platform compatibility
    return str(rel_p).replace("\\", "/")


def process_csv_file(input_csv: Path, output_csv: Path) -> dict:
    """Processes a single sequence index CSV file and saves relative version."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    total_rows = len(df)

    # Transform video_path column
    df["video_path"] = df["video_path"].apply(make_path_relative)

    # Save relative CSV
    df.to_csv(output_csv, index=False)

    return {
        "input_csv": str(input_csv),
        "output_csv": str(output_csv),
        "total_rows": total_rows,
        "sample_relative_path": df["video_path"].iloc[0],
    }


def main():
    output_dir = Path("new_model/output")

    files = [
        ("train_sequences.csv", "train_sequences_relative.csv"),
        ("val_sequences.csv", "val_sequences_relative.csv"),
        ("test_sequences.csv", "test_sequences_relative.csv"),
    ]

    summary = []
    for in_name, out_name in files:
        in_path = output_dir / in_name
        out_path = output_dir / out_name
        res = process_csv_file(in_path, out_path)
        summary.append(res)
        print(f"Created {out_name} with {res['total_rows']:,} rows. Example: {res['sample_relative_path']}")

    return summary


if __name__ == "__main__":
    main()
