"""
Copy and Package clean source code for Kaggle GPU deployment.
Creates new_model_code/new_model/ containing ONLY clean Python source files and Haar cascade XML.
"""

import shutil
import os
import sys
from pathlib import Path

SOURCE_DIR = Path(r"c:\live_deepfake_detector\new_model")
TARGET_DIR = Path(r"c:\live_deepfake_detector\new_model_code\new_model")


def copy_code_package():
    print("=" * 80)
    print("  CREATING KAGGLE CODE PACKAGE (new_model_code/new_model/)")
    print("=" * 80 + "\n")

    # Clean existing target directory if present
    if TARGET_DIR.parent.exists():
        shutil.rmtree(TARGET_DIR.parent)

    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    (TARGET_DIR / "models").mkdir(parents=True, exist_ok=True)

    # Required files list
    files_to_copy = [
        "__init__.py",
        "config.py",
        "face_detector.py",
        "haarcascade_frontalface_default.xml",
        "dataset.py",
        "dataloader.py",
        "train.py",
        "gpu_preflight_test.py",
        "smoke_test.py",
        "models/__init__.py",
        "models/rgb_gru.py",
    ]

    copied_files = []
    total_bytes = 0

    for file_rel in files_to_copy:
        src_path = SOURCE_DIR / file_rel
        dst_path = TARGET_DIR / file_rel

        if not src_path.exists():
            raise FileNotFoundError(f"Source file missing: {src_path}")

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)

        size = dst_path.stat().st_size
        total_bytes += size
        copied_files.append((file_rel, size))
        print(f"Copied: new_model/{file_rel:<35} ({size / 1024:.2f} KB)")

    print("-" * 80)
    print(f"Total Files Copied: {len(copied_files)}")
    print(f"Total Package Size: {total_bytes / 1024:.2f} KB ({total_bytes / (1024**2):.2f} MB)\n")

    # Import Verification
    print("Verifying Module Imports inside new_model_code...")
    sys.path.insert(0, str(TARGET_DIR.parent))

    try:
        import new_model
        import new_model.config
        import new_model.face_detector
        import new_model.dataset
        import new_model.dataloader
        import new_model.models.rgb_gru
        import new_model.gpu_preflight_test
        import new_model.train

        print("[PASS] All module imports verified successfully with ZERO missing dependencies.\n")
    except Exception as e:
        print(f"[FAIL] Import error: {e}")
        raise e

    # Print ASCII folder structure
    print("FINAL FOLDER STRUCTURE:")
    print("new_model_code/")
    print("  +-- new_model/")
    print("      |-- __init__.py")
    print("      |-- config.py")
    print("      |-- dataset.py")
    print("      |-- dataloader.py")
    print("      |-- face_detector.py")
    print("      |-- gpu_preflight_test.py")
    print("      |-- haarcascade_frontalface_default.xml")
    print("      |-- smoke_test.py")
    print("      |-- train.py")
    print("      +-- models/")
    print("          |-- __init__.py")
    print("          |-- rgb_gru.py\n")

    return copied_files, total_bytes


if __name__ == "__main__":
    copy_code_package()
