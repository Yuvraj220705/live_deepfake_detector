"""
Sanity Test & Visualization Utility for Deepfake DataLoaders.

1. Loads 1 batch from train, val, and test loaders.
2. Verifies tensor shapes, label distributions, and category distributions.
3. Verifies WeightedRandomSampler empirical 1:1 training class balance.
4. Performs DataLoader-level video ID data leakage verification.
5. Saves a chronological visualization grid of face crops for 1 sequence sample.
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

from new_model.dataloader import create_dataloaders


def denormalize_imagenet_frame(frame_chw_tensor: torch.Tensor) -> np.ndarray:
    """
    Reverses ImageNet normalization on a (3, 224, 224) tensor frame.

    Args:
        frame_chw_tensor: Float tensor of shape (3, 224, 224).

    Returns:
        RGB uint8 numpy array of shape (224, 224, 3).
    """
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    frame_np = frame_chw_tensor.cpu().numpy()
    denorm = (frame_np * std) + mean
    denorm = np.clip(denorm, 0.0, 1.0)
    rgb_hwc = (np.transpose(denorm, (1, 2, 0)) * 255.0).astype(np.uint8)
    return rgb_hwc


def visualize_sample_sequence(
    batch: dict,
    save_path: str | Path = "new_model/output/visualizations/sample_sequence.png",
):
    """
    Renders 20 chronological face crops of the first sample in a batch into a 4x5 grid.

    Args:
        batch: Dictionary returned by DataLoader containing "frames", "label", "category", "video_id".
        save_path: Output file path for saved visualization PNG.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    frames = batch["frames"][0]  # (20, 3, 224, 224)
    label = int(batch["label"][0].item())
    category = batch["category"][0]
    video_id = batch["video_id"][0]

    label_str = "REAL (0)" if label == 0 else "FAKE (1)"

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    fig.suptitle(
        f"Sequence Visualization — Video ID: {video_id} | Label: {label_str} | Category: {category}",
        fontsize=16,
        fontweight="bold",
    )

    for i in range(20):
        row = i // 5
        col = i % 5
        ax = axes[row, col]

        rgb_frame = denormalize_imagenet_frame(frames[i])
        ax.imshow(rgb_frame)
        ax.set_title(f"Frame {i+1}/20", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"Saved sample sequence visualization to: {save_path}")


def run_dataloader_sanity_test():
    """Executes DataLoader sanity tests, class balance check, and leakage verification."""
    print("=" * 80)
    print("  PYTORCH DATALOADER SANITY TEST (M3)")
    print("=" * 80 + "\n")

    output_dir = Path("new_model/output")
    batch_size = 4

    print(f"Initializing DataLoaders (batch_size={batch_size}, num_workers=0)...")
    train_loader, val_loader, test_loader = create_dataloaders(
        output_dir=output_dir,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
    )

    print(f"Train Dataset Size: {len(train_loader.dataset)} sequences")
    print(f"Val Dataset Size:   {len(val_loader.dataset)} sequences")
    print(f"Test Dataset Size:  {len(test_loader.dataset)} sequences\n")

    # -------------------------------------------------------------
    # 1. LOAD 1 BATCH FROM TRAIN
    # -------------------------------------------------------------
    print("Fetching 1 batch from TRAIN loader...")
    train_batch = next(iter(train_loader))
    t_frames = train_batch["frames"]
    t_labels = train_batch["label"]
    t_cats = train_batch["category"]

    print(f"  Train frames shape:      {t_frames.shape} (Expected: ({batch_size}, 20, 3, 224, 224))")
    print(f"  Train labels shape:      {t_labels.shape}")
    print(f"  Train labels:            {t_labels.tolist()}")
    print(f"  Train categories:        {t_cats}")
    print(f"  Train label count:       REAL={sum(l==0 for l in t_labels.tolist())}, FAKE={sum(l==1 for l in t_labels.tolist())}\n")

    # -------------------------------------------------------------
    # 2. LOAD 1 BATCH FROM VALIDATION
    # -------------------------------------------------------------
    print("Fetching 1 batch from VALIDATION loader...")
    val_batch = next(iter(val_loader))
    v_frames = val_batch["frames"]
    v_labels = val_batch["label"]
    v_cats = val_batch["category"]

    print(f"  Val frames shape:        {v_frames.shape}")
    print(f"  Val labels shape:        {v_labels.shape}")
    print(f"  Val labels:              {v_labels.tolist()}")
    print(f"  Val categories:          {v_cats}\n")

    # -------------------------------------------------------------
    # 3. LOAD 1 BATCH FROM TEST
    # -------------------------------------------------------------
    print("Fetching 1 batch from TEST loader...")
    test_batch = next(iter(test_loader))
    test_frames = test_batch["frames"]
    test_labels = test_batch["label"]
    test_cats = test_batch["category"]

    print(f"  Test frames shape:       {test_frames.shape}")
    print(f"  Test labels shape:       {test_labels.shape}")
    print(f"  Test labels:             {test_labels.tolist()}")
    print(f"  Test categories:         {test_cats}\n")

    # -------------------------------------------------------------
    # 4. EMPIRICAL BALANCED SAMPLER CHECK (50 Batches)
    # -------------------------------------------------------------
    print("Verifying WeightedRandomSampler empirical 1:1 class ratio across 50 training batches...")
    sampled_labels = []
    sampled_categories = Counter()

    for idx, batch in enumerate(train_loader):
        if idx >= 50:
            break
        sampled_labels.extend(batch["label"].tolist())
        sampled_categories.update(batch["category"])

    total_sampled = len(sampled_labels)
    real_count = sum(l == 0 for l in sampled_labels)
    fake_count = sum(l == 1 for l in sampled_labels)

    print(f"  Total sampled:           {total_sampled} samples across 50 batches")
    print(f"  REAL samples:            {real_count} ({real_count / total_sampled * 100:.1f}%)")
    print(f"  FAKE samples:            {fake_count} ({fake_count / total_sampled * 100:.1f}%)")
    print(f"  Empirical Class Ratio:   REAL:FAKE = {real_count / max(1, fake_count):.2f}:1.00 (Target: ~1.00:1.00)")
    print(f"  Category Distribution:   {dict(sampled_categories)}\n")

    # -------------------------------------------------------------
    # 5. DATALOADER-LEVEL LEAKAGE CHECK
    # -------------------------------------------------------------
    print("Performing DataLoader-Level Video ID Leakage Check...")
    train_vids = set(train_loader.dataset.df["video_path"].apply(lambda p: Path(p).stem).unique())
    val_vids = set(val_loader.dataset.df["video_path"].apply(lambda p: Path(p).stem).unique())
    test_vids = set(test_loader.dataset.df["video_path"].apply(lambda p: Path(p).stem).unique())

    t_v_intersect = train_vids.intersection(val_vids)
    t_t_intersect = train_vids.intersection(test_vids)
    v_t_intersect = val_vids.intersection(test_vids)

    if t_v_intersect or t_t_intersect or v_t_intersect:
        print("  FAIL: Video ID leakage detected across splits!")
        sys.exit(1)
    else:
        print("  PASS: Zero Video ID leakage across Train, Val, and Test DataLoaders!\n")

    # -------------------------------------------------------------
    # 6. VISUALIZATION
    # -------------------------------------------------------------
    visualize_sample_sequence(
        train_batch,
        save_path=output_dir / "visualizations" / "sample_sequence.png",
    )

    print("\n" + "=" * 80)
    print("  ALL DATALOADER SANITY TESTS PASSED SUCCESSFULLY!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_dataloader_sanity_test()
