"""
GPU Pre-flight Test for RGB + EfficientNet-B0 + GRU Baseline.

Designed for seamless execution on local machine and Kaggle GPU Notebooks.
Kaggle Dataset Path: /kaggle/input/datasets/xdxd003/ff-c23/FaceForensics++_C23
Kaggle CSV Path:     /kaggle/input/datasets/yuvrajboli/faceforensics-c23/

Runs 1 forward pass, backward pass, and optimizer step using:
- Real DataLoader batch (batch_size=4, 20 frames per sequence)
- Mixed-Precision Automatic Mixed Precision (AMP)
- Measures exact GPU VRAM allocation & step execution timing.
"""

import os
import time
import torch
import torch.nn as nn
from pathlib import Path

# Configure paths for Kaggle if present
KAGGLE_DATASET_ROOT = Path("/kaggle/input/datasets/xdxd003/ff-c23/FaceForensics++_C23")
KAGGLE_CSV_DIR = Path("/kaggle/input/datasets/yuvrajboli/faceforensics-c23")

# Auto-detect dataset root
if "DATASET_ROOT" not in os.environ:
    if KAGGLE_DATASET_ROOT.exists():
        os.environ["DATASET_ROOT"] = str(KAGGLE_DATASET_ROOT)

from new_model.dataloader import create_dataloaders
from new_model.models.rgb_gru import RGBEfficientNetGRU
from new_model.config import OUTPUT_DIR, DATASET_ROOT


def run_preflight_test():
    print("=" * 80)
    print("  GPU PRE-FLIGHT SINGLE-STEP EXECUTION TEST (KAGGLE / GPU READY)")
    print("=" * 80 + "\n")

    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")

    print(f"CUDA Available:     {cuda_available}")
    print(f"Target Device:      {device}")
    print(f"Configured DATASET_ROOT: {DATASET_ROOT}")

    if cuda_available:
        print(f"GPU Model:          {torch.cuda.get_device_name(0)}")
        print(f"Available VRAM:     {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    else:
        print("Note: Running on CPU (Local machine).")
        print("      Copy this script to Kaggle GPU Notebook where torch.cuda.is_available() is True.\n")

    # Determine CSV directory (Kaggle dataset vs Local OUTPUT_DIR)
    csv_dir = OUTPUT_DIR
    if KAGGLE_CSV_DIR.exists():
        csv_dir = KAGGLE_CSV_DIR
    elif os.environ.get("CSV_DIR"):
        csv_dir = Path(os.environ.get("CSV_DIR"))

    print(f"Using CSV Directory: {csv_dir}")

    # 1. Initialize DataLoader with batch_size=4
    print("\nLoading 1 batch from train dataset (batch_size=4)...")
    train_loader, _, _ = create_dataloaders(
        output_dir=csv_dir,
        train_csv_name="train_sequences_relative.csv",
        val_csv_name="val_sequences_relative.csv",
        test_csv_name="test_sequences_relative.csv",
        batch_size=4,
        num_workers=2 if cuda_available else 0,
        pin_memory=cuda_available,
        dataset_root=DATASET_ROOT,
    )

    t_data_start = time.perf_counter()
    batch = next(iter(train_loader))
    t_data_end = time.perf_counter()
    data_load_time = t_data_end - t_data_start

    frames = batch["frames"].to(device)                           # Shape: (4, 20, 3, 224, 224)
    labels = batch["label"].to(device).float().unsqueeze(1)        # Shape: (4, 1)

    print(f"Batch Fetched Successfully in {data_load_time:.3f}s:")
    print(f"  Frames Tensor Shape: {frames.shape} (Dtype: {frames.dtype})")
    print(f"  Labels Tensor Shape: {labels.shape} (Dtype: {labels.dtype})\n")

    # 2. Instantiate Model & Move to Device
    print("Instantiating RGB + EfficientNet-B0 + GRU Model...")
    model = RGBEfficientNetGRU(freeze_backbone=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
    )

    param_info = model.get_parameter_counts()
    trainable_pct = (param_info['trainable_params'] / param_info['total_params']) * 100
    print(f"  Total Parameters:     {param_info['total_params']:,}")
    print(f"  Trainable Parameters: {param_info['trainable_params']:,} ({trainable_pct:.2f}%)\n")

    # 3. Mixed-Precision Forward / Backward / Optimizer Step
    print("Executing 1 Forward + Loss + Backward + Optimizer Step with Mixed-Precision (AMP)...")

    if cuda_available:
        torch.cuda.reset_peak_memory_stats()
        scaler = torch.amp.GradScaler('cuda')

        optimizer.zero_grad()

        # Measure GPU timing precisely with CUDA events
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        with torch.amp.autocast('cuda'):
            logits = model(frames, return_logits=True)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        end_event.record()

        torch.cuda.synchronize()
        step_execution_time_ms = start_event.elapsed_time(end_event)
        step_execution_time_sec = step_execution_time_ms / 1000.0

        peak_allocated_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        print("\n" + "=" * 80)
        print("KAGGLE GPU PRE-FLIGHT TEST RESULTS (CUDA GPU):")
        print(f"  Single Step Status:            SUCCESS [PASS]")
        print(f"  BCE Loss Value:                {loss.item():.4f}")
        print(f"  Step Execution Time:           {step_execution_time_sec:.4f} seconds ({step_execution_time_ms:.1f} ms)")
        print(f"  Peak Allocated GPU VRAM:       {peak_allocated_mb:.2f} MB")
        print(f"  Peak Reserved GPU VRAM:        {peak_reserved_mb:.2f} MB")
        print("=" * 80)

    else:
        # CPU Fallback
        t_step_start = time.perf_counter()

        optimizer.zero_grad()
        with torch.amp.autocast('cpu'):
            logits = model(frames, return_logits=True)
            loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        t_step_end = time.perf_counter()
        step_execution_time = t_step_end - t_step_start

        import psutil
        process = psutil.Process()
        ram_usage_mb = process.memory_info().rss / (1024 ** 2)

        print("\n" + "=" * 80)
        print("PRE-FLIGHT TEST RESULTS (CPU FALLBACK):")
        print(f"  Single Step Status:            SUCCESS [PASS]")
        print(f"  BCE Loss Value:                {loss.item():.4f}")
        print(f"  Step Execution Time:           {step_execution_time:.3f} seconds")
        print(f"  Process RAM Usage:             {ram_usage_mb:.2f} MB")
        print("=" * 80)


if __name__ == "__main__":
    run_preflight_test()
