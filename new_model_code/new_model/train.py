"""
Training & Evaluation Pipeline for Deepfake Detection Models.

Features:
- Full Baseline Training for 10 epochs with RGB + EfficientNet-B0 + GRU.
- Freeze EfficientNetB0 backbone + Trainable GRU & Classifier Head.
- Loss: BCEWithLogitsLoss (logits input).
- Optimizer: AdamW (lr=1e-4).
- Mixed Precision: CUDA AMP (autocast & GradScaler).
- WeightedRandomSampler for 1:1 training class balance.
- Natural distribution for validation & test loaders.
- Comprehensive metrics: Loss, Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix.
- Model Checkpoints: Best model by Validation F1-score & Final model.
- Metrics Export: Epoch-wise CSV and JSON exports.
- Safe Error Handling: Strict CUDA requirement & CUDA OOM protection.
"""

import os
import json
import random
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from new_model.dataloader import create_dataloaders
from new_model.models.rgb_gru import RGBEfficientNetGRU


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_metrics(y_true: list[int] | np.ndarray, y_probs: list[float] | np.ndarray, threshold: float = 0.5) -> dict:
    """
    Compute binary classification metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix.

    Args:
        y_true: Ground truth binary labels (0 or 1).
        y_probs: Predicted probabilities in range [0, 1].
        threshold: Decision threshold for positive class (default 0.5).

    Returns:
        Dict containing metric values.
    """
    y_true = np.array(y_true, dtype=int)
    y_probs = np.array(y_probs, dtype=float)
    y_pred = (y_probs >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    if len(np.unique(y_true)) > 1:
        try:
            auc = float(roc_auc_score(y_true, y_probs))
        except Exception:
            auc = 0.5
    else:
        auc = 0.5

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
    }


class EarlyStopping:
    """Early stopping handler based on validation metric improvement."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, current_score: float) -> bool:
        if self.best_score is None:
            self.best_score = current_score
            return True

        if self.mode == "max":
            improved = current_score > (self.best_score + self.min_delta)
        else:
            improved = current_score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = current_score
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False


def run_full_training(
    dataset_root: str | Path | None = None,
    csv_dir: str | Path | None = None,
    output_dir: str | Path = "new_model/output",
    epochs: int = 10,
    batch_size: int = 4,
    lr: float = 1e-4,
    seed: int = 42,
    num_workers: int = 2,
) -> dict:
    """
    Executes 10-epoch full baseline training of RGB + EfficientNet-B0 + GRU model.
    """
    set_seed(seed)
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Path Resolution for Kaggle GPU vs Local Environment
    KAGGLE_DATASET_ROOT = Path("/kaggle/input/datasets/xdxd003/ff-c23/FaceForensics++_C23")
    KAGGLE_CSV_DIR = Path("/kaggle/input/datasets/yuvrajboli/faceforensics-c23")

    if dataset_root is None:
        if KAGGLE_DATASET_ROOT.exists():
            dataset_root = KAGGLE_DATASET_ROOT
        elif os.environ.get("DATASET_ROOT"):
            dataset_root = Path(os.environ["DATASET_ROOT"])
        else:
            from new_model.config import DATASET_ROOT
            dataset_root = DATASET_ROOT

    if csv_dir is None:
        if KAGGLE_CSV_DIR.exists():
            csv_dir = KAGGLE_CSV_DIR
        elif os.environ.get("CSV_DIR"):
            csv_dir = Path(os.environ["CSV_DIR"])
        else:
            csv_dir = output_dir

    print("=" * 80)
    print("  FULL BASELINE TRAINING: RGB + EFFICIENTNET-B0 + GRU")
    print("=" * 80 + "\n")

    # Strict GPU & CUDA Check (Req #12)
    cuda_available = torch.cuda.is_available()
    if not cuda_available:
        print("[ERROR] CUDA IS NOT AVAILABLE!")
        print("        Baseline training requires a GPU (Tesla T4 / CUDA GPU).")
        print("        Stopping execution safely to prevent accidental/slow CPU execution.\n")
        raise RuntimeError("CUDA unavailable: Baseline training requires CUDA GPU environment (e.g., Kaggle Tesla T4).")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[PASS] CUDA GPU Confirmed: {gpu_name} ({vram_gb:.2f} GB VRAM)")
    print(f"       Dataset Root:     {dataset_root}")
    print(f"       CSV Directory:    {csv_dir}")

    # Create DataLoaders & Print Sequence Counts (Req #13, #14)
    print("\n[STEP 1/3] Initializing DataLoaders with WeightedRandomSampler...")
    train_loader, val_loader, test_loader = create_dataloaders(
        output_dir=csv_dir,
        train_csv_name="train_sequences_relative.csv",
        val_csv_name="val_sequences_relative.csv",
        test_csv_name="test_sequences_relative.csv",
        batch_size=batch_size,
        num_workers=num_workers if cuda_available else 0,
        pin_memory=cuda_available,
        seed=seed,
        dataset_root=dataset_root,
    )

    train_seq_count = len(train_loader.dataset)
    val_seq_count = len(val_loader.dataset)
    test_seq_count = len(test_loader.dataset)

    print(f"  [DATASET CHECKS PASSED]")
    print(f"    Train Sequences:      {train_seq_count:,}")
    print(f"    Validation Sequences: {val_seq_count:,}")
    print(f"    Test Sequences:       {test_seq_count:,}")
    print(f"    Total Sequences:      {train_seq_count + val_seq_count + test_seq_count:,}\n")

    # Instantiate Model, Loss, Optimizer, Mixed Precision Scaler
    print("[STEP 2/3] Setting up Model & Hyperparameters...")
    model = RGBEfficientNetGRU(freeze_backbone=True).to(device)
    param_counts = model.get_parameter_counts()
    print(f"    Total Parameters:     {param_counts['total_params']:,}")
    print(f"    Trainable Parameters: {param_counts['trainable_params']:,}")
    print(f"    Frozen Parameters:    {param_counts['frozen_params']:,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
    )
    scaler = torch.amp.GradScaler('cuda')

    print(f"    Optimizer:            AdamW (lr={lr})")
    print(f"    Loss Function:        BCEWithLogitsLoss")
    print(f"    Mixed Precision:      CUDA AMP (autocast & GradScaler)")
    print(f"    Batch Size:           {batch_size}")
    print(f"    Target Epochs:        {epochs}\n")

    print("[STEP 3/3] Starting 10-Epoch Baseline Training Loop...\n")

    best_val_f1 = -1.0
    best_epoch = 0
    history = []
    best_checkpoint_path = checkpoint_dir / "best_model.pt"
    final_checkpoint_path = checkpoint_dir / "final_model.pt"

    for epoch in range(1, epochs + 1):
        t_epoch_start = time.perf_counter()

        # ----------------------------------------------------
        # TRAINING PHASE
        # ----------------------------------------------------
        model.train()
        train_loss_sum = 0.0
        train_batch_count = 0

        try:
            for batch_idx, batch in enumerate(train_loader):
                frames = batch["frames"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True).float().unsqueeze(1)

                optimizer.zero_grad()
                with torch.amp.autocast('cuda'):
                    logits = model(frames, return_logits=True)
                    loss = criterion(logits, labels)

                if torch.isnan(loss) or torch.isinf(loss):
                    raise RuntimeError(f"Non-finite loss detected at epoch {epoch}, batch {batch_idx}: {loss.item()}")

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss_sum += loss.item()
                train_batch_count += 1
        except torch.cuda.OutOfMemoryError as oom_e:
            print(f"\n[CRITICAL ERROR] CUDA Out of Memory during epoch {epoch}, batch {batch_idx}!")
            print(f"  Allocated VRAM: {torch.cuda.memory_allocated(device) / (1024**2):.2f} MB")
            print(f"  Reserved VRAM:  {torch.cuda.memory_reserved(device) / (1024**2):.2f} MB")
            raise oom_e
        except Exception as e:
            print(f"\n[CRITICAL ERROR] Training loop failed at epoch {epoch}: {e}")
            raise e

        avg_train_loss = train_loss_sum / max(1, train_batch_count)

        # ----------------------------------------------------
        # VALIDATION PHASE
        # ----------------------------------------------------
        model.eval()
        val_loss_sum = 0.0
        val_batch_count = 0
        val_targets = []
        val_probs = []

        with torch.no_grad():
            for batch in val_loader:
                frames = batch["frames"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True).float().unsqueeze(1)

                with torch.amp.autocast('cuda'):
                    logits = model(frames, return_logits=True)
                    loss = criterion(logits, labels)
                    probs = torch.sigmoid(logits)

                val_loss_sum += loss.item()
                val_batch_count += 1

                val_targets.extend(labels.squeeze(1).cpu().numpy().tolist())
                val_probs.extend(probs.squeeze(1).cpu().numpy().tolist())

        avg_val_loss = val_loss_sum / max(1, val_batch_count)
        val_metrics = compute_metrics(val_targets, val_probs)

        t_epoch_end = time.perf_counter()
        epoch_time_sec = t_epoch_end - t_epoch_start

        # Save Best Checkpoint (Req #4)
        is_best = val_metrics["f1"] > best_val_f1
        if is_best:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": best_val_f1,
                    "val_metrics": val_metrics,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                },
                best_checkpoint_path,
            )

        # Record metrics history
        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "epoch_time_sec": round(epoch_time_sec, 2),
            "is_best": is_best,
        }
        history.append(epoch_record)

        # Print progress (Req #7)
        best_tag = " [BEST SAVED]" if is_best else ""
        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({epoch_time_sec:.1f}s){best_tag}\n"
            f"  Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}\n"
            f"  Val Acc:    {val_metrics['accuracy']:.4f} | Prec: {val_metrics['precision']:.4f} | "
            f"Rec: {val_metrics['recall']:.4f} | F1: {val_metrics['f1']:.4f} | AUC: {val_metrics['roc_auc']:.4f}\n"
        )

    # Save Final Checkpoint (Req #5)
    torch.save(
        {
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "final_val_f1": val_metrics["f1"],
            "val_metrics": val_metrics,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
        },
        final_checkpoint_path,
    )

    # Save Epoch Metrics to JSON and CSV (Req #6)
    metrics_json_path = output_dir / "training_metrics.json"
    metrics_csv_path = output_dir / "training_metrics.csv"

    with open(metrics_json_path, "w") as f:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_val_f1": best_val_f1,
                "epochs": history,
            },
            f,
            indent=2,
        )

    df_metrics = pd.DataFrame(history)
    df_metrics.to_csv(metrics_csv_path, index=False)

    print("=" * 80)
    print("  BASELINE TRAINING COMPLETE")
    print(f"    Best Epoch:            {best_epoch}")
    print(f"    Best Validation F1:    {best_val_f1:.4f}")
    print(f"    Best Checkpoint:       {best_checkpoint_path}")
    print(f"    Final Checkpoint:      {final_checkpoint_path}")
    print(f"    Metrics JSON Saved:    {metrics_json_path}")
    print(f"    Metrics CSV Saved:     {metrics_csv_path}")
    print("=" * 80 + "\n")

    return {
        "status": "COMPLETED",
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "best_checkpoint": str(best_checkpoint_path),
        "final_checkpoint": str(final_checkpoint_path),
        "history": history,
    }


def run_training_smoke_test(
    output_dir: str | Path = "new_model/output",
    seed: int = 42,
) -> dict:
    """Executes a pre-flight Training Smoke Test on 2 training batches and 2 validation batches."""
    set_seed(seed)
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, _ = create_dataloaders(
        output_dir=output_dir,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )

    model = RGBEfficientNetGRU(freeze_backbone=True).to(device)
    param_counts = model.get_parameter_counts()

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    initial_param_val = trainable_params[0].clone().detach()

    model.train()
    train_losses = []

    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= 2:
            break

        frames = batch["frames"].to(device)
        labels = batch["label"].to(device).float().unsqueeze(1)

        optimizer.zero_grad()
        logits = model(frames, return_logits=True)
        loss = criterion(logits, labels)

        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"Non-finite loss detected during smoke test: {loss.item()}")

        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    updated_param_val = trainable_params[0].clone().detach()
    param_changed = not torch.equal(initial_param_val, updated_param_val)

    if not param_changed:
        raise RuntimeError("Optimizer step failed: Trainable parameters did NOT change!")

    avg_train_loss = float(np.mean(train_losses))

    model.eval()
    val_losses = []
    val_targets = []
    val_probs = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if batch_idx >= 2:
                break

            frames = batch["frames"].to(device)
            labels = batch["label"].to(device).float().unsqueeze(1)

            logits = model(frames, return_logits=True)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)

            val_losses.append(loss.item())
            val_targets.extend(labels.squeeze(1).cpu().numpy().tolist())
            val_probs.extend(probs.squeeze(1).cpu().numpy().tolist())

    avg_val_loss = float(np.mean(val_losses))
    val_metrics = compute_metrics(val_targets, val_probs)

    checkpoint_path = checkpoint_dir / "smoke_test_best_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_metrics": val_metrics,
        },
        checkpoint_path,
    )

    checkpoint_saved = checkpoint_path.exists() and checkpoint_path.stat().st_size > 0

    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "batch_size": 2,
        "total_parameters": param_counts["total_params"],
        "trainable_parameters": param_counts["trainable_params"],
        "frozen_parameters": param_counts["frozen_params"],
        "train_loss": round(avg_train_loss, 4),
        "val_loss": round(avg_val_loss, 4),
        "backward_pass_succeeded": True,
        "optimizer_updated_parameters": param_changed,
        "checkpoint_saved": checkpoint_saved,
        "checkpoint_path": str(checkpoint_path),
        "val_metrics": val_metrics,
    }


if __name__ == "__main__":
    import sys

    if "--smoke-test" in sys.argv:
        print("=" * 80)
        print("  RUNNING TRAINING SMOKE TEST (PRE-FLIGHT VERIFICATION)")
        print("=" * 80 + "\n")
        results = run_training_smoke_test()
        print(json.dumps(results, indent=2))
    else:
        if not torch.cuda.is_available():
            print("=" * 80)
            print("  PRE-TRAINING ENVIRONMENT CHECK")
            print("=" * 80)
            print("CUDA Available:  False")
            print("Target Device:   CPU")
            print("\n[NOTICE] Full 10-epoch baseline training requires a CUDA GPU (e.g., Kaggle Tesla T4).")
            print("         Stopping execution safely on local CPU to prevent unauthorized/slow training.")
            print("         Run `python copy_new_model_code.py` to package clean source for Kaggle GPU execution.\n")
        else:
            run_full_training()
