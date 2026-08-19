"""
Training & Evaluation Pipeline for Deepfake Detection Models.

Features:
- Stage 1: Frozen EfficientNetB0 backbone + Trainable GRU & Classifier Head.
- Loss: BCEWithLogitsLoss (logits input).
- Optimizer: AdamW (lr=1e-4).
- WeightedRandomSampler for 1:1 training class balance.
- Natural distribution for validation & test loaders (validation used for model selection).
- Comprehensive metrics: Loss, Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix.
- Callbacks: Early Stopping, ReduceLROnPlateau scheduler.
- Training Smoke Test runner for pre-flight verification before full training runs.
"""

import json
import random
import time
import torch
import torch.nn as nn
import numpy as np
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

    # Zero-division safe precision, recall, f1
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # ROC-AUC requires at least two classes present in y_true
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


def run_training_smoke_test(
    output_dir: str | Path = "new_model/output",
    seed: int = 42,
) -> dict:
    """
    Executes a pre-flight Training Smoke Test on 2 training batches and 2 validation batches.

    Verifies:
    1. Forward pass with BCEWithLogitsLoss.
    2. Finite loss computation.
    3. Backward pass execution.
    4. Parameter update verification (weights changed after optimizer.step()).
    5. Validation evaluation and metrics computation.
    6. Model checkpoint saving.

    Returns:
        Dict summarizing smoke test verification metrics.
    """
    set_seed(seed)
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. DataLoaders
    train_loader, val_loader, _ = create_dataloaders(
        output_dir=output_dir,
        batch_size=2,
        num_workers=0,
        pin_memory=False,
    )

    # 2. Model, Loss, Optimizer
    model = RGBEfficientNetGRU(freeze_backbone=True).to(device)
    param_counts = model.get_parameter_counts()

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
    )

    # Record initial weight value of first trainable parameter (e.g. GRU weight)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    initial_param_val = trainable_params[0].clone().detach()

    # 3. Training Step (2 Batches)
    model.train()
    train_losses = []

    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= 2:
            break

        frames = batch["frames"].to(device)
        labels = batch["label"].to(device).float().unsqueeze(1)  # (B, 1)

        optimizer.zero_grad()
        logits = model(frames, return_logits=True)
        loss = criterion(logits, labels)

        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"Non-finite loss detected during smoke test: {loss.item()}")

        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

    # Verify parameter update
    updated_param_val = trainable_params[0].clone().detach()
    param_changed = not torch.equal(initial_param_val, updated_param_val)

    if not param_changed:
        raise RuntimeError("Optimizer step failed: Trainable parameters did NOT change!")

    avg_train_loss = float(np.mean(train_losses))

    # 4. Validation Step (2 Batches)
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

    # 5. Checkpoint Saving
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
    print("=" * 80)
    print("  RUNNING TRAINING SMOKE TEST (M5 PRE-FLIGHT VERIFICATION)")
    print("=" * 80 + "\n")

    results = run_training_smoke_test()

    print(json.dumps(results, indent=2))

    print("\n" + "=" * 80)
    print("  TRAINING SMOKE TEST COMPLETE — READY FOR USER REVIEW")
    print("=" * 80 + "\n")
