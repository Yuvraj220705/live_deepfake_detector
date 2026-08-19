"""
PyTorch DataLoaders for Deepfake Detector.

Provides train, validation, and test DataLoaders with a weighted random sampler for 1:1 training class balance.
Validation and test loaders remain naturally distributed.
"""

import os
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, WeightedRandomSampler

from new_model.dataset import DeepfakeSequenceDataset


def get_balanced_sampler(dataset: DeepfakeSequenceDataset, seed: int = 42) -> WeightedRandomSampler:
    """
    Creates a WeightedRandomSampler for 1:1 balance between REAL (0) and FAKE (1) classes.

    Args:
        dataset: The training DeepfakeSequenceDataset instance.
        seed: Random seed for generator.

    Returns:
        WeightedRandomSampler configured for equal binary class sampling.
    """
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels)

    if len(class_counts) < 2 or min(class_counts) == 0:
        raise ValueError(f"Dataset must contain both REAL and FAKE samples. Found counts: {class_counts}")

    # Compute weights inversely proportional to class frequencies
    class_weights = 1.0 / class_counts.astype(np.float32)
    sample_weights = class_weights[labels]

    # Convert to DoubleTensor for PyTorch sampler precision
    sample_weights_tensor = torch.from_numpy(sample_weights).double()

    generator = torch.Generator()
    generator.manual_seed(seed)

    sampler = WeightedRandomSampler(
        weights=sample_weights_tensor,
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator,
    )

    return sampler


def create_dataloaders(
    output_dir: str | Path = "new_model/output",
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = True,
    seed: int = 42,
    train_csv_name: str | None = None,
    val_csv_name: str | None = None,
    test_csv_name: str | None = None,
    dataset_root: str | Path | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test DataLoaders.

    Args:
        output_dir: Directory containing train_sequences.csv, val_sequences.csv, test_sequences.csv.
        batch_size: Number of sequences per batch.
        num_workers: Number of worker processes for loading (Windows safe default is 0).
        pin_memory: Whether to pin memory for fast GPU transfer.
        seed: Random seed.
        train_csv_name: Name of train CSV (defaults to relative CSV if present).
        val_csv_name: Name of val CSV (defaults to relative CSV if present).
        test_csv_name: Name of test CSV (defaults to relative CSV if present).
        dataset_root: Optional dataset root path override.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    output_dir = Path(output_dir)

    # Determine default CSV names (prefer relative CSVs if present)
    if train_csv_name is None:
        train_csv_name = "train_sequences_relative.csv" if (output_dir / "train_sequences_relative.csv").exists() else "train_sequences.csv"
    if val_csv_name is None:
        val_csv_name = "val_sequences_relative.csv" if (output_dir / "val_sequences_relative.csv").exists() else "val_sequences.csv"
    if test_csv_name is None:
        test_csv_name = "test_sequences_relative.csv" if (output_dir / "test_sequences_relative.csv").exists() else "test_sequences.csv"

    train_csv = output_dir / train_csv_name
    val_csv = output_dir / val_csv_name
    test_csv = output_dir / test_csv_name

    for path in (train_csv, val_csv, test_csv):
        if not path.exists():
            raise FileNotFoundError(f"Required index CSV missing: {path}")

    # Initialize Datasets
    train_dataset = DeepfakeSequenceDataset(train_csv, dataset_root=dataset_root)
    val_dataset = DeepfakeSequenceDataset(val_csv, dataset_root=dataset_root)
    test_dataset = DeepfakeSequenceDataset(test_csv, dataset_root=dataset_root)

    # Build balanced sampler for training
    train_sampler = get_balanced_sampler(train_dataset, seed=seed)

    # Train DataLoader (uses sampler, shuffle must be False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    # Validation DataLoader (naturally distributed, no sampler)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    # Test DataLoader (naturally distributed, no sampler)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader
