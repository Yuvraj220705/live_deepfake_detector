"""
Deepfake Sequence PyTorch Dataset.

Loads 20-frame RGB face crop sequences from video files using metadata index CSVs.
Performs face detection with fallback cropping, ImageNet normalization, and strict validation.
"""

import os
import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset

from new_model.config import (
    TARGET_FPS,
    SEQUENCE_LENGTH,
    IMAGE_SIZE,
    FACE_CROP_PADDING,
    DATASET_ROOT,
)
from new_model.face_detector import FaceDetector


class DeepfakeSequenceDataset(Dataset):
    """
    PyTorch Dataset for FaceForensics++ video sequences.

    Reads sequence metadata from CSV and dynamically extracts 20 chronological RGB face crops.
    """

    def __init__(
        self,
        csv_path: str | Path,
        transform=None,
        target_size: int = IMAGE_SIZE,
        target_fps: float = TARGET_FPS,
        seq_length: int = SEQUENCE_LENGTH,
        dataset_root: str | Path | None = None,
    ):
        """
        Args:
            csv_path: Path to sequence index CSV file (train, val, or test).
            transform: Optional torchvision/custom transforms to apply.
            target_size: Square face crop dimension (default 224).
            target_fps: Frame sampling rate (default 5 FPS).
            seq_length: Required frames per sequence (default 20).
            dataset_root: Configurable root directory for dataset-relative video paths.
        """
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Sequence CSV not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        required_cols = {"video_path", "start_sample", "end_sample", "label", "category", "split"}
        if not required_cols.issubset(self.df.columns):
            raise ValueError(f"CSV missing required columns. Required: {required_cols}")

        self.transform = transform
        self.target_size = target_size
        self.target_fps = target_fps
        self.seq_length = seq_length
        self.dataset_root = Path(dataset_root) if dataset_root is not None else DATASET_ROOT

        # Thread-local detector (instantiated on demand to be worker-safe)
        self.detector = None

        # Cache labels for quick access (e.g., sampler weight calculation)
        self.labels = self.df["label"].tolist()
        self.categories = self.df["category"].tolist()

        # ImageNet normalization parameters
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __len__(self) -> int:
        return len(self.df)

    def _get_detector(self) -> FaceDetector:
        if self.detector is None:
            self.detector = FaceDetector(crop_padding=FACE_CROP_PADDING)
        return self.detector

    def _center_crop_fallback(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Fallback center crop if face detector finds no face."""
        h, w = frame_bgr.shape[:2]
        crop_size = min(h, w)
        y1 = (h - crop_size) // 2
        x1 = (w - crop_size) // 2
        crop_bgr = frame_bgr[y1 : y1 + crop_size, x1 : x1 + crop_size]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        return cv2.resize(crop_rgb, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)

    def _extract_sequence_frames(self, video_path: str, start_sample: int) -> list[np.ndarray]:
        """Reads 20 chronological face crops from video_path starting at start_sample."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            cap.release()
            raise RuntimeError(f"Invalid video FPS ({fps}) for video: {video_path}")

        sample_interval = max(1, round(fps / self.target_fps))
        first_frame_idx = start_sample * sample_interval

        # Seek directly to initial sample frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame_idx)

        detector = self._get_detector()
        face_crops = []
        last_valid_bbox = None

        for k in range(self.seq_length):
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                break

            # Re-detect face every 4 frames or if no valid bbox cached
            if k % 4 == 0 or last_valid_bbox is None:
                faces = detector.detect_faces(frame)
                largest = detector.select_largest_face(faces)
                if largest is not None:
                    last_valid_bbox = largest

            if last_valid_bbox is not None:
                crop_rgb = detector.crop_face(frame, last_valid_bbox, self.target_size)
            else:
                crop_rgb = self._center_crop_fallback(frame)

            face_crops.append(crop_rgb)

            # Skip intermediate frames to reach next target sample
            if k < self.seq_length - 1:
                for _ in range(sample_interval - 1):
                    if not cap.grab():
                        break

        cap.release()

        # Check if we got all required frames
        if len(face_crops) < self.seq_length:
            raise RuntimeError(
                f"Video {video_path} yielded only {len(face_crops)}/{self.seq_length} frames "
                f"for start_sample={start_sample}"
            )

        return face_crops

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        raw_path_str = str(row["video_path"])
        start_sample = int(row["start_sample"])
        label_val = int(row["label"])
        category = str(row["category"])

        # Resolve relative vs absolute video path against dataset_root
        p = Path(raw_path_str)
        if p.is_absolute() and p.exists():
            resolved_video_path = str(p)
        elif self.dataset_root is not None:
            resolved_video_path = str(Path(self.dataset_root) / p)
        else:
            resolved_video_path = raw_path_str

        # Extract video_id (basename without extension)
        video_id = Path(raw_path_str).stem

        # Extract 20 RGB uint8 crops
        try:
            raw_crops = self._extract_sequence_frames(resolved_video_path, start_sample)
        except Exception as e:
            raise RuntimeError(f"Error loading sequence at index {idx} ({resolved_video_path}): {e}") from e

        # Preprocess each frame: uint8 -> float32 -> [0, 1] -> ImageNet norm -> (C, H, W)
        processed_frames = []
        for crop_rgb in raw_crops:
            # Check crop shape
            if crop_rgb.shape != (self.target_size, self.target_size, 3):
                raise ValueError(f"Invalid crop shape {crop_rgb.shape}, expected ({self.target_size}, {self.target_size}, 3)")

            crop_float = crop_rgb.astype(np.float32) / 255.0
            norm_crop = (crop_float - self.mean) / self.std
            # Transpose (H, W, C) -> (C, H, W)
            chw_crop = np.transpose(norm_crop, (2, 0, 1))
            processed_frames.append(chw_crop)

        # Stack into sequence tensor: (T, C, H, W) -> (20, 3, 224, 224)
        sequence_tensor = torch.tensor(np.array(processed_frames), dtype=torch.float32)

        # Custom transform if provided
        if self.transform is not None:
            sequence_tensor = self.transform(sequence_tensor)

        # RIGOROUS VALIDATION CHECKS
        if sequence_tensor.shape != (self.seq_length, 3, self.target_size, self.target_size):
            raise ValueError(f"Invalid sequence tensor shape: {sequence_tensor.shape}, expected ({self.seq_length}, 3, {self.target_size}, {self.target_size})")

        if torch.isnan(sequence_tensor).any():
            raise ValueError(f"NaN values detected in sequence tensor for video {video_path}")

        if torch.isinf(sequence_tensor).any():
            raise ValueError(f"Inf values detected in sequence tensor for video {video_path}")

        if label_val not in (0, 1):
            raise ValueError(f"Invalid label {label_val} for video {video_path}. Must be 0 or 1.")

        label_tensor = torch.tensor(label_val, dtype=torch.long)

        return {
            "frames": sequence_tensor,
            "label": label_tensor,
            "category": category,
            "video_id": video_id,
        }
