"""
Sequence Builder.

Constructs sequences of face-cropped frames from sampled video frames.
Applies the valid-sequence rule (MIN_VALID_FACE_RATIO) and records
rejection reasons.

Does NOT save massive .npy files — instead produces a lightweight
sequence index for later dynamic loading.

Usage:
    from new_model.sequence_builder import SequenceBuilder
    builder = SequenceBuilder()
    result = builder.build_sequences_from_video("video.mp4", label=0, split="train")
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass, field

from new_model.config import (
    IMAGE_SIZE,
    MIN_VALID_FACE_RATIO,
    SEQUENCE_LENGTH,
    SEQUENCE_STRIDE,
    TARGET_FPS,
)
from new_model.face_detector import FaceDetector
from new_model.video_sampler import sample_frames_from_video


@dataclass
class SequenceResult:
    """Result of processing a single sequence."""
    sequence_id: str
    video_path: str
    start_sample: int
    end_sample: int
    label: int
    split: str
    is_valid: bool
    total_frames: int
    face_detected_frames: int
    face_ratio: float
    rejection_reason: str = ""
    # The actual frame data — only populated during testing
    frames: np.ndarray | None = None


@dataclass
class VideoProcessingResult:
    """Result of processing an entire video."""
    video_path: str
    total_original_frames: int
    total_sampled_frames: int
    total_face_detected: int
    valid_sequences: list[SequenceResult] = field(default_factory=list)
    rejected_sequences: list[SequenceResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class SequenceBuilder:
    """
    Builds sequences of face-cropped frames from video files.

    Each sequence contains SEQUENCE_LENGTH sampled frames.
    Sequences are extracted with SEQUENCE_STRIDE overlap.
    """

    def __init__(
        self,
        sequence_length: int = SEQUENCE_LENGTH,
        sequence_stride: int = SEQUENCE_STRIDE,
        target_fps: float = TARGET_FPS,
        image_size: int = IMAGE_SIZE,
        min_valid_face_ratio: float = MIN_VALID_FACE_RATIO,
        detector: FaceDetector | None = None,
    ):
        self.sequence_length = sequence_length
        self.sequence_stride = sequence_stride
        self.target_fps = target_fps
        self.image_size = image_size
        self.min_valid_face_ratio = min_valid_face_ratio
        self.min_valid_faces = int(np.ceil(sequence_length * min_valid_face_ratio))
        self.detector = detector or FaceDetector()
        self._seq_counter = 0

    def _next_seq_id(self) -> str:
        """Generate a unique sequence ID."""
        self._seq_counter += 1
        return f"{self._seq_counter:06d}"

    def build_sequences_from_video(
        self,
        video_path: str | Path,
        label: int,
        split: str,
        keep_frames: bool = False,
    ) -> VideoProcessingResult:
        """
        Process a single video: sample frames, detect faces, build sequences.

        Args:
            video_path: Path to the video file.
            label: 0=real, 1=fake.
            split: "train", "val", or "test".
            keep_frames: If True, store the actual numpy arrays in the result
                        (for testing/visualization only — NOT for full dataset processing).

        Returns:
            VideoProcessingResult with valid and rejected sequences.
        """
        video_path = Path(video_path)
        result = VideoProcessingResult(
            video_path=str(video_path),
            total_original_frames=0,
            total_sampled_frames=0,
            total_face_detected=0,
        )

        # Step 1: Sample frames from video
        try:
            sampled = sample_frames_from_video(video_path, self.target_fps)
        except ValueError as e:
            result.errors.append(str(e))
            return result

        result.total_sampled_frames = len(sampled)

        if len(sampled) == 0:
            result.errors.append(f"No frames sampled from {video_path}")
            return result

        # Get total original frame count from the last sampled frame index
        result.total_original_frames = sampled[-1][0] + 1 if sampled else 0

        # Step 2: Detect faces in all sampled frames
        face_crops: list[np.ndarray | None] = []
        face_detected_flags: list[bool] = []

        for _, frame_bgr in sampled:
            crop, detected = self.detector.detect_and_crop(frame_bgr, self.image_size)
            face_crops.append(crop)
            face_detected_flags.append(detected)
            if detected:
                result.total_face_detected += 1

        # Step 3: Build sequences with stride
        num_sampled = len(sampled)
        start_idx = 0

        while start_idx + self.sequence_length <= num_sampled:
            end_idx = start_idx + self.sequence_length

            # Extract this sequence's face crops and detection flags
            seq_crops = face_crops[start_idx:end_idx]
            seq_flags = face_detected_flags[start_idx:end_idx]

            face_count = sum(seq_flags)
            face_ratio = face_count / self.sequence_length

            seq_id = self._next_seq_id()

            seq_result = SequenceResult(
                sequence_id=seq_id,
                video_path=str(video_path),
                start_sample=start_idx,
                end_sample=end_idx - 1,
                label=label,
                split=split,
                is_valid=face_ratio >= self.min_valid_face_ratio,
                total_frames=self.sequence_length,
                face_detected_frames=face_count,
                face_ratio=round(face_ratio, 4),
            )

            if seq_result.is_valid:
                if keep_frames:
                    # Build the frame array, using a black frame for missing faces
                    frames = []
                    for crop, detected in zip(seq_crops, seq_flags):
                        if detected and crop is not None:
                            frames.append(crop)
                        else:
                            # Black placeholder for missing face
                            frames.append(np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8))
                    seq_result.frames = np.stack(frames, axis=0)
                result.valid_sequences.append(seq_result)
            else:
                seq_result.rejection_reason = (
                    f"Insufficient face detections: {face_count}/{self.sequence_length} "
                    f"(ratio={face_ratio:.2f}, required>={self.min_valid_face_ratio})"
                )
                result.rejected_sequences.append(seq_result)

            start_idx += self.sequence_stride

        return result

    def reset_counter(self) -> None:
        """Reset the sequence ID counter."""
        self._seq_counter = 0
