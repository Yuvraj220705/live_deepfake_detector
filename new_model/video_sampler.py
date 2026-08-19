"""
Video Frame Sampler.

Reads a video file sequentially and samples frames at a target FPS,
preserving chronological ordering. Does NOT load the entire video into
memory — frames are yielded one at a time.

Usage:
    from new_model.video_sampler import sample_frames_from_video
    for idx, frame in sample_frames_from_video("video.mp4", target_fps=5):
        process(frame)
"""

import cv2
import numpy as np
from pathlib import Path

from new_model.config import TARGET_FPS


def sample_frames_from_video(
    video_path: str | Path,
    target_fps: float = TARGET_FPS,
    max_width: int | None = 320,
) -> list[tuple[int, np.ndarray]]:
    """
    Sample frames from a video at approximately `target_fps`.

    Reads the video sequentially and picks frames at regular intervals
    determined by the ratio of original FPS to target FPS.

    Args:
        video_path: Path to the video file.
        target_fps: Desired sampling rate in frames per second.
        max_width: Optional maximum frame width for lightweight memory sampling.

    Returns:
        List of (original_frame_index, frame_bgr) tuples in chronological order.

    Raises:
        ValueError: If the video cannot be opened.
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    if original_fps <= 0:
        cap.release()
        raise ValueError(f"Invalid FPS ({original_fps}) for video: {video_path}")

    sample_interval = max(1, round(original_fps / target_fps))
    sampled_frames: list[tuple[int, np.ndarray]] = []
    frame_idx = 0

    while True:
        if frame_idx % sample_interval == 0:
            ret, frame = cap.read()
            if not ret:
                break
            if frame is not None and frame.size > 0:
                if max_width is not None and frame.shape[1] > max_width:
                    h, w = frame.shape[:2]
                    scale = float(max_width) / float(w)
                    frame = cv2.resize(frame, (max_width, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                sampled_frames.append((frame_idx, frame))
        else:
            ret = cap.grab()
            if not ret:
                break

        frame_idx += 1

    cap.release()

    return sampled_frames


def get_video_info(video_path: str | Path) -> dict:
    """
    Get basic video information without reading all frames.

    Returns:
        Dict with total_frames, fps, width, height, duration_sec,
        and estimated_samples (approximate number of frames at target FPS).
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Cannot open: {video_path}"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    duration = total_frames / fps if fps > 0 else 0
    sample_interval = max(1, round(fps / TARGET_FPS)) if fps > 0 else 1
    estimated_samples = total_frames // sample_interval

    return {
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "width": width,
        "height": height,
        "duration_sec": round(duration, 2),
        "sample_interval": sample_interval,
        "estimated_samples": estimated_samples,
    }
