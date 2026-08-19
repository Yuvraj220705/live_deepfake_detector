"""
Modular Face Detector.

Initially uses OpenCV Haar Cascade for compatibility with the current
Chrome extension deployment pipeline.

The detector is designed to be easily replaceable — all face detection
logic is contained in the FaceDetector class. To switch to a different
backend (e.g., MediaPipe, dlib, MTCNN), subclass or replace this class.

Usage:
    from new_model.face_detector import FaceDetector
    detector = FaceDetector()
    face_crop = detector.detect_and_crop(frame_bgr, target_size=224)
"""

import cv2
import numpy as np
from pathlib import Path

from new_model.config import (
    FACE_CROP_PADDING,
    HAAR_CASCADE_PATH,
    HAAR_MIN_NEIGHBORS,
    HAAR_MIN_SIZE,
    HAAR_SCALE_FACTOR,
    IMAGE_SIZE,
)


class FaceDetector:
    """
    Haar Cascade face detector with modular interface.

    Detects faces in a BGR frame, selects the largest face,
    crops it with padding, and resizes to the target size.
    """

    def __init__(
        self,
        cascade_path: str = HAAR_CASCADE_PATH,
        scale_factor: float = HAAR_SCALE_FACTOR,
        min_neighbors: int = HAAR_MIN_NEIGHBORS,
        min_size: tuple[int, int] = HAAR_MIN_SIZE,
        crop_padding: float = FACE_CROP_PADDING,
    ):
        """
        Initialize the Haar Cascade face detector.

        Args:
            cascade_path: Path to the Haar cascade XML file.
            scale_factor: Scale factor for multi-scale detection.
            min_neighbors: Minimum neighbors for detection filtering.
            min_size: Minimum face size (width, height).
            crop_padding: Fraction of bbox size to add as padding on each side.
        """
        if not Path(cascade_path).exists():
            raise FileNotFoundError(
                f"Haar cascade file not found: {cascade_path}\n"
                "Ensure OpenCV is installed with data files."
            )

        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from: {cascade_path}")

        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.crop_padding = crop_padding

    def detect_faces(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        """
        Detect all faces in a BGR frame.

        Args:
            frame_bgr: Input frame in BGR format (OpenCV default).

        Returns:
            List of (x, y, w, h) bounding boxes in original frame coordinates.
        """
        img_h, img_w = frame_bgr.shape[:2]

        if img_w > 320:
            scale = 320.0 / img_w
            target_h = max(1, int(img_h * scale))
            proc_bgr = cv2.resize(frame_bgr, (320, target_h), interpolation=cv2.INTER_AREA)
            proc_gray = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2GRAY)
            min_size = (max(10, int(self.min_size[0] * scale)), max(10, int(self.min_size[1] * scale)))
        else:
            scale = 1.0
            proc_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            min_size = self.min_size

        faces = self.cascade.detectMultiScale(
            proc_gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=min_size,
        )

        if len(faces) == 0:
            return []

        if scale != 1.0:
            inv_scale = 1.0 / scale
            return [
                (
                    int(round(x * inv_scale)),
                    int(round(y * inv_scale)),
                    int(round(w * inv_scale)),
                    int(round(h * inv_scale)),
                )
                for (x, y, w, h) in faces
            ]

        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def select_largest_face(
        self, faces: list[tuple[int, int, int, int]]
    ) -> tuple[int, int, int, int] | None:
        """
        Select the largest detected face by area.

        Args:
            faces: List of (x, y, w, h) bounding boxes.

        Returns:
            The largest face bbox, or None if no faces.
        """
        if not faces:
            return None
        return max(faces, key=lambda f: f[2] * f[3])

    def crop_face(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        target_size: int = IMAGE_SIZE,
    ) -> np.ndarray:
        """
        Crop and resize a face region from the frame.

        Converts BGR -> RGB before returning.

        Args:
            frame_bgr: Input frame in BGR format.
            bbox: (x, y, w, h) bounding box of the face.
            target_size: Output size (square crop).

        Returns:
            RGB face crop of shape (target_size, target_size, 3), dtype uint8.
        """
        x, y, w, h = bbox
        img_h, img_w = frame_bgr.shape[:2]

        # Add padding
        pad_w = int(w * self.crop_padding)
        pad_h = int(h * self.crop_padding)

        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(img_w, x + w + pad_w)
        y2 = min(img_h, y + h + pad_h)

        # Crop
        face_bgr = frame_bgr[y1:y2, x1:x2]

        # Convert BGR -> RGB
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

        # Resize to target
        face_resized = cv2.resize(face_rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)

        return face_resized

    def detect_and_crop(
        self,
        frame_bgr: np.ndarray,
        target_size: int = IMAGE_SIZE,
    ) -> tuple[np.ndarray | None, bool]:
        """
        Full pipeline: detect faces -> select largest -> crop & resize.

        Args:
            frame_bgr: Input frame in BGR format.
            target_size: Output crop size.

        Returns:
            Tuple of (face_crop_rgb, face_detected).
            If no face is detected, returns (None, False).
        """
        faces = self.detect_faces(frame_bgr)
        largest = self.select_largest_face(faces)

        if largest is None:
            return None, False

        crop = self.crop_face(frame_bgr, largest, target_size)
        return crop, True
