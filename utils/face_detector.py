"""Face detection backends.

Primary backend: YuNet, a small ONNX face detector shipped with the
OpenCV model zoo. It is fast, accurate and has no heavy dependencies.
Fallback: the Haar cascade that ships with OpenCV (works completely offline
but is less robust with tilted / partially hidden faces).
"""

from __future__ import annotations

import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "face_detector"

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)


@dataclass(frozen=True)
class FaceBox:
    """An axis-aligned face rectangle in pixel coordinates."""

    x: int
    y: int
    w: int
    h: int
    score: float = 1.0

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    @property
    def area(self) -> int:
        return self.w * self.h


def _download(url: str, destination: Path) -> None:
    """Download a file atomically so a failed run never leaves a broken model."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"[face_detector] Downloading {destination.name} ...")
    try:
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"[face_detector] Saved to {destination}")


def _expand_and_clip(
    x: float,
    y: float,
    w: float,
    h: float,
    margin: float,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    """Grow a face box by a margin (chin / forehead context) and keep it in frame."""
    dx = int(round(w * margin))
    dy = int(round(h * margin))
    x1 = max(0, int(round(x)) - dx)
    y1 = max(0, int(round(y)) - dy)
    x2 = min(frame_width, int(round(x + w)) + dx)
    y2 = min(frame_height, int(round(y + h)) + dy)
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


class YuNetFaceDetector:
    """OpenCV YuNet face detector (ONNX)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_DIR / YUNET_FILENAME
        if not self.model_path.exists():
            _download(YUNET_URL, self.model_path)

        self.score_threshold = float(score_threshold)
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            self.score_threshold,
            float(nms_threshold),
            5000,
        )
        self._input_size: tuple[int, int] | None = None

    def detect(
        self,
        frame: np.ndarray,
        min_face_size: int = 32,
        margin: float = 0.2,
    ) -> list[FaceBox]:
        height, width = frame.shape[:2]
        if self._input_size != (width, height):
            self._detector.setInputSize((width, height))
            self._input_size = (width, height)

        _, faces = self._detector.detect(frame)
        if faces is None:
            return []

        results: list[FaceBox] = []
        for face in faces:
            x, y, w, h = (float(value) for value in face[:4])
            score = float(face[14])
            if score < self.score_threshold or min(w, h) < min_face_size:
                continue
            results.append(FaceBox(*_expand_and_clip(x, y, w, h, margin, width, height), score))
        return results


class HaarFaceDetector:
    """Haar cascade fallback that is bundled with OpenCV."""

    def __init__(self, min_neighbors: int = 6) -> None:
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError(
                "This OpenCV build does not include Haar cascades. "
                "Install opencv-python<5 (see requirements.txt)."
            )
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise RuntimeError(f"Unable to load Haar cascade from {cascade_path}")
        self.min_neighbors = int(min_neighbors)

    def detect(
        self,
        frame: np.ndarray,
        min_face_size: int = 32,
        margin: float = 0.2,
    ) -> list[FaceBox]:
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        boxes = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=self.min_neighbors,
            minSize=(max(20, min_face_size), max(20, min_face_size)),
        )
        results: list[FaceBox] = []
        for x, y, w, h in boxes:
            results.append(FaceBox(*_expand_and_clip(x, y, w, h, margin, width, height), 1.0))
        return results


def create_face_detector(
    backend: str = "auto",
    score_threshold: float = 0.6,
    min_neighbors: int = 6,
) -> YuNetFaceDetector | HaarFaceDetector:
    """Create a face detector.

    Args:
        backend: ``"auto"``, ``"yunet"`` or ``"haar"``. ``auto`` tries YuNet
            first and silently falls back to Haar if the model cannot be used.
    """
    backend = (backend or "auto").strip().lower()
    if backend not in {"auto", "yunet", "haar"}:
        raise ValueError(f"Unknown face detector backend: {backend!r}")

    if backend in {"auto", "yunet"}:
        try:
            return YuNetFaceDetector(score_threshold=score_threshold)
        except Exception as exc:  # network / OpenCV build issues
            if backend == "yunet":
                raise
            print(f"[face_detector] YuNet unavailable ({exc}); using Haar cascade instead.")

    return HaarFaceDetector(min_neighbors=min_neighbors)
