"""Small image I/O helpers that also work with non-ASCII (e.g. OneDrive) paths."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Read an image using NumPy so Windows paths with Unicode work."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_image(path: str | Path, image: np.ndarray) -> Path:
    """Write an image, creating parent folders and preserving the extension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() if path.suffix else ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}:
        suffix = ".jpg"
        path = path.with_suffix(".jpg")
    success, buffer = cv2.imencode(suffix, image)
    if not success:
        raise OSError(f"Could not encode the annotated image for {path}")
    buffer.tofile(str(path))
    return path


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
