"""Helper package for the Face Mask Detection app."""

import os

# oneDNN can add ~1 s of per-call overhead for single-face CPU inference.
# Training/evaluation scripts do not import this package, so they keep oneDNN.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from .face_detector import FaceBox, create_face_detector
from .mask_detector import Detection, MaskDetector

__all__ = ["FaceBox", "create_face_detector", "Detection", "MaskDetector"]
