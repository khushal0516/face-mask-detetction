"""CNN based face mask classification + drawing helpers."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tensorflow import keras

from .face_detector import FaceBox, create_face_detector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "mask_detector.keras"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "model_info.json"

MASK_GREEN = (0, 190, 0)
NO_MASK_RED = (0, 0, 230)
TEXT_WHITE = (255, 255, 255)


@dataclass
class Detection:
    """One face plus the model's mask prediction."""

    face: FaceBox
    label: str
    confidence: float
    has_mask: bool

    @property
    def box(self) -> tuple[int, int, int, int]:
        return self.face.box


def _ensure_bgr(frame: np.ndarray) -> np.ndarray:
    if frame is None:
        raise ValueError("Received an empty frame.")
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


class MaskDetector:
    """Detect faces in a frame and classify each one as masked / unmasked."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        face_backend: str = "auto",
        face_confidence: float = 0.6,
        min_face_size: int = 32,
        margin: float = 0.2,
        mask_threshold: float | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}.\n"
                "Train one first with:  python train_model.py --data-dir dataset"
            )

        self.metadata = self._load_metadata(metadata_path)
        self.img_size = int(self.metadata.get("img_size", 128))
        self.class_names: list[str] = list(
            self.metadata.get("class_names", ["with_mask", "without_mask"])
        )
        self.mask_class_index = int(self.metadata.get("mask_class_index", 0))
        self.normalization = str(self.metadata.get("normalization", "in_model"))
        self.mask_threshold = float(
            mask_threshold
            if mask_threshold is not None
            else self.metadata.get("mask_threshold", 0.5)
        )
        self.margin = float(margin)

        print(f"[mask_detector] Loading model: {self.model_path}")
        self.model = keras.models.load_model(self.model_path)

        self.face_detector = create_face_detector(
            backend=face_backend, score_threshold=face_confidence
        )
        self.min_face_size = int(min_face_size)
        self.metadata["face_backend"] = type(self.face_detector).__name__

    @staticmethod
    def _load_metadata(metadata_path: str | Path | None) -> dict:
        path = Path(metadata_path) if metadata_path else DEFAULT_METADATA_PATH
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        return {}

    def _prepare_batch(self, frame: np.ndarray, faces: list[FaceBox]) -> np.ndarray:
        batch = np.empty((len(faces), self.img_size, self.img_size, 3), dtype=np.float32)
        for index, face in enumerate(faces):
            x, y, w, h = face.box
            crop = frame[y : y + h, x : x + w]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            interpolation = cv2.INTER_AREA if max(w, h) > self.img_size else cv2.INTER_LINEAR
            batch[index] = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=interpolation)

        if self.normalization == "rescale_0_1":
            batch /= 255.0
        elif self.normalization == "mobilenet_v2":
            batch = keras.applications.mobilenet_v2.preprocess_input(batch)
        # "in_model" means the preprocessing is part of the saved Keras model.
        return batch

    def _probabilities(self, frame: np.ndarray, faces: list[FaceBox]) -> np.ndarray:
        """Return an ``(n, 2)`` array of class probabilities."""
        batch = self._prepare_batch(frame, faces)
        # Direct call is noticeably faster than model.predict() for small batches.
        output = np.asarray(self.model(batch, training=False), dtype=np.float64)

        if output.ndim == 2 and output.shape[1] == 1:  # sigmoid -> P(class 1)
            p1 = output[:, 0]
            return np.column_stack([1.0 - p1, p1])
        if output.ndim == 1:
            p1 = output
            return np.column_stack([1.0 - p1, p1])
        if output.ndim == 2 and output.shape[1] == 2:  # softmax
            return output
        raise ValueError(f"Unexpected model output shape: {output.shape}")

    def predict_face(self, face_bgr: np.ndarray) -> tuple[str, float, bool]:
        """Classify a single pre-cropped face image."""
        frame = _ensure_bgr(face_bgr)
        height, width = frame.shape[:2]
        face = FaceBox(0, 0, width, height)
        probabilities = self._probabilities(frame, [face])[0]
        return self._to_prediction(probabilities)

    def _to_prediction(self, probabilities: np.ndarray) -> tuple[str, float, bool]:
        mask_probability = float(probabilities[self.mask_class_index])
        has_mask = mask_probability >= self.mask_threshold
        if len(probabilities) == 2:
            class_index = self.mask_class_index if has_mask else 1 - self.mask_class_index
            confidence = float(probabilities[class_index])
        else:  # multi-class safety net
            class_index = int(np.argmax(probabilities))
            confidence = float(probabilities[class_index])
            has_mask = class_index == self.mask_class_index
        label = self.class_names[class_index] if class_index < len(self.class_names) else str(class_index)
        return label, confidence, has_mask

    def detect(
        self,
        frame: np.ndarray,
        mask_threshold: float | None = None,
    ) -> list[Detection]:
        """Run face detection + mask classification on a BGR frame."""
        frame = _ensure_bgr(frame)
        faces = self.face_detector.detect(
            frame, min_face_size=self.min_face_size, margin=self.margin
        )
        if not faces:
            return []

        threshold = self.mask_threshold if mask_threshold is None else float(mask_threshold)
        probabilities = self._probabilities(frame, faces)

        detections: list[Detection] = []
        for face, probs in zip(faces, probabilities):
            mask_probability = float(probs[self.mask_class_index])
            class_index = int(np.argmax(probs))
            has_mask = mask_probability >= threshold
            if len(probs) == 2:
                class_index = self.mask_class_index if has_mask else 1 - self.mask_class_index
                confidence = float(probs[class_index])
            else:  # multi-class
                has_mask = class_index == self.mask_class_index
                confidence = float(probs[class_index])
            label = self.class_names[class_index] if class_index < len(self.class_names) else str(class_index)
            detections.append(Detection(face, label, confidence, has_mask))
        return detections

    def detect_and_annotate(
        self,
        frame: np.ndarray,
        mask_threshold: float | None = None,
        show_summary: bool = True,
    ) -> tuple[np.ndarray, list[Detection]]:
        frame = _ensure_bgr(frame)
        started = time.perf_counter()
        detections = self.detect(frame, mask_threshold=mask_threshold)
        elapsed = time.perf_counter() - started
        annotated = self.annotate(frame, detections, show_summary=show_summary)
        if detections:
            cv2.putText(
                annotated,
                f"{elapsed * 1000:.0f} ms",
                (12, annotated.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
        return annotated, detections

    @staticmethod
    def summarize(detections: list[Detection]) -> dict[str, int]:
        masked = sum(1 for d in detections if d.has_mask)
        return {"faces": len(detections), "with_mask": masked, "without_mask": len(detections) - masked}

    def annotate(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        show_summary: bool = True,
    ) -> np.ndarray:
        """Draw boxes, labels and an optional summary bar on a copy of the frame."""
        image = frame.copy()
        for detection in detections:
            x, y, w, h = detection.face.box
            color = MASK_GREEN if detection.has_mask else NO_MASK_RED
            thickness = max(2, int(round(min(w, h) / 140)))

            cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness, cv2.LINE_AA)

            text = f"{detection.label.replace('_', ' ').title()}  {detection.confidence * 100:.0f}%"
            font_scale = float(np.clip(min(w, h) / 320.0, 0.45, 0.8))
            (text_w, text_h), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            padding = 5
            label_x = min(x, max(0, image.shape[1] - text_w - 2 * padding))
            label_y = y - text_h - baseline - 2 * padding
            if label_y < 0:  # not enough room above the face -> draw inside the top edge
                label_y = y
            cv2.rectangle(
                image,
                (label_x, label_y),
                (label_x + text_w + 2 * padding, label_y + text_h + baseline + 2 * padding),
                color,
                -1,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                text,
                (label_x + padding, label_y + text_h + padding - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                TEXT_WHITE,
                1,
                cv2.LINE_AA,
            )

        if show_summary and detections:
            counts = self.summarize(detections)
            summary = (
                f"Faces {counts['faces']}   Mask {counts['with_mask']}   "
                f"No mask {counts['without_mask']}"
            )
            (text_w, text_h), baseline = cv2.getTextSize(
                summary, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
            )
            pad = 10
            x1, y1 = 10, 10
            cv2.rectangle(
                image,
                (x1, y1),
                (x1 + text_w + 2 * pad, y1 + text_h + baseline + 2 * pad),
                (24, 24, 24),
                -1,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                summary,
                (x1 + pad, y1 + pad + text_h),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                TEXT_WHITE,
                1,
                cv2.LINE_AA,
            )
        return image
