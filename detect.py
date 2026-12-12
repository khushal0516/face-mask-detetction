"""Run face mask detection on an image, a video file or a webcam.

Examples:
    python detect.py --source 0
    python detect.py --source photo.jpg --output outputs/photo_result.jpg
    python detect.py --source video.mp4 --output outputs/video_result.mp4
    python detect.py --source photo.jpg --no-window
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2

from utils import MaskDetector
from utils.image_io import read_image, write_image

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Face mask detection with OpenCV + Keras.")
    parser.add_argument(
        "--source",
        default="0",
        help="'0' for the default webcam, or a path to an image / video file.",
    )
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "mask_detector.keras")
    parser.add_argument("--metadata", type=Path, default=None, help="Path to model_info.json")
    parser.add_argument(
        "--face-detector", choices=["auto", "yunet", "haar"], default="auto",
        help="Face detector backend (default: YuNet with Haar fallback).",
    )
    parser.add_argument("--face-confidence", type=float, default=0.6, help="Face detection threshold.")
    parser.add_argument("--min-face-size", type=int, default=32, help="Ignore faces smaller than this.")
    parser.add_argument(
        "--mask-threshold", type=float, default=None,
        help="Probability needed to call a face masked (default: value stored in model_info.json).",
    )
    parser.add_argument("--max-width", type=int, default=1280, help="Downscale wider frames (0 = keep size).")
    parser.add_argument("--mirror", action="store_true", help="Mirror the webcam picture (selfie view).")
    parser.add_argument("--output", type=Path, default=None, help="Save the annotated image/video here.")
    parser.add_argument("--no-window", action="store_true", help="Process without opening an OpenCV window.")
    return parser.parse_args()


def build_detector(args: argparse.Namespace) -> MaskDetector:
    try:
        return MaskDetector(
            model_path=args.model,
            metadata_path=args.metadata,
            face_backend=args.face_detector,
            face_confidence=args.face_confidence,
            min_face_size=args.min_face_size,
            mask_threshold=args.mask_threshold,
        )
    except FileNotFoundError as exc:
        print(f"\n[error] {exc}\n", file=sys.stderr)
        raise SystemExit(1) from exc


def resize_frame(frame: np.ndarray, max_width: int) -> np.ndarray:
    if max_width <= 0 or frame.shape[1] <= max_width:
        return frame
    scale = max_width / float(frame.shape[1])
    size = (max_width, max(1, int(round(frame.shape[0] * scale))))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def safe_imshow(window: str, image: np.ndarray) -> bool:
    try:
        cv2.imshow(window, image)
        return True
    except cv2.error as exc:
        print(f"[warn] Cannot open a window ({exc}). Continuing without display.")
        return False


def fit_for_display(image: np.ndarray, max_width: int = 1400) -> np.ndarray:
    if image.shape[1] <= max_width:
        return image
    scale = max_width / float(image.shape[1])
    return cv2.resize(
        image,
        (max_width, int(round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )


def resolve_output_path(raw: Path | None, default_name: str) -> Path:
    if raw is None:
        return PROJECT_ROOT / "outputs" / default_name
    if raw.is_dir() or str(raw).endswith(("/", "\\")):
        return raw / default_name
    return raw


def print_detections(detections: list) -> None:
    if not detections:
        print("No faces detected.")
        return
    for index, detection in enumerate(detections, start=1):
        x, y, w, h = detection.box
        print(
            f"  Face {index}: {detection.label:<14} "
            f"confidence={detection.confidence * 100:5.1f}%  box=({x},{y},{w},{h})"
        )


def detection_counts(detections: list) -> tuple[int, int, int]:
    masked = sum(1 for detection in detections if detection.has_mask)
    return len(detections), masked, len(detections) - masked


def draw_fps(image: np.ndarray, fps: float) -> None:
    text = f"FPS {fps:5.1f}"
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x = max(10, image.shape[1] - width - 18)
    y = height + 14
    cv2.rectangle(
        image,
        (x - 8, y - height - 8),
        (x + width + 8, y + baseline + 4),
        (24, 24, 24),
        -1,
        cv2.LINE_AA,
    )
    cv2.putText(image, text, (x, y), font, scale, (230, 230, 230), thickness, cv2.LINE_AA)


def run_image(detector: MaskDetector, source: Path, args: argparse.Namespace) -> None:
    frame = read_image(source)
    if frame is None:
        raise SystemExit(f"Could not read image: {source}")

    frame = resize_frame(frame, args.max_width)
    started = time.perf_counter()
    annotated, detections = detector.detect_and_annotate(frame, mask_threshold=args.mask_threshold)
    elapsed = (time.perf_counter() - started) * 1000.0

    output = resolve_output_path(args.output, f"{source.stem}_detected{source.suffix or '.jpg'}")
    output = write_image(output, annotated)

    faces, masked, unmasked = detection_counts(detections)
    print(f"\nProcessed {source.name} in {elapsed:.0f} ms")
    print(f"Faces: {faces}   with mask: {masked}   without mask: {unmasked}")
    print_detections(detections)
    print(f"Saved: {output}")

    if not args.no_window:
        window = "Face Mask Detection - press any key to close"
        if safe_imshow(window, fit_for_display(annotated)):
            cv2.waitKey(0)
            cv2.destroyAllWindows()


def run_stream(detector: MaskDetector, capture, args: argparse.Namespace, source_label: str) -> None:
    fps_history: deque[float] = deque(maxlen=30)
    last_time = time.perf_counter()
    total_faces = total_masked = total_unmasked = 0
    frames = 0
    started = time.perf_counter()
    writer: cv2.VideoWriter | None = None
    writer_size: tuple[int, int] | None = None
    output_path: Path | None = None
    window = "Face Mask Detection - press Q to quit"
    display = not args.no_window

    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            raise SystemExit(f"Could not read frames from {source_label}")

        while ok and frame is not None:
            if args.mirror:
                frame = cv2.flip(frame, 1)
            frame = resize_frame(frame, args.max_width)

            annotated, detections = detector.detect_and_annotate(
                frame, mask_threshold=args.mask_threshold
            )
            frames += 1
            faces, masked, unmasked = detection_counts(detections)
            total_faces += faces
            total_masked += masked
            total_unmasked += unmasked

            now = time.perf_counter()
            fps_history.append(1.0 / max(now - last_time, 1e-6))
            last_time = now
            fps = sum(fps_history) / len(fps_history)
            draw_fps(annotated, fps)

            if args.output is not None:
                if writer is None:
                    output_path = resolve_output_path(
                        args.output, f"{source_label}_detected.mp4"
                    )
                    suffix = output_path.suffix.lower()
                    fourcc = (
                        cv2.VideoWriter_fourcc(*"MJPG")
                        if suffix == ".avi"
                        else cv2.VideoWriter_fourcc(*"mp4v")
                    )
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    # Some codecs require even frame dimensions.
                    writer_size = (
                        annotated.shape[1] - annotated.shape[1] % 2,
                        annotated.shape[0] - annotated.shape[0] % 2,
                    )
                    writer = cv2.VideoWriter(
                        str(output_path),
                        fourcc,
                        capture.get(cv2.CAP_PROP_FPS) or 25.0,
                        writer_size,
                    )
                    if not writer.isOpened():
                        raise SystemExit(f"Could not create output video: {output_path}")
                    print(f"Recording to: {output_path}")
                if (annotated.shape[1], annotated.shape[0]) == writer_size:
                    writer.write(annotated)
                else:
                    writer.write(annotated[: writer_size[1], : writer_size[0]])

            if display:
                if not safe_imshow(window, fit_for_display(annotated)):
                    display = False
                else:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break

            ok, frame = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    print(f"\nSource: {source_label}")
    print(f"Frames processed: {frames}  in {elapsed:.1f}s  ({frames / max(elapsed, 1e-6):.1f} FPS)")
    print(f"Faces seen: {total_faces}   with mask: {total_masked}   without mask: {total_unmasked}")
    if output_path is not None:
        print(f"Saved video: {output_path}")


def main() -> None:
    args = parse_args()
    detector = build_detector(args)

    source_text = args.source.strip()
    if source_text.isdigit():
        index = int(source_text)
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(index)
        if not capture.isOpened():
            raise SystemExit(
                f"Could not open webcam {index}. Is another app using it? "
                "Try --source 1 or check Windows camera permissions."
            )
        run_stream(detector, capture, args, "webcam")
        return

    source = Path(source_text)
    if not source.exists():
        raise SystemExit(f"Source not found: {source}")

    suffix = source.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        run_image(detector, source, args)
        return
    if suffix in VIDEO_EXTENSIONS:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise SystemExit(f"Could not open video: {source}")
        run_stream(detector, capture, args, source.stem)
        return
    raise SystemExit(f"Unsupported source type: {source.suffix}. Use an image, video or webcam index.")


if __name__ == "__main__":
    main()
