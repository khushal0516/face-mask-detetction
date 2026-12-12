"""Streamlit web demo for the face mask detector.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from utils import MaskDetector
from utils.image_io import bgr_to_rgb

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_ROOT / "models" / "mask_detector.keras"
MAX_WIDTH = 1280

st.set_page_config(
    page_title="Face Mask Detection",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {padding-top: 2.2rem; max-width: 1250px;}
        h1 {letter-spacing: -0.5px;}
        [data-testid="stMetricValue"] {font-size: 1.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the CNN model ...")
def load_detector(
    model_path: str,
    metadata_path: str | None,
    face_backend: str,
    face_confidence: float,
    min_face_size: int,
) -> MaskDetector:
    return MaskDetector(
        model_path=model_path,
        metadata_path=metadata_path,
        face_backend=face_backend,
        face_confidence=face_confidence,
        min_face_size=min_face_size,
    )


def decode_image(data: bytes) -> np.ndarray | None:
    buffer = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def limit_width(image: np.ndarray, width: int = MAX_WIDTH) -> np.ndarray:
    if image.shape[1] <= width:
        return image
    scale = width / float(image.shape[1])
    return cv2.resize(
        image,
        (width, int(round(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )


def render_results(image: np.ndarray, detector: MaskDetector, mask_threshold: float) -> None:
    image = limit_width(image)
    started = time.perf_counter()
    annotated, detections = detector.detect_and_annotate(
        image, mask_threshold=mask_threshold
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    masked = sum(1 for detection in detections if detection.has_mask)
    unmasked = len(detections) - masked
    counts = detector.summarize(detections)

    left, right = st.columns(2)
    with left:
        st.image(bgr_to_rgb(image), caption="Input", width="stretch")
    with right:
        st.image(bgr_to_rgb(annotated), caption="Detection", width="stretch")

    if not detections:
        st.warning("No face was detected. Try a clearer photo, a larger face, or lower the face confidence.")
    else:
        metric_columns = st.columns(4)
        metric_columns[0].metric("Faces", counts["faces"])
        metric_columns[1].metric("With mask", counts["with_mask"])
        metric_columns[2].metric("Without mask", counts["without_mask"])
        metric_columns[3].metric("Inference", f"{elapsed_ms:.0f} ms")

        rows = []
        for index, detection in enumerate(detections, start=1):
            x, y, w, h = detection.box
            rows.append(
                {
                    "Face": index,
                    "Prediction": detection.label.replace("_", " ").title(),
                    "Confidence": f"{detection.confidence * 100:.1f}%",
                    "Box (x, y, w, h)": f"{x}, {y}, {w}, {h}",
                }
            )
        st.dataframe(rows, hide_index=True)

        if unmasked:
            st.error(f"{unmasked} face(s) without a mask. Please wear a mask 😷")
        else:
            st.success("Everyone is wearing a mask. âœ…")

    success, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if success:
        st.download_button(
            "Download annotated image",
            data=encoded.tobytes(),
            file_name="face_mask_detection.jpg",
            mime="image/jpeg",
        )


st.title("😷 Face Mask Detection")
st.caption(
    "OpenCV + a Keras CNN: find every face, then classify it as **with mask** or "
    "**without mask**."
)

with st.sidebar:
    st.header("Settings")
    model_text = st.text_input("Model file", value=str(DEFAULT_MODEL))
    if st.button("Reload model", width="stretch"):
        load_detector.clear()
        st.rerun()

    face_backend = st.selectbox(
        "Face detector", ["auto", "yunet", "haar"], index=0,
        help="YuNet is accurate; Haar is the offline fallback.",
    )
    face_confidence = st.slider("Face confidence", 0.3, 0.95, 0.6, 0.05)
    min_face_size = st.slider("Minimum face size (px)", 20, 160, 32, 4)

    st.divider()
    st.markdown(
        "**Commands**\n\n"
        "```\npython train_model.py\npython detect.py --source 0\n"
        "streamlit run app.py\n```"
    )

model_path = Path(model_text)
if not model_path.is_absolute():
    model_path = PROJECT_ROOT / model_path
metadata_path = model_path.with_name("model_info.json")
if not metadata_path.exists():
    metadata_path = None

try:
    detector = load_detector(
        str(model_path),
        str(metadata_path) if metadata_path else None,
        face_backend,
        float(face_confidence),
        int(min_face_size),
    )
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info(
        "1. Download the dataset: `python download_dataset.py`\n\n"
        "2. Train the CNN: `python train_model.py --data-dir dataset`\n\n"
        "Then refresh this page."
    )
    st.stop()
except Exception as exc:  # noqa: BLE001 - show any loading problem in the UI
    st.error(f"Could not load the model: {exc}")
    st.stop()

with st.sidebar:
    st.divider()
    st.subheader("Detection threshold")
    mask_threshold = st.slider(
        "Mask threshold",
        0.05,
        0.95,
        float(np.clip(detector.mask_threshold, 0.05, 0.95)),
        0.01,
        help="Probability of 'mask' needed to classify a face as masked.",
    )
    st.caption("Default comes from the tuned threshold in `model_info.json`.")

    st.divider()
    st.subheader("Model info")
    arch = detector.metadata.get("arch", "unknown")
    st.write(f"**Architecture:** {arch}")
    st.write(f"**Input:** {detector.img_size} Ã— {detector.img_size} px")
    st.write(f"**Classes:** {', '.join(detector.class_names)}")
    validation = detector.metadata.get("validation", {})
    if validation:
        st.write(f"**Validation accuracy:** {validation.get('accuracy', 0) * 100:.2f}%")
        if "f1_mask" in validation:
            st.write(f"**Mask F1:** {validation['f1_mask'] * 100:.2f}%")
        if "roc_auc" in validation:
            st.write(f"**ROC AUC:** {validation['roc_auc']:.3f}")
    st.caption(f"Face backend: {type(detector.face_detector).__name__}")

upload_tab, camera_tab, about_tab = st.tabs(["😷 Upload image", "📷 Camera", "ℹ️ How it works"])

with upload_tab:
    uploaded = st.file_uploader(
        "Choose a JPG or PNG image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )
    if uploaded is not None:
        image = decode_image(uploaded.getvalue())
        if image is None:
            st.error("Could not decode that file as an image.")
        else:
            render_results(image, detector, mask_threshold)
    else:
        st.info("Upload a photo of one or more people to see the detector in action.")

with camera_tab:
    camera_image = st.camera_input("Take a photo with your webcam")
    if camera_image is not None:
        image = decode_image(camera_image.getvalue())
        if image is None:
            st.error("Could not decode the camera snapshot.")
        else:
            render_results(image, detector, mask_threshold)

with about_tab:
    st.markdown(
        """
        ### Pipeline

        1. **Face detection** – OpenCV's YuNet ONNX detector (with a Haar cascade
           fallback) finds face rectangles in the frame.
        2. **Preprocessing** – each face is expanded slightly for context, cropped,
           converted to RGB and resized to the model input size.
        3. **CNN classification** – a Keras convolutional network predicts the
           probability that the face is masked.
        4. **Visualization** – green boxes mean *mask*, red boxes mean *no mask*,
           with the confidence score and a per-frame summary.

        ### Model

        The default model is a compact CNN trained from scratch with data
        augmentation (flip, rotation, zoom, contrast, brightness). A
        MobileNetV2 transfer-learning option is available:

        ```bash
        python train_model.py --arch mobilenetv2 --epochs 10 --fine-tune-epochs 5
        ```

        ### Tips for good results

        - Use a well-lit, front-facing camera.
        - Keep the face reasonably large in the frame (at least 32 px).
        - Lower **Face confidence** if detection misses partially visible faces.
        - The dataset contains cropped faces; webcam performance depends on
          lighting, camera quality and mask type. Retrain with your own images
          for the best real-world results.

        ### Privacy

        Everything runs locally. Images are only processed in memory and are
        never uploaded anywhere.
        """
    )
