# 😷 Face Mask Detection

Real-time face mask detection built with **Python, OpenCV, a Keras CNN and Streamlit**.
The app finds every face in an image, video or webcam frame and classifies it as
**with mask** or **without mask**, drawing a coloured box and confidence score
around each face.

> **Runs fully offline.** No cloud APIs, no images leave your machine.

---

## Demo

| Masked | Not masked |
| ------ | ---------- |
| ![Masked face](sample_outputs/masked_example.jpg) | ![Unmasked face](sample_outputs/unmasked_example.jpg) |

Multiple faces are handled independently:

![Group example](sample_outputs/group_example.jpg)

*Annotated outputs from `detect.py` on the validation data.*

---

## What it does

- **Face detection** — OpenCV YuNet (ONNX) detector, with a Haar cascade fallback.
- **Mask classification** — a compact custom CNN trained with Keras / TensorFlow.
- **Live webcam** — FPS counter, mirror mode, green/red boxes, summary overlay.
- **Images & videos** — batch infer from the command line and save annotated output.
- **Streamlit web app** — upload a photo or take a webcam snapshot in the browser.
- **Retrainable** — scripts to download the dataset, train, evaluate and export.

---

## Project structure

```
face detection/
├── app.py                  # Streamlit web app
├── detect.py               # CLI for images / video / webcam
├── train_model.py          # CNN training + evaluation + plots
├── evaluate_model.py       # re-evaluate a trained model on a validation split
├── download_dataset.py     # fetches the public mask dataset with Git
├── requirements.txt
├── setup.bat               # one-click venv + dependency setup (Windows)
├── run_app.bat             # starts the Streamlit app
├── run_detect.bat          # runs detect.py with the project venv
├── utils/
│   ├── face_detector.py    # YuNet / Haar face detection + auto-download
│   ├── mask_detector.py    # preprocessing, prediction, drawing
│   └── image_io.py         # Unicode-safe image read/write
├── models/
│   ├── mask_detector.keras # trained CNN (included)
│   ├── model_info.json     # classes, input size, validation metrics
│   ├── training_history.png
│   ├── confusion_matrix.png
│   ├── training_log.csv    # per-epoch metrics
│   ├── training_report.txt
│   ├── evaluation_report.txt
│   └── face_detector/      # YuNet ONNX weights (downloaded on first run)
├── sample_outputs/         # example annotated images
├── dataset/                # downloaded images (not committed)
└── outputs/                # annotated images / videos
```

---

## Quick start (Windows)

### 1. Install Python 3.12

TensorFlow does not publish wheels for Python 3.15 yet, so use **Python 3.11 or 3.12**.
If Python 3.12 is installed, the `py -3.12` launcher below will find it.

### 2. Set up the environment

Double-click **`setup.bat`**, or run:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Run immediately (included model)

```bat
run_detect.bat --source 0
```

or open the web app:

```bat
run_app.bat
```

Then open <http://localhost:8501>.

### 4. Retrain from scratch (optional)

Activate the environment first (or use `.venv\Scripts\python.exe` directly):

```bat
.venv\Scripts\activate
python download_dataset.py
python train_model.py --data-dir dataset --epochs 15
```

The dataset download is ~163 MB (2,164 masked + 1,930 unmasked face crops).

---

## Usage

> Commands below assume the virtual environment is activated
> (`.venv\Scripts\activate`). The `run_app.bat` / `run_detect.bat` wrappers
> use the project virtual environment automatically.

### Webcam

```bash
python detect.py --source 0
```

Press **Q** or **Esc** to quit. Add `--mirror` for a selfie-style view.
Save the session to a video file:

```bash
python detect.py --source 0 --output outputs/webcam.mp4
```

### Image

```bash
python detect.py --source photos/group.jpg
python detect.py --source photos/group.jpg --output result.jpg
```

Annotated images are written to `outputs/` by default.

### Video file

```bash
python detect.py --source video.mp4 --output outputs/video_detected.mp4
```

### Streamlit app

```bash
streamlit run app.py
```

Upload an image or take a snapshot with the camera tab. The app shows the
original and annotated frames side by side, per-face confidences, and a
download button for the result.

### Useful options

| Option | Description |
| ------ | ----------- |
| `--source` | `0`/`1` for a webcam, or a path to an image/video |
| `--model` | Path to a `.keras` model (default `models/mask_detector.keras`) |
| `--face-detector` | `auto` (default), `yunet`, or `haar` |
| `--face-confidence` | Face detection score threshold (default `0.6`) |
| `--mask-threshold` | Probability needed to label a face as masked (default: tuned value in `model_info.json`) |
| `--min-face-size` | Ignore faces smaller than N pixels (default `32`) |
| `--max-width` | Downscale wide frames before inference (default `1280`) |
| `--mirror` | Flip the webcam image horizontally |
| `--output` | Save the annotated image/video here |
| `--no-window` | Run without opening an OpenCV window |

---

## Model and training

### Architecture

A small VGG-style CNN that runs comfortably on a laptop CPU:

```
Input 128 × 128 × 3
  └─ data augmentation (flip, rotation, zoom, contrast, brightness)
  └─ Rescaling (0–255 → 0–1)
  └─ Conv 3×3 (32) → BN → ReLU → MaxPool
  └─ Conv 3×3 (64) → BN → ReLU → MaxPool
  └─ Conv 3×3 (128) → BN → ReLU → MaxPool
  └─ Conv 3×3 (256) → BN → ReLU → MaxPool
  └─ GlobalAveragePooling → Dropout(0.4) → Dense(1, sigmoid)
```

**~390 K parameters (1.5 MB).** The sigmoid output is the probability of
`without_mask`; the code converts it to a mask probability before applying the
threshold. All preprocessing lives inside the saved model, so inference only
needs a resized RGB face crop.

For higher accuracy, MobileNetV2 transfer learning is built in:

```bash
python train_model.py --arch mobilenetv2 --epochs 10 --fine-tune-epochs 5
```

### Dataset

This project uses the open **Face-Mask-Detection** dataset
([chandrikadeb7/Face-Mask-Detection](https://github.com/chandrikadeb7/Face-Mask-Detection)):

| Class | Images |
| ----- | ------ |
| `with_mask` | 2,164 |
| `without_mask` | 1,930 |

`download_dataset.py` performs a sparse Git clone, so only the dataset folder is
fetched. Any dataset with the same folder layout works, including the
[Kaggle face mask dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset).

### Results

Metrics on the 15% held-out validation split (615 images, stratified split):

| Metric | Value |
| ------ | ----- |
| Validation accuracy | **96.75%** |
| Mask precision | **96.92%** |
| Mask recall | **96.92%** |
| Mask F1 | **96.92%** |
| ROC AUC | **0.992** |
| Decision threshold | **0.508** |

The included model early-stopped after 14 of 15 epochs (best checkpoint at
epoch 10) and took ~11 minutes to train on an 8-core laptop CPU. Validation
confusion matrix (rows = truth, columns = prediction, order `[no mask, mask]`):

```
[[280  10]
 [ 10 315]]
```

Training curves and the confusion matrix are saved next to the model:
`models/training_history.png`, `models/confusion_matrix.png`.

> Note: the source dataset contains multiple crops of the same people, so the
> validation score is likely a little optimistic for unseen identities. Test on
> your own webcam footage before relying on the numbers above.

### Training options

| Option | Default | Description |
| ------ | ------- | ----------- |
| `--data-dir` | `dataset` | Folder with `with_mask/` and `without_mask/` |
| `--arch` | `cnn` | `cnn` or `mobilenetv2` |
| `--img-size` | `128` | Square input size |
| `--epochs` | `15` | Max training epochs |
| `--batch-size` | `32` | Batch size |
| `--fine-tune-epochs` | `0` | Extra epochs for the MobileNetV2 top layers |
| `--validation-split` | `0.15` | Held-out validation fraction |
| `--patience` | `5` | Early-stopping patience |
| `--output` | `models/mask_detector.keras` | Saved model path |

Training uses early stopping, `ReduceLROnPlateau`, and saves the best checkpoint
by validation AUC (threshold-free). The decision threshold that maximises mask
F1 on the validation split is stored in `model_info.json`, and the CLI/web app
use it automatically — you can still override it with `--mask-threshold`.

Re-evaluate, or refresh the threshold in the metadata, at any time:

```bash
python evaluate_model.py --data-dir dataset --update-metadata
```

---

## How it works

1. **Detect faces** — YuNet returns boxes + confidence; boxes are expanded by 20%
   to include chin/forehead context and then filtered by size.
2. **Crop and preprocess** — every face is converted BGR → RGB and resized to
   128 × 128 with area interpolation.
3. **Classify** — the Keras CNN predicts P(without mask); P(mask) = 1 − P(without mask).
4. **Annotate** — boxes are green for masks, red for no mask, with the predicted
   class and confidence; a summary bar shows counts per frame.
5. **Temporal smoothing** — not used; each frame is independent, which keeps the
   webcam responsive. Add a rolling majority vote if you need extra stability.

---

## Troubleshooting

**`Could not find a version that satisfies the requirement tensorflow`**
You are on an unsupported Python version. Use Python 3.11/3.12 (`py -3.12 -m venv .venv`).

**Webcam does not open**
Close other apps using the camera (Teams, Zoom, browser), check
Settings → Privacy → Camera, then try `--source 1`.

**YuNet download fails**
The app automatically falls back to the Haar cascade. To use YuNet offline,
download `face_detection_yunet_2023mar.onnx` from the
[OpenCV model zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
into `models/face_detector/`.

**Too many false positives**
Use `--face-detector yunet --face-confidence 0.7`, and keep faces reasonably
large in the frame.

**Slow on CPU**
Lower `--max-width` (e.g. `900`) or `--img-size` when training. The default
model is deliberately small and runs at interactive rates on a modern CPU.

**`st.camera_input` does not work**
Browser camera access requires `localhost` or HTTPS. Open the URL printed by
Streamlit, not a LAN IP over plain HTTP.

---

## Notes and limitations

- The training images are tightly cropped faces, so extreme angles, heavy
  occlusion and unusual mask styles can reduce accuracy.
- Mask detection is **not** a medical or safety certification. Use it as an
  educational/assistive tool, not as the only access-control measure.
- Consider privacy: process frames locally (this app does), avoid storing
  footage unless it is necessary and consented to.

## Credits

- Dataset: [chandrikadeb7/Face-Mask-Detection](https://github.com/chandrikadeb7/Face-Mask-Detection)
- Face detector: [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- Built with OpenCV, TensorFlow/Keras and Streamlit.

Educational project — feel free to fork, retrain and improve.

