"""Train a CNN that classifies face crops as "with_mask" / "without_mask".

Expected dataset layout:

    dataset/
        with_mask/       *.jpg / *.png
        without_mask/    *.jpg / *.png

Usage:
    python train_model.py --data-dir dataset --epochs 15
    python train_model.py --arch mobilenetv2 --epochs 10 --fine-tune-epochs 5
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "mask_detector.keras"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the face mask CNN.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--arch", choices=["cnn", "mobilenetv2"], default="cnn")
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=0,
        help="Extra epochs with the top MobileNetV2 layers unfrozen (mobilenetv2 only).",
    )
    parser.add_argument("--validation-split", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    return parser.parse_args()


def count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def validate_dataset(data_dir: Path) -> None:
    if not data_dir.is_dir():
        raise SystemExit(
            f"Dataset folder not found: {data_dir}\n"
            "Download it with:  python download_dataset.py\n"
            "Or arrange images as dataset/with_mask and dataset/without_mask."
        )
    class_dirs = [path for path in data_dir.iterdir() if path.is_dir() and count_images(path)]
    if len(class_dirs) < 2:
        raise SystemExit(
            f"Expected two class folders inside {data_dir}, found {len(class_dirs)}.\n"
            "Layout must be: dataset/with_mask/*.jpg and dataset/without_mask/*.jpg"
        )


def build_augmentation() -> keras.Sequential:
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08, fill_mode="nearest"),
            layers.RandomZoom(0.12, fill_mode="nearest"),
            layers.RandomContrast(0.15),
            layers.RandomBrightness(0.15),
        ],
        name="augmentation",
    )


def build_cnn(img_size: int) -> keras.Model:
    inputs = keras.Input(shape=(img_size, img_size, 3), name="face")
    x = build_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(x)

    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="mask_probability")(x)
    return keras.Model(inputs, outputs, name="face_mask_cnn")


def build_mobilenetv2(img_size: int) -> tuple[keras.Model, keras.Model]:
    base = keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3), name="face")
    x = build_augmentation()(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="mask_probability")(x)
    return keras.Model(inputs, outputs, name="face_mask_mobilenetv2"), base


def collect_dataset_files(data_dir: Path) -> tuple[list[str], list[int], list[str]]:
    """Collect image paths and labels, with a deterministic class order.

    ``image_dataset_from_directory(validation_split=...)`` is NOT stratified: it
    slices the sorted file list, which can put an entire class into validation.
    We build the split ourselves instead.
    """
    class_names = sorted(
        path.name
        for path in data_dir.iterdir()
        if path.is_dir() and count_images(path)
    )
    if len(class_names) != 2:
        raise SystemExit(f"Binary classification needs exactly 2 class folders, found {class_names}")

    files: list[str] = []
    labels: list[int] = []
    for index, class_name in enumerate(class_names):
        for path in sorted((data_dir / class_name).rglob("*")):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                files.append(str(path))
                labels.append(index)
    return files, labels, class_names


def stratified_split(
    labels: list[int], validation_split: float, seed: int
) -> tuple[list[int], list[int]]:
    """Split indices per class so both classes are represented in validation."""
    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for class_index in sorted(set(labels)):
        indices = [index for index, label in enumerate(labels) if label == class_index]
        rng.shuffle(indices)
        num_val = max(1, int(round(len(indices) * validation_split)))
        val_indices.extend(indices[:num_val])
        train_indices.extend(indices[num_val:])
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def make_datasets(
    args: argparse.Namespace,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    files, labels, class_names = collect_dataset_files(args.data_dir)
    train_indices, val_indices = stratified_split(labels, args.validation_split, args.seed)

    def build_dataset(indices: list[int], training: bool) -> tf.data.Dataset:
        dataset = tf.data.Dataset.from_tensor_slices(
            (
                [files[index] for index in indices],
                [labels[index] for index in indices],
            )
        )
        if training:
            dataset = dataset.shuffle(
                buffer_size=min(len(indices), 2000),
                seed=args.seed,
                reshuffle_each_iteration=True,
            )

        def load(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            raw = tf.io.read_file(path)
            image = tf.io.decode_image(raw, channels=3, expand_animations=False)
            image = tf.image.resize(
                image, (args.img_size, args.img_size), method="area"
            )
            image = tf.cast(image, tf.float32)
            return image, tf.reshape(tf.cast(label, tf.float32), (1,))

        dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.batch(args.batch_size)
        return dataset.prefetch(tf.data.AUTOTUNE)

    train_ds = build_dataset(train_indices, training=True)
    val_ds = build_dataset(val_indices, training=False)

    print(
        "Split   :",
        {
            name: {
                "train": sum(1 for index in train_indices if labels[index] == class_index),
                "validation": sum(1 for index in val_indices if labels[index] == class_index),
            }
            for class_index, name in enumerate(class_names)
        },
    )
    return train_ds, val_ds, class_names


def make_callbacks(args: argparse.Namespace, initial_best: float = 0.0) -> list[keras.callbacks.Callback]:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.ModelCheckpoint(
            filepath=str(args.output),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            initial_value_threshold=initial_best,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, args.patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(args.output.parent / "training_log.csv")),
    ]


def compile_model(model: keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
        ],
    )


def merge_histories(histories: list[keras.callbacks.History]) -> dict[str, list[float]]:
    merged: dict[str, list[float]] = defaultdict(list)
    for history in histories:
        for key, values in history.history.items():
            merged[key].extend(float(value) for value in values)
    return dict(merged)


def evaluate(
    model: keras.Model, val_ds: tf.data.Dataset, class_names: list[str], mask_class_index: int
) -> tuple[dict, np.ndarray, np.ndarray]:
    y_true = np.concatenate([labels.numpy().reshape(-1) for _, labels in val_ds], axis=0)
    y_score = np.asarray(model.predict(val_ds, verbose=0), dtype=np.float64).reshape(-1)

    # The sigmoid output is P(class 1) because classes are sorted alphabetically
    # ("with_mask" = 0, "without_mask" = 1). Build mask-space scores for metrics.
    y_mask_true = (y_true.astype(int) == mask_class_index).astype(int)
    y_mask_score = y_score if mask_class_index == 1 else 1.0 - y_score

    def metrics_at(threshold: float) -> dict:
        y_mask_pred = (y_mask_score >= threshold).astype(int)
        report = classification_report(
            y_mask_true,
            y_mask_pred,
            labels=[0, 1],
            target_names=["without_mask", "with_mask"],
            output_dict=True,
            zero_division=0,
        )
        matrix = confusion_matrix(y_mask_true, y_mask_pred, labels=[0, 1])
        try:
            auc = float(roc_auc_score(y_mask_true, y_mask_score))
        except ValueError:
            auc = float("nan")
        return {
            "accuracy": float(report["accuracy"]),
            "precision_mask": float(report["with_mask"]["precision"]),
            "recall_mask": float(report["with_mask"]["recall"]),
            "f1_mask": float(report["with_mask"]["f1-score"]),
            "roc_auc": auc,
            "confusion_matrix": matrix.tolist(),  # rows: true [no mask, mask]
            "validation_samples": int(len(y_true)),
            "per_class": {
                "without_mask": {k: float(v) for k, v in report["without_mask"].items()},
                "with_mask": {k: float(v) for k, v in report["with_mask"].items()},
            },
        }

    # Pick the decision threshold that maximises mask F1 on validation. This
    # corrects probability calibration issues without changing the network.
    precision, recall, thresholds = precision_recall_curve(y_mask_true, y_mask_score)
    f1_scores = 2.0 * precision * recall / np.maximum(precision + recall, 1e-9)
    best_index = int(np.argmax(f1_scores[:-1])) if thresholds.size else 0
    mask_threshold = float(np.clip(thresholds[best_index], 0.05, 0.95)) if thresholds.size else 0.5

    metrics = metrics_at(mask_threshold)
    metrics["threshold"] = mask_threshold
    baseline = metrics_at(0.5)
    metrics["threshold_0_5"] = {
        key: baseline[key]
        for key in ("accuracy", "precision_mask", "recall_mask", "f1_mask")
    }
    return metrics, y_mask_true, y_mask_score


def plot_history(history: dict[str, list[float]], output: Path) -> None:
    epochs = range(1, len(history["loss"]) + 1)
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    left.plot(epochs, history["accuracy"], label="train")
    left.plot(epochs, history["val_accuracy"], label="validation")
    left.set_title("Accuracy")
    left.set_xlabel("Epoch")
    left.set_ylabel("Accuracy")
    left.grid(alpha=0.3)
    left.legend()

    right.plot(epochs, history["loss"], label="train")
    right.plot(epochs, history["val_loss"], label="validation")
    right.set_title("Loss")
    right.set_xlabel("Epoch")
    right.set_ylabel("Binary cross-entropy")
    right.grid(alpha=0.3)
    right.legend()

    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_confusion_matrix(matrix: np.ndarray, output: Path) -> None:
    figure, ax = plt.subplots(figsize=(4.8, 4.2))
    image = ax.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    labels = ["No mask", "Mask"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Validation confusion matrix")
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{matrix[row, column]:,}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=12,
            )
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    validate_dataset(args.data_dir)
    keras.utils.set_random_seed(args.seed)

    print("TensorFlow:", tf.__version__)
    print("Dataset :", args.data_dir.resolve())
    print("Classes :", sorted(path.name for path in args.data_dir.iterdir() if path.is_dir()))
    print("Images  :", {path.name: count_images(path) for path in args.data_dir.iterdir() if path.is_dir()})

    train_ds, val_ds, class_names = make_datasets(args)
    mask_class_index = next(
        (index for index, name in enumerate(class_names) if "mask" in name and "without" not in name),
        class_names.index("with_mask") if "with_mask" in class_names else 0,
    )
    print("Class indices:", {name: index for index, name in enumerate(class_names)})
    print("Mask class index:", mask_class_index)

    if args.arch == "mobilenetv2":
        model, base = build_mobilenetv2(args.img_size)
    else:
        model, base = build_cnn(args.img_size), None
    compile_model(model, args.learning_rate)
    model.summary()

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    histories: list[keras.callbacks.History] = []
    started = time.perf_counter()

    print("\n=== Training ===")
    histories.append(
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=make_callbacks(args),
            verbose=2,
        )
    )

    best_auc = max(histories[0].history.get("val_auc", [0.0]))
    if base is not None and args.fine_tune_epochs > 0:
        print(f"\n=== Fine-tuning the top MobileNetV2 layers ({args.fine_tune_epochs} epochs) ===")
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        compile_model(model, learning_rate=args.learning_rate / 20.0)
        histories.append(
            model.fit(
                train_ds,
                validation_data=val_ds,
                initial_epoch=len(histories[0].history["loss"]),
                epochs=len(histories[0].history["loss"]) + args.fine_tune_epochs,
                callbacks=make_callbacks(args, initial_best=best_auc),
                verbose=2,
            )
        )

    training_seconds = time.perf_counter() - started

    # Make sure the best checkpoint (not just the final epoch) is what we keep.
    if output.exists():
        model = keras.models.load_model(output)
    else:
        model.save(output)

    print("\n=== Evaluation ===")
    metrics, y_mask_true, y_mask_score = evaluate(model, val_ds, class_names, mask_class_index)
    matrix = np.asarray(metrics["confusion_matrix"])

    plot_history(merge_histories(histories), output.parent / "training_history.png")
    plot_confusion_matrix(matrix, output.parent / "confusion_matrix.png")

    metadata = {
        "arch": args.arch,
        "img_size": args.img_size,
        "class_names": class_names,
        "mask_class_index": mask_class_index,
        "normalization": "in_model",
        "mask_threshold": metrics["threshold"],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tensorflow_version": tf.__version__,
        "dataset": {
            path.name: count_images(path)
            for path in args.data_dir.iterdir()
            if path.is_dir() and count_images(path)
        },
        "training": {
            "epochs_requested": args.epochs,
            "fine_tune_epochs": args.fine_tune_epochs,
            "image_size": args.img_size,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "seconds": round(training_seconds, 1),
        },
        "validation": metrics,
        "files": {
            "model": output.name,
            "history_plot": "training_history.png",
            "confusion_matrix_plot": "confusion_matrix.png",
        },
    }
    info_path = output.parent / "model_info.json"
    with info_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    report_lines = [
        "Face Mask Detector - Training Report",
        "=" * 38,
        f"Model        : {output}",
        f"Architecture : {args.arch}",
        f"Input size   : {args.img_size}x{args.img_size}",
        f"Classes      : {', '.join(class_names)}",
        f"Training time: {training_seconds / 60:.1f} min",
        "",
        f"Validation accuracy : {metrics['accuracy'] * 100:.2f}%",
        f"Mask precision      : {metrics['precision_mask'] * 100:.2f}%",
        f"Mask recall         : {metrics['recall_mask'] * 100:.2f}%",
        f"Mask F1             : {metrics['f1_mask'] * 100:.2f}%",
        f"ROC AUC             : {metrics['roc_auc']:.4f}",
        f"Mask threshold      : {metrics['threshold']:.3f}",
        "",
        "At threshold 0.5:",
        f"  accuracy {metrics['threshold_0_5']['accuracy'] * 100:.2f}%   "
        f"mask F1 {metrics['threshold_0_5']['f1_mask'] * 100:.2f}%",
        "",
        "Confusion matrix (rows=true, cols=predicted, order=[no mask, mask]):",
        str(matrix),
        "",
        classification_report(
            y_mask_true,
            (y_mask_score >= metrics["threshold"]).astype(int),
            labels=[0, 1],
            target_names=["without_mask", "with_mask"],
            zero_division=0,
        ),
    ]
    report_path = output.parent / "training_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(
        f"\nValidation accuracy: {metrics['accuracy'] * 100:.2f}%   "
        f"mask F1: {metrics['f1_mask'] * 100:.2f}%   AUC: {metrics['roc_auc']:.4f}   "
        f"threshold: {metrics['threshold']:.3f}"
    )
    print(f"Saved model   : {output}")
    print(f"Saved metadata: {info_path}")
    print(f"Saved report  : {report_path}")


if __name__ == "__main__":
    main()
