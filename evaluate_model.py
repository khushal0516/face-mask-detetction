"""Evaluate a saved model on a stratified validation split.

Usage:
    python evaluate_model.py --data-dir dataset
    python evaluate_model.py --data-dir dataset --update-metadata
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from sklearn.metrics import classification_report
from tensorflow import keras

from train_model import evaluate, make_datasets

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained face mask model.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models" / "mask_detector.keras")
    parser.add_argument(
        "--metadata", type=Path, default=None,
        help="Metadata path (default: model_info.json next to the model).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--update-metadata", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")
    metadata_path = args.metadata or args.model.with_name("model_info.json")
    metadata = {}
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)

    img_size = int(metadata.get("img_size", 128))
    dataset_args = SimpleNamespace(
        data_dir=args.data_dir,
        img_size=img_size,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        seed=args.seed,
    )
    _, val_ds, class_names = make_datasets(dataset_args)
    mask_class_index = int(
        metadata.get(
            "mask_class_index",
            next(
                (index for index, name in enumerate(class_names) if "mask" in name and "without" not in name),
                0,
            ),
        )
    )

    print(f"Loading {args.model} ...")
    model = keras.models.load_model(args.model)
    metrics, y_true, y_score = evaluate(model, val_ds, class_names, mask_class_index)

    print(f"\nValidation samples : {metrics['validation_samples']}")
    print(f"Accuracy           : {metrics['accuracy'] * 100:.2f}%")
    print(f"Mask precision     : {metrics['precision_mask'] * 100:.2f}%")
    print(f"Mask recall        : {metrics['recall_mask'] * 100:.2f}%")
    print(f"Mask F1            : {metrics['f1_mask'] * 100:.2f}%")
    print(f"ROC AUC            : {metrics['roc_auc']:.4f}")
    print(f"Chosen threshold   : {metrics['threshold']:.3f}")
    print(f"Confusion matrix   : {metrics['confusion_matrix']} (rows=true [no mask, mask])")
    print("\nClassification report (chosen threshold):")
    print(
        classification_report(
            y_true,
            (y_score >= metrics["threshold"]).astype(int),
            labels=[0, 1],
            target_names=["without_mask", "with_mask"],
            zero_division=0,
        )
    )

    if args.update_metadata:
        metadata["validation"] = metrics
        metadata["mask_threshold"] = metrics["threshold"]
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        print(f"Updated metadata: {metadata_path}")

    report_path = args.model.parent / "evaluation_report.txt"
    report_path.write_text(
        "\n".join(
            [
                "Face Mask Detector - Evaluation",
                f"Model      : {args.model}",
                f"Threshold  : {metrics['threshold']:.3f}",
                f"Accuracy   : {metrics['accuracy'] * 100:.2f}%",
                f"Mask F1    : {metrics['f1_mask'] * 100:.2f}%",
                f"ROC AUC    : {metrics['roc_auc']:.4f}",
                f"Samples    : {metrics['validation_samples']}",
                f"Confusion  : {metrics['confusion_matrix']} (rows=true [no mask, mask])",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
