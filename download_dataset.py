"""Download the public face-mask dataset used by this project.

The images come from the open-source Face-Mask-Detection repository
(https://github.com/chandrikadeb7/Face-Mask-Detection): 2,165 masked and
1,930 unmasked face crops (~163 MB). Git is used so only the dataset folder
is downloaded, and the script works offline afterwards.

Usage:
    python download_dataset.py
    python download_dataset.py --dest dataset --force
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = "https://github.com/chandrikadeb7/Face-Mask-Detection.git"
CLASSES = ("with_mask", "without_mask")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the face mask dataset.")
    parser.add_argument("--dest", type=Path, default=PROJECT_ROOT / "dataset")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--force", action="store_true", help="Replace existing class folders.")
    return parser.parse_args()


def run(command: list[str]) -> None:
    print("$", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    args = parse_args()
    destination = args.dest.resolve()

    if destination.exists():
        existing = [path for path in destination.iterdir() if path.is_dir()]
        if existing and not args.force:
            raise SystemExit(
                f"{destination} already exists and is not empty.\n"
                "Use --force to replace it, or delete the folder manually."
            )

    temp_root = Path(tempfile.mkdtemp(prefix="face_mask_dataset_"))
    clone_dir = temp_root / "repo"
    try:
        try:
            run(
                [
                    "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    args.repo, str(clone_dir),
                ]
            )
            run(["git", "-C", str(clone_dir), "sparse-checkout", "set", "dataset"])
        except FileNotFoundError:
            raise SystemExit(
                "Git is not installed. Install it from https://git-scm.com/downloads, "
                "or download the dataset manually from\n"
                "https://www.kaggle.com/datasets/omkargurav/face-mask-dataset"
            )
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"Git failed with exit code {exc.returncode}.")

        source = clone_dir / "dataset"
        if not source.is_dir():
            raise SystemExit("The repository was cloned but the dataset folder is missing.")

        destination.mkdir(parents=True, exist_ok=True)
        for class_name in CLASSES:
            source_class = source / class_name
            target_class = destination / class_name
            if not source_class.is_dir():
                raise SystemExit(f"Missing class folder in the repository: {class_name}")
            if target_class.exists() and args.force:
                shutil.rmtree(target_class)
            shutil.copytree(source_class, target_class, dirs_exist_ok=True)
            count = sum(1 for path in target_class.rglob("*") if path.is_file())
            print(f"  {class_name:14s} {count:5d} images")

        print(f"\nDataset ready at: {destination}")
        print("Train the model with:  python train_model.py --data-dir dataset")
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
