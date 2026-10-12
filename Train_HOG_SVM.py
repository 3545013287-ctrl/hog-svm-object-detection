"""Train the manual HOG + linear SVM detector on the YOLO-format INRIA set.

Positive samples are cropped from YOLO person boxes. Negative samples are
random 64x128-aspect windows whose IoU with every person box is below a
threshold. HOG and SVM are implemented in OpenCV_HOG_Detector.py.

Example:
    python Train_HOG_SVM.py --dataset INRIA --model hog_svm_model.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from OpenCV_HOG_Detector import (
    HOGConfig,
    ManualHOG,
    ManualLinearSVM,
    classification_metrics,
    image_paths,
    intersection_over_union,
    train_test_split,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train manual HOG + SVM on YOLO-format INRIA.")
    parser.add_argument("--dataset", type=Path, default=Path("INRIA"))
    parser.add_argument("--split", choices=["train", "valid"], default="train")
    parser.add_argument("--model", type=Path, default=Path("hog_svm_model.npz"))
    parser.add_argument("--negatives-per-image", type=int, default=3)
    parser.add_argument("--negative-iou", type=float, default=0.05)
    parser.add_argument("--positive-padding", type=float, default=0.08)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=0, help="0 uses every image.")
    return parser.parse_args()


def read_yolo_boxes(label_path: Path, image_width: int, image_height: int) -> list[np.ndarray]:
    """Convert normalized YOLO x-center/y-center/width/height to xyxy pixels."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line_number, line in enumerate(label_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}")
        _, xc, yc, width, height = map(float, parts)
        x1 = (xc - width / 2.0) * image_width
        y1 = (yc - height / 2.0) * image_height
        x2 = (xc + width / 2.0) * image_width
        y2 = (yc + height / 2.0) * image_height
        boxes.append(np.array([x1, y1, x2, y2], dtype=np.float32))
    return boxes


def crop_with_padding(image: np.ndarray, box: np.ndarray, padding: float) -> np.ndarray:
    """Crop a positive person box with a little surrounding context."""
    image_height, image_width = image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    x1 = max(0, int(np.floor(x1 - pad_x)))
    y1 = max(0, int(np.floor(y1 - pad_y)))
    x2 = min(image_width, int(np.ceil(x2 + pad_x)))
    y2 = min(image_height, int(np.ceil(y2 + pad_y)))
    return image[y1:y2, x1:x2]


def random_negative_crops(
    image: np.ndarray,
    person_boxes: list[np.ndarray],
    config: HOGConfig,
    count: int,
    max_iou: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Sample background windows that do not overlap annotated people."""
    image_height, image_width = image.shape[:2]
    crops = []
    attempts = 0
    max_attempts = max(100, count * 100)

    while len(crops) < count and attempts < max_attempts:
        attempts += 1
        # Random scale teaches the classifier backgrounds at several sizes.
        scale = float(rng.uniform(1.0, 3.0))
        width = min(image_width, max(config.window_width, int(config.window_width * scale)))
        height = min(image_height, max(config.window_height, int(config.window_height * scale)))
        if width > image_width or height > image_height:
            continue
        x1 = int(rng.integers(0, image_width - width + 1))
        y1 = int(rng.integers(0, image_height - height + 1))
        candidate = np.array([x1, y1, x1 + width, y1 + height], dtype=np.float32)
        if any(intersection_over_union(candidate, box) > max_iou for box in person_boxes):
            continue
        crops.append(image[y1 : y1 + height, x1 : x1 + width])

    return crops


def build_training_samples(args: argparse.Namespace, hog: ManualHOG) -> tuple[np.ndarray, np.ndarray]:
    image_dir = args.dataset / args.split / "images"
    label_dir = args.dataset / args.split / "labels"
    paths = image_paths(image_dir)
    if args.max_images > 0:
        paths = paths[: args.max_images]
    if not paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    rng = np.random.default_rng(args.seed)
    features = []
    labels = []
    positive_count = 0
    negative_count = 0

    for index, image_path in enumerate(paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"warning: unable to read {image_path}")
            continue
        boxes = read_yolo_boxes(label_dir / f"{image_path.stem}.txt", image.shape[1], image.shape[0])

        for box in boxes:
            crop = crop_with_padding(image, box, args.positive_padding)
            if crop.size == 0:
                continue
            features.append(hog.compute(crop))
            labels.append(1)
            positive_count += 1

        for crop in random_negative_crops(
            image,
            boxes,
            hog.config,
            args.negatives_per_image,
            args.negative_iou,
            rng,
        ):
            features.append(hog.compute(crop))
            labels.append(-1)
            negative_count += 1

        if index % 50 == 0 or index == len(paths):
            print(
                f"images={index}/{len(paths)} positives={positive_count} "
                f"negatives={negative_count}"
            )

    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.float32)


def main() -> None:
    args = parse_args()
    config = HOGConfig()
    hog = ManualHOG(config)
    features, labels = build_training_samples(args, hog)
    if np.sum(labels == 1) < 2 or np.sum(labels == -1) < 2:
        raise ValueError("Need at least two positive and two negative samples.")

    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, args.test_ratio, args.seed
    )
    print(
        f"features={features.shape} positive={np.sum(labels == 1)} "
        f"negative={np.sum(labels == -1)} train={len(train_x)} test={len(test_x)}"
    )

    svm = ManualLinearSVM(config.descriptor_size)
    svm.fit(
        train_x,
        train_y,
        epochs=args.epochs,
        learning_rate=args.lr,
        regularization_c=args.c,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print("held-out window classification metrics:")
    classification_metrics(test_y, svm.predict(test_x))
    svm.save(args.model, config)
    print(f"model saved to: {args.model}")


if __name__ == "__main__":
    main()
