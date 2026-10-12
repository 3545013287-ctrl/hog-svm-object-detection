"""Teaching implementation of an object detector using HOG + linear SVM.

The important algorithms are implemented explicitly with NumPy:

1. HOG: grayscale conversion, gradients, orientation histograms, block
   normalization, and descriptor concatenation.
2. Linear SVM: decision function, hinge loss, and mini-batch gradient descent.
3. Detection: image pyramid, sliding window, and non-maximum suppression.

OpenCV is only used for image/video I/O, resizing, drawing, and display. This
file does not call cv2.HOGDescriptor, cv2.ml.SVM, scikit-image HOG, or sklearn
SVM, so students can read the complete core algorithm.

Examples:

    python OpenCV_HOG_Detector.py train \
        --positive-dir data/positive --negative-dir data/negative \
        --model hog_svm_model.npz

    python OpenCV_HOG_Detector.py image \
        --model hog_svm_model.npz --image test.jpg --output result.jpg

    python OpenCV_HOG_Detector.py webcam --model hog_svm_model.npz
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class HOGConfig:
    """Parameters that determine the HOG descriptor shape."""

    window_width: int = 64
    window_height: int = 128
    cell_size: int = 8
    block_cells: int = 2
    bins: int = 9
    epsilon: float = 1e-6
    clip_value: float = 0.2

    @property
    def descriptor_size(self) -> int:
        cells_x = self.window_width // self.cell_size
        cells_y = self.window_height // self.cell_size
        blocks_x = cells_x - self.block_cells + 1
        blocks_y = cells_y - self.block_cells + 1
        values_per_block = self.block_cells * self.block_cells * self.bins
        return blocks_x * blocks_y * values_per_block


class ManualHOG:
    """Histogram of Oriented Gradients implemented step by step."""

    def __init__(self, config: HOGConfig):
        self.config = config

    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Convert a BGR image to float grayscale without cv2.cvtColor."""
        if image.ndim == 2:
            gray = image.astype(np.float32)
        elif image.ndim == 3 and image.shape[2] >= 3:
            blue = image[:, :, 0].astype(np.float32)
            green = image[:, :, 1].astype(np.float32)
            red = image[:, :, 2].astype(np.float32)
            gray = 0.114 * blue + 0.587 * green + 0.299 * red
        else:
            raise ValueError(f"Unsupported image shape: {image.shape}")
        return gray / 255.0

    @staticmethod
    def gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Calculate central-difference gradients in x and y directions."""
        gx = np.zeros_like(gray, dtype=np.float32)
        gy = np.zeros_like(gray, dtype=np.float32)

        # For an interior pixel, compare its right/left and bottom/top values.
        gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
        gy[1:-1, :] = gray[2:, :] - gray[:-2, :]

        # At image borders only one neighbor is available.
        gx[:, 0] = gray[:, 1] - gray[:, 0]
        gx[:, -1] = gray[:, -1] - gray[:, -2]
        gy[0, :] = gray[1, :] - gray[0, :]
        gy[-1, :] = gray[-1, :] - gray[-2, :]
        return gx, gy

    @staticmethod
    def magnitude_and_orientation(gx: np.ndarray, gy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert x/y gradients into strength and unsigned angle."""
        magnitude = np.sqrt(gx * gx + gy * gy)
        angle = np.degrees(np.arctan2(gy, gx))
        # HOG treats opposite edge directions as the same, so use [0, 180).
        angle = np.mod(angle, 180.0)
        return magnitude, angle

    def cell_histograms(self, magnitude: np.ndarray, angle: np.ndarray) -> np.ndarray:
        """Build one orientation histogram for every spatial cell.

        Each pixel votes with its gradient magnitude. Its angle is interpolated
        between the two nearest orientation bins, avoiding hard bin boundaries.
        """
        cfg = self.config
        cells_y = magnitude.shape[0] // cfg.cell_size
        cells_x = magnitude.shape[1] // cfg.cell_size
        histograms = np.zeros((cells_y, cells_x, cfg.bins), dtype=np.float32)
        bin_width = 180.0 / cfg.bins

        for cell_y in range(cells_y):
            y1 = cell_y * cfg.cell_size
            y2 = y1 + cfg.cell_size
            for cell_x in range(cells_x):
                x1 = cell_x * cfg.cell_size
                x2 = x1 + cfg.cell_size
                cell_magnitude = magnitude[y1:y2, x1:x2].ravel()
                cell_angle = angle[y1:y2, x1:x2].ravel()

                # Example with 20-degree bins: angle 27 votes partly for the
                # 20-degree bin and partly for the 40-degree bin.
                fractional_bin = cell_angle / bin_width
                lower_bin = np.floor(fractional_bin).astype(np.int32) % cfg.bins
                upper_bin = (lower_bin + 1) % cfg.bins
                upper_weight = fractional_bin - np.floor(fractional_bin)
                lower_weight = 1.0 - upper_weight

                np.add.at(histograms[cell_y, cell_x], lower_bin, cell_magnitude * lower_weight)
                np.add.at(histograms[cell_y, cell_x], upper_bin, cell_magnitude * upper_weight)

        return histograms

    def normalize_blocks(self, histograms: np.ndarray) -> np.ndarray:
        """Normalize overlapping groups of cells with L2-Hys normalization."""
        cfg = self.config
        blocks_y = histograms.shape[0] - cfg.block_cells + 1
        blocks_x = histograms.shape[1] - cfg.block_cells + 1
        descriptor_parts = []

        for block_y in range(blocks_y):
            for block_x in range(blocks_x):
                block = histograms[
                    block_y : block_y + cfg.block_cells,
                    block_x : block_x + cfg.block_cells,
                    :,
                ].ravel()

                # First L2 normalization reduces sensitivity to illumination.
                block = block / np.sqrt(np.dot(block, block) + cfg.epsilon * cfg.epsilon)
                # Hys clipping prevents a few very strong gradients dominating.
                block = np.minimum(block, cfg.clip_value)
                # Normalize again after clipping.
                block = block / np.sqrt(np.dot(block, block) + cfg.epsilon * cfg.epsilon)
                descriptor_parts.append(block)

        return np.concatenate(descriptor_parts).astype(np.float32)

    def compute(self, image: np.ndarray) -> np.ndarray:
        """Return one fixed-length HOG feature vector for an image window."""
        cfg = self.config
        expected_shape = (cfg.window_height, cfg.window_width)
        if image.shape[:2] != expected_shape:
            image = cv2.resize(image, (cfg.window_width, cfg.window_height))

        gray = self.to_grayscale(image)
        gx, gy = self.gradients(gray)
        magnitude, angle = self.magnitude_and_orientation(gx, gy)
        histograms = self.cell_histograms(magnitude, angle)
        descriptor = self.normalize_blocks(histograms)

        if descriptor.size != cfg.descriptor_size:
            raise RuntimeError(
                f"Unexpected HOG size {descriptor.size}; expected {cfg.descriptor_size}"
            )
        return descriptor


class ManualLinearSVM:
    """Binary linear SVM trained with mini-batch gradient descent.

    Labels must be -1 for negative samples and +1 for positive samples.

    Objective:
        0.5 * ||w||^2 + C * mean(max(0, 1 - y * (w @ x + b)))
    """

    def __init__(self, feature_count: int):
        self.weights = np.zeros(feature_count, dtype=np.float32)
        self.bias = 0.0

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float32)
        return features @ self.weights + self.bias

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(features) >= 0.0, 1, -1)

    @staticmethod
    def hinge_loss(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, 1.0 - labels * scores)

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        epochs: int = 40,
        learning_rate: float = 0.01,
        regularization_c: float = 1.0,
        batch_size: int = 32,
        seed: int = 42,
    ) -> None:
        features = np.asarray(features, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.float32)
        rng = np.random.default_rng(seed)

        for epoch in range(1, epochs + 1):
            indices = rng.permutation(len(features))
            epoch_hinge = 0.0

            for start in range(0, len(indices), batch_size):
                batch_indices = indices[start : start + batch_size]
                x_batch = features[batch_indices]
                y_batch = labels[batch_indices]
                scores = self.decision_function(x_batch)
                losses = self.hinge_loss(scores, y_batch)
                active = losses > 0.0

                # Derivative of 0.5 * ||w||^2 is w.
                gradient_w = self.weights.copy()
                gradient_b = 0.0

                # Only samples inside the margin contribute hinge gradients.
                if np.any(active):
                    gradient_w -= regularization_c * np.sum(
                        y_batch[active, None] * x_batch[active], axis=0
                    ) / len(x_batch)
                    gradient_b -= regularization_c * float(np.sum(y_batch[active])) / len(x_batch)

                # A decreasing rate makes later updates more stable.
                rate = learning_rate / (1.0 + 0.02 * (epoch - 1))
                self.weights -= rate * gradient_w
                self.bias -= rate * gradient_b
                epoch_hinge += float(np.sum(losses))

            scores = self.decision_function(features)
            accuracy = float(np.mean(np.where(scores >= 0, 1, -1) == labels))
            objective = 0.5 * float(np.dot(self.weights, self.weights))
            objective += regularization_c * epoch_hinge / len(features)
            print(f"epoch={epoch:03d} objective={objective:.5f} train_acc={accuracy:.4f}")

    def save(self, path: Path, config: HOGConfig) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            weights=self.weights,
            bias=np.float32(self.bias),
            window_width=config.window_width,
            window_height=config.window_height,
            cell_size=config.cell_size,
            block_cells=config.block_cells,
            bins=config.bins,
            epsilon=config.epsilon,
            clip_value=config.clip_value,
        )

    @classmethod
    def load(cls, path: Path) -> tuple["ManualLinearSVM", HOGConfig]:
        data = np.load(path)
        config = HOGConfig(
            window_width=int(data["window_width"]),
            window_height=int(data["window_height"]),
            cell_size=int(data["cell_size"]),
            block_cells=int(data["block_cells"]),
            bins=int(data["bins"]),
            epsilon=float(data["epsilon"]),
            clip_value=float(data["clip_value"]),
        )
        model = cls(len(data["weights"]))
        model.weights = data["weights"].astype(np.float32)
        model.bias = float(data["bias"])
        return model, config


def image_paths(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def extract_dataset(folder: Path, label: int, hog: ManualHOG) -> tuple[list[np.ndarray], list[int]]:
    features = []
    labels = []
    paths = image_paths(folder)
    for index, path in enumerate(paths, start=1):
        image = cv2.imread(str(path))
        if image is None:
            print(f"warning: unable to read {path}")
            continue
        features.append(hog.compute(image))
        labels.append(label)
        if index % 100 == 0 or index == len(paths):
            print(f"{folder.name}: extracted {index}/{len(paths)}")
    return features, labels


def train_test_split(
    features: np.ndarray, labels: np.ndarray, test_ratio: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Small replacement for sklearn train_test_split."""
    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []
    for label in (-1, 1):
        class_indices = np.flatnonzero(labels == label)
        class_indices = rng.permutation(class_indices)
        test_count = max(1, int(round(len(class_indices) * test_ratio)))
        test_indices.extend(class_indices[:test_count])
        train_indices.extend(class_indices[test_count:])
    return (
        features[train_indices],
        features[test_indices],
        labels[train_indices],
        labels[test_indices],
    )


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> None:
    for class_label, class_name in [(-1, "negative"), (1, "positive")]:
        true_positive = int(np.sum((labels == class_label) & (predictions == class_label)))
        false_positive = int(np.sum((labels != class_label) & (predictions == class_label)))
        false_negative = int(np.sum((labels == class_label) & (predictions != class_label)))
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        print(f"{class_name}: precision={precision:.4f} recall={recall:.4f}")
    print(f"accuracy={np.mean(labels == predictions):.4f}")


def image_pyramid(image: np.ndarray, downscale: float) -> Iterator[tuple[np.ndarray, float]]:
    """Yield progressively smaller images and their scale relative to original."""
    current = image
    scale_to_original = 1.0
    while True:
        yield current, scale_to_original
        new_width = int(current.shape[1] / downscale)
        new_height = int(current.shape[0] / downscale)
        if new_width < 1 or new_height < 1:
            break
        current = cv2.resize(current, (new_width, new_height))
        scale_to_original *= downscale


def sliding_windows(
    image: np.ndarray, window_width: int, window_height: int, step: int
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield every complete window in an image."""
    max_y = image.shape[0] - window_height
    max_x = image.shape[1] - window_width
    if max_y < 0 or max_x < 0:
        return
    for y in range(0, max_y + 1, step):
        for x in range(0, max_x + 1, step):
            yield x, y, image[y : y + window_height, x : x + window_width]


def intersection_over_union(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return intersection / max(1e-6, area_a + area_b - intersection)


def non_maximum_suppression(
    boxes: np.ndarray, scores: np.ndarray, iou_threshold: float
) -> list[int]:
    """Keep high-score boxes and remove strongly overlapping lower-score boxes."""
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order):
        current = int(order[0])
        keep.append(current)
        remaining = []
        for index in order[1:]:
            if intersection_over_union(boxes[current], boxes[index]) <= iou_threshold:
                remaining.append(index)
        order = np.asarray(remaining, dtype=np.int64)
    return keep


def detect(
    image: np.ndarray,
    hog: ManualHOG,
    svm: ManualLinearSVM,
    *,
    step: int,
    downscale: float,
    score_threshold: float,
    nms_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect objects with a multi-scale sliding window."""
    cfg = hog.config
    boxes = []
    scores = []

    for level_image, scale in image_pyramid(image, downscale):
        if level_image.shape[1] < cfg.window_width or level_image.shape[0] < cfg.window_height:
            break
        for x, y, window in sliding_windows(
            level_image, cfg.window_width, cfg.window_height, step
        ):
            feature = hog.compute(window)
            score = float(svm.decision_function(feature))
            if score >= score_threshold:
                x1 = int(round(x * scale))
                y1 = int(round(y * scale))
                x2 = int(round((x + cfg.window_width) * scale))
                y2 = int(round((y + cfg.window_height) * scale))
                boxes.append([x1, y1, x2, y2])
                scores.append(score)

    boxes_array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores_array = np.asarray(scores, dtype=np.float32)
    keep = non_maximum_suppression(boxes_array, scores_array, nms_threshold)
    return boxes_array[keep].astype(np.int32), scores_array[keep]


def draw_detections(image: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
    result = image.copy()
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            result,
            f"{score:.2f}",
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return result


def add_detection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", type=Path, default=Path("hog_svm_model.npz"))
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--downscale", type=float, default=1.25)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--nms-threshold", type=float, default=0.3)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manual HOG + linear SVM teaching detector.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train HOG + linear SVM.")
    train_parser.add_argument("--positive-dir", type=Path, required=True)
    train_parser.add_argument("--negative-dir", type=Path, required=True)
    train_parser.add_argument("--model", type=Path, default=Path("hog_svm_model.npz"))
    train_parser.add_argument("--epochs", type=int, default=40)
    train_parser.add_argument("--lr", type=float, default=0.01)
    train_parser.add_argument("--c", type=float, default=1.0)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--test-ratio", type=float, default=0.2)
    train_parser.add_argument("--seed", type=int, default=42)

    image_parser = subparsers.add_parser("image", help="Detect objects in one image.")
    add_detection_arguments(image_parser)
    image_parser.add_argument("--image", type=Path, required=True)
    image_parser.add_argument("--output", type=Path, default=Path("hog_detection.jpg"))
    image_parser.add_argument("--show", action="store_true")

    webcam_parser = subparsers.add_parser("webcam", help="Run detector on webcam frames.")
    add_detection_arguments(webcam_parser)
    webcam_parser.add_argument("--camera", type=int, default=0)
    webcam_parser.add_argument("--frame-width", type=int, default=320)

    return parser


def train_command(args: argparse.Namespace) -> None:
    config = HOGConfig()
    hog = ManualHOG(config)
    positive_features, positive_labels = extract_dataset(args.positive_dir, 1, hog)
    negative_features, negative_labels = extract_dataset(args.negative_dir, -1, hog)
    features = np.asarray(positive_features + negative_features, dtype=np.float32)
    labels = np.asarray(positive_labels + negative_labels, dtype=np.float32)
    if len(positive_features) < 2 or len(negative_features) < 2:
        raise ValueError("Training requires at least two readable positive and negative images.")

    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, args.test_ratio, args.seed
    )
    print(
        f"positive={len(positive_features)} negative={len(negative_features)} "
        f"feature_size={features.shape[1]} train={len(train_x)} test={len(test_x)}"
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
    print("test metrics:")
    classification_metrics(test_y, svm.predict(test_x))
    svm.save(args.model, config)
    print(f"model saved to: {args.model}")


def image_command(args: argparse.Namespace) -> None:
    svm, config = ManualLinearSVM.load(args.model)
    hog = ManualHOG(config)
    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(args.image)
    boxes, scores = detect(
        image,
        hog,
        svm,
        step=args.step,
        downscale=args.downscale,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
    )
    result = draw_detections(image, boxes, scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), result)
    print(f"detections={len(boxes)} output={args.output}")
    if args.show:
        cv2.imshow("Manual HOG + SVM", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def webcam_command(args: argparse.Namespace) -> None:
    svm, config = ManualLinearSVM.load(args.model)
    hog = ManualHOG(config)
    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera {args.camera}")

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if args.frame_width > 0 and frame.shape[1] != args.frame_width:
            height = int(round(frame.shape[0] * args.frame_width / frame.shape[1]))
            frame = cv2.resize(frame, (args.frame_width, height))
        boxes, scores = detect(
            frame,
            hog,
            svm,
            step=args.step,
            downscale=args.downscale,
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
        )
        cv2.imshow("Manual HOG + SVM - press q to quit", draw_detections(frame, boxes, scores))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        train_command(args)
    elif args.command == "image":
        image_command(args)
    elif args.command == "webcam":
        webcam_command(args)


if __name__ == "__main__":
    main()
