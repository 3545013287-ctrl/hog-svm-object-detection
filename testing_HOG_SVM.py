"""Run and optionally evaluate the manual HOG + SVM detector on INRIA images.

Example:
    python testing_HOG_SVM.py --dataset INRIA --split test \
        --model hog_svm_model.npz --max-images 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from OpenCV_HOG_Detector import (
    ManualHOG,
    ManualLinearSVM,
    detect,
    draw_detections,
    image_paths,
    intersection_over_union,
)
from Train_HOG_SVM import read_yolo_boxes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test manual HOG + SVM on INRIA.")
    parser.add_argument("--dataset", type=Path, default=Path("INRIA"))
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--model", type=Path, default=Path("hog_svm_model.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("hog_test_results"))
    parser.add_argument("--max-images", type=int, default=10, help="0 processes every image.")
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--downscale", type=float, default=1.25)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--nms-threshold", type=float, default=0.3)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def match_detections(
    boxes: np.ndarray, ground_truth: list[np.ndarray], iou_threshold: float
) -> tuple[int, int, int]:
    """Greedily match detections to ground truth and return TP, FP, FN."""
    matched_ground_truth = set()
    true_positive = 0
    false_positive = 0
    for box in boxes:
        best_index = -1
        best_iou = 0.0
        for index, target in enumerate(ground_truth):
            if index in matched_ground_truth:
                continue
            iou = intersection_over_union(box, target)
            if iou > best_iou:
                best_iou = iou
                best_index = index
        if best_index >= 0 and best_iou >= iou_threshold:
            matched_ground_truth.add(best_index)
            true_positive += 1
        else:
            false_positive += 1
    false_negative = len(ground_truth) - len(matched_ground_truth)
    return true_positive, false_positive, false_negative


def draw_ground_truth(image: np.ndarray, boxes: list[np.ndarray]) -> None:
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)


def main() -> None:
    args = parse_args()
    svm, config = ManualLinearSVM.load(args.model)
    hog = ManualHOG(config)
    image_dir = args.dataset / args.split / "images"
    label_dir = args.dataset / args.split / "labels"
    paths = image_paths(image_dir)
    if args.max_images > 0:
        paths = paths[: args.max_images]
    if not paths:
        raise FileNotFoundError(f"No images found in {image_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_tp = total_fp = total_fn = 0
    for index, image_path in enumerate(paths, start=1):
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"warning: unable to read {image_path}")
            continue
        targets = read_yolo_boxes(
            label_dir / f"{image_path.stem}.txt", image.shape[1], image.shape[0]
        )
        boxes, scores = detect(
            image,
            hog,
            svm,
            step=args.step,
            downscale=args.downscale,
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
        )
        tp, fp, fn = match_detections(boxes, targets, args.match_iou)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        result = draw_detections(image, boxes, scores)
        draw_ground_truth(result, targets)
        cv2.imwrite(str(args.output_dir / image_path.name), result)
        print(
            f"{index}/{len(paths)} {image_path.name}: detections={len(boxes)} "
            f"ground_truth={len(targets)} TP={tp} FP={fp} FN={fn}"
        )

        if args.show:
            cv2.imshow("green=detection, blue=ground truth", result)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break

    if args.show:
        cv2.destroyAllWindows()
    precision = total_tp / max(1, total_tp + total_fp)
    recall = total_tp / max(1, total_tp + total_fn)
    print(
        f"total: TP={total_tp} FP={total_fp} FN={total_fn} "
        f"precision={precision:.4f} recall={recall:.4f}"
    )


if __name__ == "__main__":
    main()
