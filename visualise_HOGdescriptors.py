"""Visualize the manually implemented HOG descriptor.

This script does not call skimage.feature.hog or cv2.HOGDescriptor. It draws
one line per orientation bin in every cell; line brightness/length represents
the histogram value.

Example:
    python visualise_HOGdescriptors.py --image INRIA/train/images/example.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from OpenCV_HOG_Detector import HOGConfig, ManualHOG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize manual HOG cell histograms.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("hog_visualization.png"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def render_hog(histograms: np.ndarray, config: HOGConfig) -> np.ndarray:
    """Draw orientation histogram bins as centered lines inside every cell."""
    height = histograms.shape[0] * config.cell_size
    width = histograms.shape[1] * config.cell_size
    canvas = np.zeros((height, width), dtype=np.float32)
    bin_width = 180.0 / config.bins
    max_value = float(histograms.max())
    if max_value <= 0:
        return canvas

    for cell_y in range(histograms.shape[0]):
        for cell_x in range(histograms.shape[1]):
            center_x = cell_x * config.cell_size + config.cell_size / 2.0
            center_y = cell_y * config.cell_size + config.cell_size / 2.0
            for bin_index, value in enumerate(histograms[cell_y, cell_x]):
                strength = float(value / max_value)
                angle = np.radians((bin_index + 0.5) * bin_width)
                half_length = strength * config.cell_size * 0.45
                dx = np.cos(angle) * half_length
                dy = np.sin(angle) * half_length
                start = (int(round(center_x - dx)), int(round(center_y - dy)))
                end = (int(round(center_x + dx)), int(round(center_y + dy)))
                cv2.line(canvas, start, end, color=strength, thickness=1, lineType=cv2.LINE_AA)
    return canvas


def main() -> None:
    args = parse_args()
    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(args.image)

    config = HOGConfig()
    image = cv2.resize(image, (config.window_width, config.window_height))
    hog = ManualHOG(config)
    gray = hog.to_grayscale(image)
    gx, gy = hog.gradients(gray)
    magnitude, angle = hog.magnitude_and_orientation(gx, gy)
    histograms = hog.cell_histograms(magnitude, angle)
    descriptor = hog.normalize_blocks(histograms)
    visualization = render_hog(histograms, config)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(12, 5))
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("64x128 input")
    axes[1].imshow(gray, cmap="gray")
    axes[1].set_title("grayscale")
    axes[2].imshow(magnitude, cmap="magma")
    axes[2].set_title("gradient magnitude")
    axes[3].imshow(visualization, cmap="gray")
    axes[3].set_title(f"HOG cells ({descriptor.size} values)")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    print(f"descriptor_size={descriptor.size} output={args.output}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
