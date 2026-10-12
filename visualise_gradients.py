"""Visualize the gradient calculation used by the manual HOG implementation.

The four important gradient results are:
    gx        horizontal intensity change
    gy        vertical intensity change
    magnitude edge strength, sqrt(gx^2 + gy^2)
    angle     unsigned edge direction in [0, 180) degrees

Example:
    python3 visualise_gradients.py --image INRIA/test/images/example.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from OpenCV_HOG_Detector import HOGConfig, ManualHOG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize gradients used by manual HOG.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("gradient_visualization.png"))
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Use a non-GUI backend on servers unless the user explicitly requests a window.
    import matplotlib

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {args.image}")

    config = HOGConfig()
    image = cv2.resize(image, (config.window_width, config.window_height))
    hog = ManualHOG(config)

    gray = hog.to_grayscale(image)
    gx, gy = hog.gradients(gray)
    magnitude, angle = hog.magnitude_and_orientation(gx, gy)

    # Use the same symmetric range for gx and gy so their colors are comparable.
    gradient_limit = max(float(np.abs(gx).max()), float(np.abs(gy).max()), 1e-6)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(11, 8))

    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("64x128 input")

    axes[0, 1].imshow(gray, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 1].set_title("grayscale")

    gx_plot = axes[0, 2].imshow(
        gx, cmap="seismic", vmin=-gradient_limit, vmax=gradient_limit
    )
    axes[0, 2].set_title("x gradient (Gx)")
    fig.colorbar(gx_plot, ax=axes[0, 2], fraction=0.046, pad=0.04)

    gy_plot = axes[1, 0].imshow(
        gy, cmap="seismic", vmin=-gradient_limit, vmax=gradient_limit
    )
    axes[1, 0].set_title("y gradient (Gy)")
    fig.colorbar(gy_plot, ax=axes[1, 0], fraction=0.046, pad=0.04)

    magnitude_plot = axes[1, 1].imshow(magnitude, cmap="magma")
    axes[1, 1].set_title("gradient magnitude")
    fig.colorbar(magnitude_plot, ax=axes[1, 1], fraction=0.046, pad=0.04)

    angle_plot = axes[1, 2].imshow(angle, cmap="hsv", vmin=0.0, vmax=180.0)
    axes[1, 2].set_title("gradient direction (0-180 degrees)")
    fig.colorbar(angle_plot, ax=axes[1, 2], fraction=0.046, pad=0.04)

    for axis in axes.flat:
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    print(
        f"input_shape={image.shape} gx_range=({gx.min():.4f}, {gx.max():.4f}) "
        f"gy_range=({gy.min():.4f}, {gy.max():.4f}) "
        f"magnitude_max={magnitude.max():.4f} output={args.output}"
    )

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
