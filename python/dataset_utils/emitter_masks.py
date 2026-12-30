#!/usr/bin/env python3
"""Generate binary emitter masks from a dataset's linear HDR images."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np


DEFAULT_DATASET = Path.home() / "ValeDrive/phd/pbdr/datasets/synthetic/desk_lamp/desk_lamp"


def hdr_images(dataset: Path) -> list[Path]:
    images = dataset / "images"
    if (images / "exposure_0ev").is_dir():
        images = images / "exposure_0ev"
    return sorted(p for p in images.glob("*") if p.suffix.lower() in {".exr", ".hdr"})


def read_hdr_bgr(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Could not read HDR image {path}")
    return bgr


def emitter_mask(path: Path, threshold: float) -> np.ndarray:
    bgr = read_hdr_bgr(path)
    # Match the viewer's linear Rec. 709 luminance and ignore alpha.
    luminance = (bgr @ np.array([0.0722, 0.7152, 0.2126])).astype(np.float32)
    selected = np.isfinite(luminance) & (luminance >= threshold)
    return selected.astype(np.uint8) * 255


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--dataset-path", type=Path, default=DEFAULT_DATASET,
                        help="Dataset containing images/ (default: %(default)s)")
    parser.add_argument("--threshold", type=float, default=2000,
                        help="Minimum linear luminance for a white pixel (default: %(default)s)")
    args = parser.parse_args()
    if not np.isfinite(args.threshold):
        parser.error("--threshold must be finite")

    dataset = args.dataset_path.expanduser()
    sources = hdr_images(dataset)
    if not sources:
        parser.error(f"No EXR or HDR images found under {dataset / 'images'}")

    masks = dataset / "masks"
    masks.mkdir(exist_ok=True)
    for source in sources:
        output = masks / f"{source.stem}.png"
        if not cv2.imwrite(str(output), emitter_mask(source, args.threshold)):
            raise OSError(f"Could not write mask {output}")
    print(f"Saved {len(sources)} masks to {masks} (threshold {args.threshold:g})")


if __name__ == "__main__":
    main()
