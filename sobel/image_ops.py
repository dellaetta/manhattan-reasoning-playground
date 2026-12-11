"""OpenCV image handling for the Sobel workflow: load, prep, display.

All OpenCV code lives here (except the reference Sobel, which will live in
reference.py). Nothing in this file knows about the FPGA.
"""

from pathlib import Path

import cv2
import numpy as np

WIDTH = 128
HEIGHT = 128

# Windows are upscaled so 128 x 128 images are visible on screen.
# Nearest-neighbor keeps the real pixels sharp instead of blurring them.
DISPLAY_SCALE = 4


def load_image(path: Path) -> np.ndarray:
    """Load an image as BGR (OpenCV's default color order)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return img


def center_crop_square(img: np.ndarray) -> np.ndarray:
    """Crop the largest centered square, so resizing keeps the aspect ratio."""
    h, w = img.shape[:2]
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    return img[top:top + side, left:left + side]


def prep_for_fpga(img_bgr: np.ndarray) -> np.ndarray:
    """BGR image of any size -> HEIGHT x WIDTH uint8 grayscale."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    square = center_crop_square(gray)
    # INTER_AREA is the right filter for shrinking: it averages source
    # pixels instead of skipping them, so it doesn't add aliasing that
    # Sobel would pick up as false edges.
    small = cv2.resize(square, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return small.astype(np.uint8)


def show(windows: dict[str, np.ndarray]) -> None:
    """Open one window per image and wait for a key press.

    Small images (e.g. the 128 x 128 prepped/edge images) are upscaled by
    DISPLAY_SCALE for viewing; the data itself is untouched.
    """
    for title, img in windows.items():
        h, w = img.shape[:2]
        if max(h, w) <= WIDTH:
            img = cv2.resize(img, (w * DISPLAY_SCALE, h * DISPLAY_SCALE),
                             interpolation=cv2.INTER_NEAREST)
            title = f"{title} (shown x{DISPLAY_SCALE})"
        cv2.imshow(title, img)
    print("Press any key in an image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
