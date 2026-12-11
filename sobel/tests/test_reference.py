"""Tests for reference.py, the source of truth the FPGA is checked against.

Hand-computed cases, so a bug in the reference can't hide behind a
matching bug in the hardware.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reference  # noqa: E402


def test_flat_image_has_no_edges():
    assert not reference.sobel_reference(np.full((8, 8), 123, np.uint8)).any()


def test_small_vertical_step_exact_values():
    # Columns 0-3 = 10, columns 4-7 = 20. Only output columns 3 and 4 see
    # the step: Gx = (1 + 2 + 1) * (20 - 10) = 40, Gy = 0 -> 40.
    img = np.full((6, 8), 10, np.uint8)
    img[:, 4:] = 20
    out = reference.sobel_reference(img)
    expected = np.zeros_like(img)
    expected[1:-1, 3:5] = 40
    assert (out == expected).all()


def test_large_step_clamps_to_255():
    # Gx = 4 * (200 - 0) = 800 -> clamped to 255.
    img = np.zeros((6, 8), np.uint8)
    img[:, 4:] = 200
    out = reference.sobel_reference(img)
    assert out[2, 3] == 255 and out[2, 4] == 255


def test_single_pixel_neighbourhood():
    # One pixel of 50 at (3, 3). Each neighbour sees it at one kernel tap:
    #   side neighbours (weight 2 in one of Gx/Gy):   |G| = 100
    #   diagonal neighbours (weight 1 in both):       |Gx| + |Gy| = 50 + 50
    #   the pixel itself (centre tap is 0 in both):   0
    img = np.zeros((7, 7), np.uint8)
    img[3, 3] = 50
    out = reference.sobel_reference(img)
    expected = np.zeros_like(img)
    expected[2:5, 2:5] = 100
    expected[3, 3] = 0
    assert (out == expected).all()


def test_border_is_zero_and_input_untouched():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (16, 16), dtype=np.uint8)
    before = img.copy()
    out = reference.sobel_reference(img)
    assert (img == before).all()
    assert not out[0].any() and not out[-1].any()
    assert not out[:, 0].any() and not out[:, -1].any()
