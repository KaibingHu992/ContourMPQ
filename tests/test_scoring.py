import math

import numpy as np
import pytest

from contourmpq.scoring import SIZE, measure


def mask(*points):
    image = np.zeros((SIZE, SIZE), dtype=bool)
    for point in points:
        image[point] = True
    return image


def test_empty_and_full_masks():
    empty = mask()
    full = np.ones_like(empty)
    perfect = (1, 1, 1, 0, 0, 1, 1)
    no_match = (0, 0, 0, SIZE, SIZE, 0, 0)
    assert measure(empty, empty) == perfect
    assert measure(full, full) == pytest.approx(perfect)
    assert measure(empty, full) == no_match
    assert measure(full, empty) == no_match


@pytest.mark.parametrize(("offset", "bf1", "nsd"), [
    ((0, 2), 1, 1),
    ((0, 3), 0, 1),
    ((0, 4), 0, 0),
    ((2, 2), 0, 1),
])
def test_separated_pixels_measure_surface_tolerances(offset, bf1, nsd):
    dy, dx = offset
    first = mask((10, 10))
    second = mask((10 + dy, 10 + dx))
    distance = math.hypot(dy, dx)
    band_overlap = (7 - dy) * (7 - dx)
    assert measure(first, second) == pytest.approx((
        0, 0, bf1, distance, distance, nsd, band_overlap / (2 * 49 - band_overlap),
    ))


def test_partial_overlap_measures_all_seven_metrics():
    first = mask((10, 10), (10, 11))
    second = mask((10, 11), (10, 12))
    assert measure(first, second) == pytest.approx((0.5, 1 / 3, 1, 0.95, 0.5, 1, 7 / 9))
