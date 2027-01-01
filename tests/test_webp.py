#!/usr/bin/env python3
"""
Tests for loading and saving WebP images.
"""

import numpy as np
import pytest

import npimage


@pytest.mark.parametrize('color', [(200, 60, 30), (200, 60, 30, 128)])
def test_color_round_trip(tmp_path, color):
    """
    RGB and RGBA images keep their shape, and their values apart from the
    small changes that lossy compression makes.
    """
    array = np.full((20, 40, len(color)), color, dtype=np.uint8)
    path = tmp_path / 'color.webp'

    npimage.save(array, path)
    loaded = npimage.load(path)

    assert loaded.shape == array.shape
    assert loaded.dtype == np.uint8
    assert np.abs(loaded.astype(int) - array.astype(int)).max() <= 5


def test_grayscale_loads_as_rgb(tmp_path):
    """
    WebP has no 1-channel format, so a grayscale image comes back as RGB.
    """
    array = np.full((20, 40), 120, dtype=np.uint8)
    path = tmp_path / 'gray.webp'

    npimage.save(array, path)
    loaded = npimage.load(path)

    assert loaded.shape == (20, 40, 3)
    assert np.abs(loaded.astype(int) - 120).max() <= 5
