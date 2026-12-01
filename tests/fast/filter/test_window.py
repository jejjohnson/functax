"""Tests for the sliding-window filters in `functax.filter`. The fast tier: SciPy
oracles on NumPy input, the NaN and mask rule, chunking and validation.
"""

from __future__ import annotations

import hypothesis.strategies as st
import numpy as np
import pytest
import scipy.ndimage as ndi
from _harness import assert_matches_oracle
from hypothesis import given, settings

from functax import ValidationError
from functax.filter import (
    BOUNDARIES,
    box_filter,
    median_filter,
    percentile_filter,
    sliding_windows,
    window_map,
)


SHAPES = [(17,), (9, 11), (5, 6, 7)]


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("shape", SHAPES)
def test_median_filter_matches_scipy(boundary: str, shape: tuple[int, ...]) -> None:
    x = _field(shape)
    actual = median_filter(x, 3, boundary=boundary, cval=0.2)
    expected = ndi.median_filter(x, size=3, mode=boundary, cval=0.2)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("q", [0.0, 25.0, 50.0, 75.0, 100.0])
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_percentile_filter_matches_scipy(q: float, boundary: str) -> None:
    # q (w − 1) / 100 is an integer for w = 9, where SciPy's rank rule agrees
    x = _field((8, 10))
    actual = percentile_filter(x, q, 3, boundary=boundary)
    expected = ndi.percentile_filter(x, q, size=3, mode=boundary)
    np.testing.assert_array_equal(actual, expected)


def test_percentile_interpolates_linearly() -> None:
    x = _field((20,))
    windows = sliding_windows(x, 5, boundary="mirror")
    actual = percentile_filter(x, 90.0, 5, boundary="mirror")
    np.testing.assert_allclose(
        actual, np.percentile(windows, 90.0, axis=-1), rtol=1e-14
    )


def test_per_axis_windows_and_a_subset_of_axes() -> None:
    x = _field((6, 7, 8))
    actual = median_filter(x, (5, 3), axes=(2, 0), boundary=("wrap", "nearest"))
    padded = np.pad(x, [(0, 0), (0, 0), (2, 2)], mode="wrap")
    padded = np.pad(padded, [(1, 1), (0, 0), (0, 0)], mode="edge")
    expected = ndi.median_filter(padded, size=(3, 1, 5))[1:-1, :, 2:-2]
    np.testing.assert_array_equal(actual, expected)


def test_window_map_mean_equals_box_filter() -> None:
    x = _field((9, 10))
    actual = window_map(lambda w: np.mean(w, axis=-1), x, (3, 5), boundary="mirror")
    expected = box_filter(x, (3, 5), boundary="mirror")
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_a_window_of_one_is_the_identity() -> None:
    x = _field((5, 6))
    np.testing.assert_array_equal(median_filter(x, 1), x)
    assert sliding_windows(x, 1).shape == (5, 6, 1)


def test_the_median_of_a_ramp_under_nearest_is_the_ramp() -> None:
    x = np.arange(10.0)
    np.testing.assert_array_equal(median_filter(x, 5, boundary="nearest"), x)


@pytest.mark.parametrize("chunk", [1, 3, 4, 100])
def test_chunking_gives_the_same_result(chunk: int) -> None:
    x = _field((10, 7))
    expected = median_filter(x, 3)
    np.testing.assert_array_equal(median_filter(x, 3, chunk=chunk), expected)


def test_masked_cells_are_skipped_and_empty_windows_are_nan() -> None:
    x = np.array([1.0, 2.0, 100.0, 3.0, 4.0, 5.0, 6.0])
    mask = np.array([True, True, False, True, False, False, False])
    y = median_filter(x, 3, mask=mask)
    np.testing.assert_allclose(y[:4], [1.0, 1.5, 2.5, 3.0])
    assert np.isnan(y[5:]).all()
    x[2] = np.nan
    np.testing.assert_array_equal(median_filter(x, 3, mask=mask), y)


def test_garbage_under_the_mask_stays_local() -> None:
    x = _field((9, 9))
    mask = np.ones(x.shape, dtype=bool)
    mask[4, 4] = False
    clean = median_filter(x, 3, mask=mask)
    x[4, 4] = 1e30
    np.testing.assert_array_equal(median_filter(x, 3, mask=mask), clean)


def test_the_output_keeps_the_input_dtype() -> None:
    x = np.ones((4, 4), dtype=np.float32)
    assert median_filter(x, 3).dtype == np.float32
    assert percentile_filter(x, 30.0, 3).dtype == np.float32


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 1000))
def test_the_median_lies_within_each_window(seed: int) -> None:
    x = _field((12,), seed)
    windows = sliding_windows(x, 5)
    y = median_filter(x, 5)
    assert (windows.min(axis=-1) <= y).all() and (y <= windows.max(axis=-1)).all()


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: median_filter(np.ones(5), 2), "'window'"),
        (lambda: median_filter(np.ones((3, 3)), (3, 3, 3)), "'window'"),
        (lambda: percentile_filter(np.ones(5), 101.0, 3), "'q'"),
        (lambda: median_filter(np.ones(5), 3, chunk=0), "'chunk'"),
        (lambda: median_filter(np.ones(5), 3, mask=np.ones(4, bool)), "'mask'"),
        (lambda: sliding_windows(np.ones(5), 3, boundary="periodic"), "'boundary'"),
    ],
)
def test_bad_arguments_raise(call, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        call()
