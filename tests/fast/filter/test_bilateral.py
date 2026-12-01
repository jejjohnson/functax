"""Tests for `functax.filter.bilateral_filter`. The fast tier: the Gaussian limit,
a step edge, a brute-force loop, the gap rule and validation.
"""

from __future__ import annotations

import itertools

import hypothesis.strategies as st
import numpy as np
import pytest
from _harness import assert_matches_oracle
from hypothesis import given, settings

from functax import ValidationError
from functax.filter import (
    BOUNDARIES,
    bilateral_filter,
    gaussian_filter,
    sliding_windows,
)


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


def _brute_force(
    x: np.ndarray, guide: np.ndarray, sigma_s: float, sigma_r: float, radius: int
) -> np.ndarray:
    """The double loop over p and q on a 2-D field with "nearest" edges."""
    rows, cols = x.shape
    y = np.empty_like(x)
    for i, j in itertools.product(range(rows), range(cols)):
        numerator = denominator = 0.0
        for di, dj in itertools.product(range(-radius, radius + 1), repeat=2):
            row = min(max(i + di, 0), rows - 1)
            col = min(max(j + dj, 0), cols - 1)
            spatial = np.exp(-(di * di + dj * dj) / (2 * sigma_s**2))
            difference = guide[..., row, col] - guide[..., i, j]
            value_range = np.exp(-np.sum(difference**2) / (2 * sigma_r**2))
            numerator += spatial * value_range * x[row, col]
            denominator += spatial * value_range
        y[i, j] = numerator / denominator
    return y


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("shape", [(15,), (7, 9), (4, 5, 6)])
def test_the_gaussian_limit(boundary: str, shape: tuple[int, ...]) -> None:
    x = _field(shape)
    actual = bilateral_filter(
        x, sigma_space=1.2, sigma_range=1e12, truncate=2.0, boundary=boundary, cval=0.3
    )
    expected = gaussian_filter(x, 1.2, truncate=2.0, boundary=boundary, cval=0.3)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_the_masked_gaussian_limit() -> None:
    x = _field((9, 9))
    mask = _field((9, 9), 3) > -0.3
    actual = bilateral_filter(x, sigma_space=1.0, sigma_range=1e12, mask=mask)
    expected = gaussian_filter(x, 1.0, truncate=2.0, mask=mask)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_matches_a_brute_force_loop() -> None:
    x = _field((6, 7))
    actual = bilateral_filter(x, sigma_space=1.0, sigma_range=0.5, boundary="nearest")
    expected = _brute_force(x, x, 1.0, 0.5, radius=2)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_the_joint_form_matches_a_brute_force_loop() -> None:
    x = _field((6, 7))
    guide = _field((3, 6, 7), 1)
    actual = bilateral_filter(
        x, sigma_space=(1.0, 1.0), sigma_range=0.8, guide=guide, boundary="nearest"
    )
    expected = _brute_force(x, guide, 1.0, 0.8, radius=2)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_a_step_edge_is_kept() -> None:
    rng = np.random.default_rng(0)
    step = np.repeat([0.0, 5.0], 20) + 0.01 * rng.normal(size=40)
    sharp = bilateral_filter(step, sigma_space=3.0, sigma_range=0.1)
    assert np.abs(sharp[:20] - step[:20].mean()).max() < 0.1
    assert np.abs(sharp[20:] - step[20:].mean()).max() < 0.1
    blurred = gaussian_filter(step, 3.0)
    assert np.abs(blurred[18] - step[:20].mean()) > 0.5


def test_constants_are_preserved() -> None:
    for boundary in BOUNDARIES:
        y = bilateral_filter(
            np.full((6, 6), 3.0),
            sigma_space=1.0,
            sigma_range=0.5,
            boundary=boundary,
            cval=3.0,
        )
        np.testing.assert_allclose(y, 3.0, rtol=1e-14)


def test_an_invalid_centre_is_filled_from_its_neighbours() -> None:
    x = np.array([1.0, 1.0, np.nan, 1.0, 1.0, 9.0, 9.0])
    y = bilateral_filter(x, sigma_space=1.0, sigma_range=0.5)
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y[2], 1.0, rtol=1e-6)


def test_no_valid_neighbour_gives_nan() -> None:
    x = np.array([1.0, np.nan, np.nan, np.nan, np.nan, np.nan, 1.0])
    y = bilateral_filter(x, sigma_space=0.5, sigma_range=1.0)
    assert np.isnan(y[3])


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 1000), sigma_range=st.floats(0.05, 5.0))
def test_the_output_lies_within_each_window(seed: int, sigma_range: float) -> None:
    x = _field((14,), seed)
    y = bilateral_filter(x, sigma_space=1.0, sigma_range=sigma_range)
    windows = sliding_windows(x, 5)
    assert (windows.min(axis=-1) - 1e-12 <= y).all()
    assert (y <= windows.max(axis=-1) + 1e-12).all()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"sigma_space": 0.0, "sigma_range": 1.0}, "'sigma_space'"),
        ({"sigma_space": 1.0, "sigma_range": 0.0}, "'sigma_range'"),
        ({"sigma_space": 1.0, "sigma_range": 1.0, "guide": np.ones(4)}, "'guide'"),
        ({"sigma_space": 1.0, "sigma_range": 1.0, "mask": np.ones(4, bool)}, "'mask'"),
        ({"sigma_space": (1.0, 1.0), "sigma_range": 1.0}, "'sigma_space'"),
    ],
)
def test_bad_arguments_raise(kwargs: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        bilateral_filter(np.ones(5), **kwargs)
