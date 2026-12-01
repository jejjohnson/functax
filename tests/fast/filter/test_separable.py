"""Tests for the separable filters in `functax.filter`. The fast tier: SciPy
oracles on NumPy input, the gap rule, validation and small properties.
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
    box_kernel,
    correlate1d,
    gaussian_filter,
    gaussian_kernel,
    local_moments,
)


SHAPES = [(17,), (9, 11), (5, 6, 7)]


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("shape", SHAPES)
def test_correlate1d_matches_scipy(boundary: str, shape: tuple[int, ...]) -> None:
    x = _field(shape)
    weights = np.random.default_rng(1).normal(size=5)
    actual = correlate1d(x, weights, axis=0, boundary=boundary, cval=0.7)
    expected = ndi.correlate1d(x, weights, axis=0, mode=boundary, cval=0.7)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("shape", SHAPES)
def test_gaussian_filter_matches_scipy(boundary: str, shape: tuple[int, ...]) -> None:
    x = _field(shape)
    actual = gaussian_filter(x, 1.3, boundary=boundary, cval=-0.5)
    expected = ndi.gaussian_filter(x, 1.3, mode=boundary, cval=-0.5)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("shape", SHAPES)
def test_box_filter_matches_scipy(boundary: str, shape: tuple[int, ...]) -> None:
    x = _field(shape)
    actual = box_filter(x, 3, boundary=boundary, cval=0.25)
    expected = ndi.uniform_filter(x, 3, mode=boundary, cval=0.25)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_a_radius_wider_than_the_grid_matches_scipy() -> None:
    x = _field((4,))
    for boundary in BOUNDARIES:
        actual = gaussian_filter(x, 3.0, boundary=boundary)
        expected = ndi.gaussian_filter(x, 3.0, mode=boundary)
        assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_per_axis_widths_and_boundaries_match_scipy() -> None:
    x = _field((10, 12))
    actual = gaussian_filter(x, (0.8, 2.0), boundary=("nearest", "wrap"))
    expected = ndi.gaussian_filter(x, (0.8, 2.0), mode=("nearest", "wrap"))
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_axes_selects_the_filtered_axes() -> None:
    x = _field((6, 7, 8))
    actual = gaussian_filter(x, 1.0, axes=(-1, 0))
    expected = ndi.gaussian_filter(x, 1.0, axes=(2, 0))
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_gaussian_kernel_matches_scipy_radius_rule() -> None:
    for sigma in (0.3, 1.0, 2.7):
        kernel = gaussian_kernel(sigma, truncate=3.5)
        assert kernel.size == 2 * int(3.5 * sigma + 0.5) + 1
        np.testing.assert_allclose(kernel.sum(), 1.0, rtol=1e-15)
        np.testing.assert_allclose(kernel, kernel[::-1], rtol=0)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_constants_are_preserved(boundary: str) -> None:
    x = np.full((7, 9), 4.5)
    for y in (
        gaussian_filter(x, 1.2, boundary=boundary, cval=4.5),
        box_filter(x, 5, boundary=boundary, cval=4.5),
    ):
        np.testing.assert_allclose(y, 4.5, rtol=1e-14)


def test_wrap_commutes_with_roll() -> None:
    x = _field((20,))
    rolled = gaussian_filter(np.roll(x, 3), 2.0, boundary="wrap")
    np.testing.assert_allclose(
        rolled, np.roll(gaussian_filter(x, 2.0, boundary="wrap"), 3), rtol=1e-12
    )


@settings(max_examples=25, deadline=None)
@given(a=st.floats(-3.0, 3.0), b=st.floats(-3.0, 3.0))
def test_filters_are_linear(a: float, b: float) -> None:
    x, y = _field((12,), 0), _field((12,), 1)
    combined = gaussian_filter(a * x + b * y, 1.0)
    expected = a * gaussian_filter(x, 1.0) + b * gaussian_filter(y, 1.0)
    np.testing.assert_allclose(combined, expected, atol=1e-12)


def test_an_all_true_mask_gives_the_plain_filter() -> None:
    x = _field((8, 9))
    plain = gaussian_filter(x, 1.0)
    masked = gaussian_filter(x, 1.0, mask=np.ones(x.shape, dtype=bool))
    assert_matches_oracle(masked, plain, rtol=1e-12, atol=1e-12)


def test_garbage_under_the_mask_never_reaches_the_output() -> None:
    x = _field((9, 9))
    mask = np.ones(x.shape, dtype=bool)
    mask[4, 4] = False
    clean = gaussian_filter(x, 1.0, mask=mask)
    x[4, 4] = 1e30
    dirty = gaussian_filter(x, 1.0, mask=mask)
    np.testing.assert_array_equal(clean, dirty)


def test_nan_cells_count_as_masked() -> None:
    x = _field((9, 9))
    mask = np.ones(x.shape, dtype=bool)
    mask[2, 3] = False
    with_mask = box_filter(x, 3, mask=mask)
    x[2, 3] = np.nan
    with_nan = box_filter(x, 3)
    np.testing.assert_allclose(with_nan, with_mask, rtol=1e-14)
    assert np.isfinite(with_nan).all()


def test_the_masked_filter_is_the_ratio_of_two_filters() -> None:
    x = _field((10, 10))
    mask = _field((10, 10), 5) > 0.3
    actual = gaussian_filter(x, 1.0, mask=mask, boundary="mirror")
    weight = mask.astype(float)
    numerator = ndi.gaussian_filter(np.where(mask, x, 0.0), 1.0, mode="mirror")
    denominator = ndi.gaussian_filter(weight, 1.0, mode="mirror")
    assert_matches_oracle(actual, numerator / denominator, rtol=1e-12, atol=1e-12)


def test_min_weight_gives_nan_where_no_valid_neighbour() -> None:
    x = np.ones(9)
    mask = np.array([True, False, False, False, False, False, False, False, True])
    y = box_filter(x, 3, mask=mask)
    assert np.isnan(y[2:7]).all()
    np.testing.assert_allclose(y[[0, 1, 7, 8]], 1.0)


def test_the_output_keeps_the_input_dtype_and_namespace() -> None:
    x = np.ones((5, 5), dtype=np.float32)
    y = gaussian_filter(x, 1.0)
    assert isinstance(y, np.ndarray)
    assert y.dtype == np.float32


def test_local_moments_match_box_averages() -> None:
    x = _field((11, 13))
    mean, variance = local_moments(x, 5, boundary="nearest")
    expected_mean = ndi.uniform_filter(x, 5, mode="nearest")
    expected_var = ndi.uniform_filter(x * x, 5, mode="nearest") - expected_mean**2
    assert_matches_oracle(mean, expected_mean, rtol=1e-12, atol=1e-12)
    assert_matches_oracle(
        variance, np.maximum(expected_var, 0.0), rtol=1e-10, atol=1e-12
    )
    assert (variance >= 0.0).all()


def test_local_moments_with_a_constant_edge() -> None:
    x = _field((15,))
    mean, variance = local_moments(x, 3, boundary="constant", cval=2.0)
    expected_mean = ndi.uniform_filter(x, 3, mode="constant", cval=2.0)
    second = ndi.uniform_filter(x * x, 3, mode="constant", cval=4.0)
    assert_matches_oracle(mean, expected_mean, rtol=1e-12, atol=1e-12)
    assert_matches_oracle(variance, second - expected_mean**2, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: box_kernel(4), "'size'"),
        (lambda: box_kernel(0), "'size'"),
        (lambda: gaussian_kernel(-1.0), "'sigma'"),
        (lambda: gaussian_kernel(1.0, truncate=float("nan")), "'truncate'"),
        (lambda: correlate1d(np.ones(5), np.ones(4)), "'weights'"),
        (lambda: correlate1d(np.ones(5), np.ones(3), axis=1), "'axes'"),
        (lambda: gaussian_filter(np.ones((3, 3)), 1.0, axes=(0, -2)), "'axes'"),
        (lambda: gaussian_filter(np.ones((3, 3)), (1.0, 2.0, 3.0)), "'sigma'"),
        (lambda: gaussian_filter(np.ones(3), 1.0, boundary="periodic"), "'boundary'"),
        (lambda: gaussian_filter(np.ones(3, dtype=int), 1.0), "'x'"),
        (lambda: box_filter(np.ones(3), 3, mask=np.ones(4, dtype=bool)), "'mask'"),
    ],
)
def test_bad_arguments_raise(call, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        call()
