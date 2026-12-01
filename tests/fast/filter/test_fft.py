"""Tests for `functax.filter.fft_filter`. The fast tier: the SciPy and separable
oracles on NumPy input, the gap rule and validation.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.ndimage as ndi
from _harness import assert_matches_oracle

from functax import ValidationError
from functax.filter import (
    BOUNDARIES,
    correlate1d,
    fft_filter,
    gaussian_filter,
    gaussian_kernel,
)


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


KERNELS = {1: (5,), 2: (5, 3), 3: (3, 3, 5)}


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("shape", [(17,), (9, 11), (6, 7, 8)])
def test_matches_scipy_correlate(boundary: str, shape: tuple[int, ...]) -> None:
    x = _field(shape)
    kernel = _field(KERNELS[len(shape)], 1)
    actual = fft_filter(x, kernel, boundary=boundary, cval=0.4)
    expected = ndi.correlate(x, kernel, mode=boundary, cval=0.4)
    assert_matches_oracle(actual, expected, rtol=1e-10, atol=1e-10)


def test_a_wide_kernel_on_a_short_padded_axis_matches_scipy() -> None:
    x = _field((5, 12))
    kernel = _field((9, 3), 2)
    for boundary in ("reflect", "mirror", "nearest", "constant"):
        actual = fft_filter(x, kernel, boundary=boundary)
        expected = ndi.correlate(x, kernel, mode=boundary)
        assert_matches_oracle(actual, expected, rtol=1e-10, atol=1e-10)


def test_mixed_boundaries_and_a_subset_of_axes_match_scipy() -> None:
    x = _field((6, 7, 9))
    kernel = _field((5, 3), 3)
    # filter axes (2, 0): the kernel's first axis runs along axis 2
    actual = fft_filter(x, kernel, axes=(2, 0), boundary=("wrap", "nearest"))
    padded = np.pad(x, [(0, 0), (0, 0), (2, 2)], mode="wrap")
    padded = np.pad(padded, [(1, 1), (0, 0), (0, 0)], mode="edge")
    full = np.transpose(kernel)[:, np.newaxis, :]
    expected = ndi.correlate(padded, full, mode="constant")[1:-1, :, 2:-2]
    assert_matches_oracle(actual, expected, rtol=1e-10, atol=1e-10)


def test_a_separable_kernel_equals_correlate1d_per_axis() -> None:
    x = _field((10, 12))
    a, b = gaussian_kernel(1.0), _field((5,), 4)
    expected = correlate1d(
        correlate1d(x, a, axis=0, boundary="mirror"), b, axis=1, boundary="mirror"
    )
    actual = fft_filter(x, np.multiply.outer(a, b), boundary="mirror")
    assert_matches_oracle(actual, expected, rtol=1e-10, atol=1e-10)


def test_a_delta_kernel_is_the_identity_and_dtype_follows_x() -> None:
    x = _field((8, 9)).astype(np.float32)
    delta = np.zeros((5, 3))
    delta[2, 1] = 1.0
    y = fft_filter(x, delta)
    assert y.dtype == np.float32
    np.testing.assert_allclose(y, x, atol=1e-5)


def test_the_mask_rule_matches_the_masked_gaussian() -> None:
    x = _field((12, 12))
    mask = _field((12, 12), 5) > -0.5
    kernel = np.multiply.outer(gaussian_kernel(1.0), gaussian_kernel(1.0))
    actual = fft_filter(x, kernel, mask=mask)
    expected = gaussian_filter(x, 1.0, mask=mask)
    assert_matches_oracle(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: fft_filter(np.ones((4, 4)), np.ones(3)), "'kernel'"),
        (lambda: fft_filter(np.ones(6), np.ones(4)), "'kernel'"),
        (lambda: fft_filter(np.ones(3), np.ones(5), boundary="wrap"), "'kernel'"),
        (lambda: fft_filter(np.ones(5), np.ones(3), boundary="zero"), "'boundary'"),
    ],
)
def test_bad_arguments_raise(call, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        call()
