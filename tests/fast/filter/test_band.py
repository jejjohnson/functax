"""Tests for `functax.filter.band_pass`. The fast tier: the diagnostix and xrops
oracles on NumPy input, the identity and partition properties, the gap rule and
validation.

The two oracles are copied from the code ``band_pass`` replaces, so they run
without either library: ``_band_modes`` from diagnostix
``src/diagnostix/_src/skill/spectral.py`` (origin/main, 1 Dec 2026) and
``_bandpass`` from xrops ``metrics/_src/spectral.py`` in geotoolz, with the
xarray wrapping removed.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from _harness import assert_matches_oracle

from functax import ValidationError
from functax.filter import band_pass


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


def _diagnostix_band(
    x: np.ndarray, steps: tuple[float, float], lo: float, hi: float
) -> np.ndarray:
    """diagnostix ``band_rmse``'s filtered field of one band, last two axes."""
    ny, nx = x.shape[-2:]
    dy, dx = steps
    ky, kx = np.fft.fftfreq(ny, dy)[:, None], np.fft.rfftfreq(nx, dx)
    size = np.hypot(ky, kx)
    modes = (size >= lo) & (size < hi)
    z = np.fft.rfftn(x, axes=(-2, -1))
    kept = np.where(modes, z, np.zeros_like(z))
    return np.fft.irfftn(kept, s=(ny, nx), axes=(-2, -1))


def _xrops_bandpass(
    arr: np.ndarray,
    axes: tuple[int, ...],
    spacing: tuple[float, ...],
    lo: float,
    hi: float,
) -> np.ndarray:
    """xrops ``_bandpass`` on a bare array, ``axes`` increasing."""
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        fill = float(np.nanmean(arr)) if not np.all(nan_mask) else 0.0
        arr = np.where(nan_mask, fill, arr)
    freqs = [
        np.fft.fftfreq(arr.shape[a], d=d) for a, d in zip(axes, spacing, strict=True)
    ]
    grid = np.meshgrid(*freqs, indexing="ij")
    kmag = np.sqrt(sum(g**2 for g in grid))
    mask = (kmag >= lo) & (kmag < hi)
    shape = [1] * arr.ndim
    for a in axes:
        shape[a] = arr.shape[a]
    out = np.fft.ifftn(
        np.fft.fftn(arr, axes=axes) * mask.reshape(shape), axes=axes
    ).real
    if nan_mask.any():
        out = np.where(nan_mask, np.nan, out)
    return out


@pytest.mark.parametrize(("lo", "hi"), [(0.0, 0.1), (0.1, 0.25), (0.25, np.inf)])
def test_matches_diagnostix_band_modes(lo: float, hi: float) -> None:
    x = _field((3, 16, 20))
    actual = band_pass(x, (1.0, 0.5), lo, hi, axes=(-2, -1))
    expected = _diagnostix_band(x, (1.0, 0.5), lo, hi)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("lo", "hi"), [(0.0, 0.08), (0.08, 0.3), (0.3, np.inf)])
def test_matches_xrops_bandpass_on_any_axes(lo: float, hi: float) -> None:
    x = _field((9, 4, 12))
    actual = band_pass(x, (2.0, 0.5), lo, hi, axes=(2, 0))
    expected = _xrops_bandpass(x, (0, 2), (0.5, 2.0), lo, hi)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_nan_is_filled_with_the_mean_as_xrops_does() -> None:
    x = _field((12, 14))
    x[3:5, 6:9] = np.nan
    actual = band_pass(x, 1.0, 0.1, 0.4)
    expected = _xrops_bandpass(x, (0, 1), (1.0, 1.0), 0.1, 0.4)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)
    assert np.isnan(actual[3:5, 6:9]).all()


def test_a_mask_counts_as_nan() -> None:
    x = _field((12, 14))
    mask = np.ones(x.shape, dtype=bool)
    mask[2, 2:5] = False
    holed = np.where(mask, x, np.nan)
    assert_matches_oracle(
        band_pass(x, 1.0, 0.1, 0.4, mask=mask),
        band_pass(holed, 1.0, 0.1, 0.4),
        rtol=1e-12,
        atol=1e-12,
    )


def test_each_slice_is_filled_with_its_own_mean() -> None:
    x = _field((2, 10, 10))
    x[0, 1, 1] = np.nan
    y = band_pass(x, 1.0, 0.0, 0.2, axes=(1, 2))
    # the second map has no gap and is filtered as it is
    assert_matches_oracle(y[1], band_pass(x[1], 1.0, 0.0, 0.2), rtol=1e-12, atol=1e-12)


def test_every_mode_is_the_identity_and_bands_partition() -> None:
    x = _field((10, 11))
    assert_matches_oracle(band_pass(x, 0.3, 0.0, np.inf), x, rtol=1e-12, atol=1e-12)
    edges = [0.0, 0.3, 0.9, np.inf]
    parts = [band_pass(x, 0.3, lo, hi) for lo, hi in itertools.pairwise(edges)]
    assert_matches_oracle(sum(parts), x, rtol=1e-12, atol=1e-12)


def test_dtype_follows_x() -> None:
    x = _field((8, 8)).astype(np.float32)
    assert band_pass(x, 1.0, 0.0, 0.3).dtype == np.float32


@pytest.mark.parametrize(
    ("spacing", "lo", "hi"),
    [(0.0, 0.0, 1.0), (1.0, 0.5, 0.2), (1.0, -0.1, 0.2), (1.0, 2.0, 3.0)],
)
def test_rejects_a_bad_spacing_or_band(spacing: float, lo: float, hi: float) -> None:
    with pytest.raises(ValidationError):
        band_pass(_field((8, 8)), spacing, lo, hi)


def test_rejects_a_mask_of_the_wrong_shape() -> None:
    with pytest.raises(ValidationError, match="'mask'"):
        band_pass(_field((8, 8)), 1.0, 0.0, 0.3, mask=np.ones((8, 7), dtype=bool))
