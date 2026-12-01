"""Tests for `functax.transform` 2-D Morlet transform and its cone of influence.

The fast tier: xrops ``cwt2`` and ``build_coi_mask`` as oracles, a plane wave,
the cross-spectrum, and validation, on NumPy input. The xrops oracle is copied
from ``wavelets/_src/wavelet.py`` and ``wavelet_utils.py`` in geotoolz
(origin/main 1572e15d, 1 Dec 2026), with the xarray wrapping removed, so it runs
without xrops.
"""

from __future__ import annotations

import numpy as np
import pytest
from _harness import assert_matches_oracle
from scipy.fft import fft2, fftfreq, ifft2
from scipy.ndimage import distance_transform_edt

from functax import ValidationError
from functax.transform import (
    cone_of_influence_2d,
    cwt_2d,
    scale_to_wavenumber,
    wavelet_cross_spectrum_2d,
    wavenumber_to_scale,
)


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


def _xrops_cwt2(arr, dy, dx, scales, ntheta, x0, k0):
    """xrops ``cwt2`` on a bare (y, x) array without NaN."""
    ky = fftfreq(arr.shape[0], d=dy)
    kx = fftfreq(arr.shape[1], d=dx)
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    field_ft = fft2(arr)
    angles = np.linspace(0.0, np.pi, int(ntheta), endpoint=False)
    coeffs = np.empty((scales.size, angles.size, *arr.shape), dtype=np.complex128)
    for i, scale in enumerate(scales):
        for j, theta in enumerate(angles):
            sigma = scale * x0
            kc = k0 / sigma
            envelope = np.exp(
                -2.0
                * np.pi**2
                * sigma**2
                * (
                    (kx_grid - kc * np.cos(theta)) ** 2
                    + (ky_grid - kc * np.sin(theta)) ** 2
                )
            )
            kernel = 2.0 * np.pi * sigma**2 * envelope
            coeffs[i, j] = ifft2(field_ft * np.conj(kernel))
    return coeffs


def _xrops_coi(arr, dy, dx, scales, x0):
    """xrops ``build_coi_mask`` on a bare (y, x) array."""
    valid = np.isfinite(arr)
    yy, xx = np.indices(valid.shape, dtype=float)
    boundary = np.minimum.reduce(
        [
            yy * dy,
            (valid.shape[0] - 1 - yy) * dy,
            xx * dx,
            (valid.shape[1] - 1 - xx) * dx,
        ]
    )
    if valid.all():
        invalid = np.full(valid.shape, np.inf)
    else:
        invalid = distance_transform_edt(valid, sampling=(dy, dx))
    distance = np.minimum(boundary, invalid)
    return valid[None] & (distance[None] > scales[:, None, None] * x0)


def test_cwt_2d_equals_xrops_cwt2_up_to_its_amplitude() -> None:
    arr = _field((10, 14))
    dy, dx, x0, k0 = 0.7, 1.3, 2.0, 1.5
    scales = np.array([0.8, 1.6, 3.2])
    expected = _xrops_cwt2(arr, dy, dx, scales, 6, x0, k0)
    # xrops scales are in units of x₀ and its wavelet peaks at 2π (s x₀)²
    actual = cwt_2d(arr, (dy, dx), scales * x0, 6, k0=k0, periodic=True)
    amplitude = 2.0 * np.pi * (scales * x0) ** 2
    actual = actual * amplitude[:, None, None, None]
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_the_cone_with_reach_one_equals_xrops_with_gaps() -> None:
    arr = _field((18, 22))
    arr[6:9, 10:13] = np.nan
    arr[0, 21] = np.nan
    dy, dx, x0 = 0.7, 1.3, 1.1
    # these scales put no cell exactly at d = s x₀, where xrops's > and the ≥ differ
    scales = np.array([0.9, 1.7, 3.3])
    expected = _xrops_coi(arr, dy, dx, scales, x0)
    actual = cone_of_influence_2d(~np.isnan(arr), (dy, dx), scales * x0, reach=1.0)
    np.testing.assert_array_equal(actual, expected)


def test_the_default_cone_is_sqrt_two_and_keeps_the_gaps() -> None:
    arr = _field((18, 22))
    arr[6:9, 10:13] = np.nan
    scales = np.array([0.9, 1.7, 3.3])
    trusted = cone_of_influence_2d(~np.isnan(arr), (0.7, 1.3), scales)
    expected = _xrops_coi(arr, 0.7, 1.3, scales * np.sqrt(2.0), 1.0)
    np.testing.assert_array_equal(trusted, expected)


def test_a_periodic_cone_counts_gaps_across_the_wrap() -> None:
    mask = np.ones((10, 12), dtype=bool)
    mask[0, 0] = False
    trusted = cone_of_influence_2d(mask, 1.0, [1.0], periodic=True, reach=1.5)
    # the cell (9, 11) is √2 from (0, 0) across both wraps
    assert not trusted[0, 9, 11]
    assert trusted[0, 5, 6]


def test_a_plane_wave_answers_at_its_wavelength_and_direction() -> None:
    y, x = np.mgrid[:48, :48]
    wave = np.cos(2 * np.pi * (x + y) / 12)
    # wavelength 12 / √2 along θ = π/4
    w = cwt_2d(wave, 1.0, [12 / np.sqrt(2)], [0.0, np.pi / 4, np.pi / 2], periodic=True)
    power = np.abs(w[0, :, 24, 24]) ** 2
    assert int(np.argmax(power)) == 1


def test_cross_spectrum_of_a_field_with_itself_is_the_power() -> None:
    field = _field((12, 12))
    cross = wavelet_cross_spectrum_2d(field, field, 1.0, [2.0, 4.0], 6, isotropic=False)
    w = cwt_2d(field, 1.0, [2.0, 4.0], 6)
    assert_matches_oracle(cross, np.abs(w) ** 2 + 0j, rtol=1e-12, atol=1e-12)
    mean = wavelet_cross_spectrum_2d(field, field, 1.0, [2.0, 4.0], 6)
    assert_matches_oracle(mean, cross.mean(axis=-3), rtol=1e-12, atol=1e-12)


def test_conversions_and_dtype() -> None:
    assert scale_to_wavenumber(np.array([2.0, 4.0]), k0=2.0).tolist() == [1.0, 0.5]
    assert wavenumber_to_scale(0.5, k0=2.0) == 4.0
    w = cwt_2d(np.ones((6, 6), dtype=np.float32), 1.0, [2.0], 2)
    assert w.dtype == np.complex64


def test_validation() -> None:
    with pytest.raises(ValidationError, match="'field'"):
        cwt_2d(np.ones(8), 1.0, [2.0])
    with pytest.raises(ValidationError, match="'angles'"):
        cwt_2d(np.ones((8, 8)), 1.0, [2.0], 0)
    with pytest.raises(ValidationError, match="'k0'"):
        cwt_2d(np.ones((8, 8)), 1.0, [2.0], k0=0.0)
    with pytest.raises(ValidationError, match="'spacing'"):
        cwt_2d(np.ones((8, 8)), (1.0, -1.0), [2.0])
    with pytest.raises(ValidationError, match="one shape"):
        wavelet_cross_spectrum_2d(np.ones((8, 8)), np.ones((8, 7)), 1.0, [2.0])
    with pytest.raises(ValidationError, match="'mask'"):
        cone_of_influence_2d(np.ones(8, dtype=bool), 1.0, [2.0])
    with pytest.raises(ValidationError, match="'reach'"):
        cone_of_influence_2d(np.ones((8, 8), dtype=bool), 1.0, [2.0], reach=0.0)
