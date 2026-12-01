"""Tests for `functax.filter` FIR and Butterworth design and zero-phase application.

The fast tier: the taps of xrops ``fir_filter`` and ``scipy.signal.filtfilt``,
``butter`` and ``sosfiltfilt`` on NumPy input, and validation. The xrops taps
are copied from ``interpolate/_src/_smooth_kernels.py`` in geotoolz
(origin/main, 1 Dec 2026), with SciPy's ``kaiser_beta``, ``kaiserord`` and
Kaiser window, so the oracle runs without xrops.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.signal as signal
from _harness import assert_matches_oracle

from functax import ValidationError
from functax.filter import butterworth_sos, fir_filtfilt, fir_taps, sos_filtfilt


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


def _xrops_lowpass(
    cutoff: float, method: str, num_taps: int, attenuation_db: float
) -> np.ndarray:
    m = (num_taps - 1) // 2
    n = np.arange(-m, m + 1, dtype=float)
    taps = cutoff * np.sinc(cutoff * n)
    if method == "lanczos":
        window = np.sinc(n / m)
    else:
        window = signal.windows.kaiser(
            num_taps, signal.kaiser_beta(attenuation_db), sym=True
        )
    taps *= window
    return taps / taps.sum()


def _xrops_taps(cutoff, method: str, btype: str, num_taps: int | None) -> np.ndarray:
    attenuation_db = 60.0
    if num_taps is None:
        smallest = min(cutoff) if isinstance(cutoff, tuple) else cutoff
        if method == "lanczos":
            num_taps = int(2 * np.ceil(2.0 / smallest) + 1)
        else:
            num_taps, _ = signal.kaiserord(attenuation_db, max(smallest / 2.0, 2.2e-16))
            num_taps += 1 - num_taps % 2
    if isinstance(cutoff, tuple):
        low, high = cutoff
        taps = _xrops_lowpass(high, method, num_taps, attenuation_db) - _xrops_lowpass(
            low, method, num_taps, attenuation_db
        )
        if btype == "bandstop":
            taps = -taps
            taps[(num_taps - 1) // 2] += 1.0
        return taps
    taps = _xrops_lowpass(cutoff, method, num_taps, attenuation_db)
    if btype == "high":
        taps = -taps
        taps[(num_taps - 1) // 2] += 1.0
    return taps


CASES = [
    (0.2, "low"),
    (0.3, "high"),
    ((0.1, 0.4), "bandpass"),
    ((0.15, 0.35), "bandstop"),
]


@pytest.mark.parametrize("window", ["lanczos", "kaiser"])
@pytest.mark.parametrize(("cutoff", "btype"), CASES)
@pytest.mark.parametrize("n_taps", [None, 15])
def test_taps_match_xrops(window: str, cutoff, btype: str, n_taps: int | None) -> None:
    actual = fir_taps(cutoff, n_taps, window=window, btype=btype)
    expected = _xrops_taps(cutoff, window, btype, n_taps)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("axis", [0, 1])
def test_fir_filtfilt_matches_scipy(axis: int) -> None:
    x = _field((70, 60))
    taps = fir_taps(0.3, 9, window="kaiser")
    actual = fir_filtfilt(x, taps, axis=axis)
    expected = signal.filtfilt(taps, [1.0], x, axis=axis)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_fir_filtfilt_with_asymmetric_taps_matches_scipy() -> None:
    x = _field((50,))
    taps = _field((4,), 1)
    expected = signal.filtfilt(taps, [1.0], x)
    assert_matches_oracle(fir_filtfilt(x, taps), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("cutoff", "btype"), CASES)
@pytest.mark.parametrize("order", [1, 4])
def test_butterworth_matches_scipy(cutoff, btype: str, order: int) -> None:
    sos = butterworth_sos(cutoff, order, btype=btype)
    expected_sos = signal.butter(order, cutoff, btype=btype, output="sos")
    assert_matches_oracle(sos, expected_sos, rtol=1e-12, atol=1e-14)
    x = _field((3, 120), 2)
    actual = sos_filtfilt(x, sos)
    expected = signal.sosfiltfilt(expected_sos, x)
    assert_matches_oracle(actual, expected, rtol=1e-10, atol=1e-10)


def test_sos_filtfilt_on_the_first_axis_matches_scipy() -> None:
    x = _field((80, 2, 3), 3)
    sos = butterworth_sos(0.2, 3)
    actual = sos_filtfilt(x, sos, axis=0)
    assert_matches_oracle(
        actual, signal.sosfiltfilt(sos, x, axis=0), rtol=1e-10, atol=1e-10
    )


def test_dtype_follows_x() -> None:
    x = _field((60,)).astype(np.float32)
    assert fir_filtfilt(x, fir_taps(0.3, 5)).dtype == np.float32
    assert sos_filtfilt(x, butterworth_sos(0.3, 2)).dtype == np.float32


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"cutoff": 1.2}, "'cutoff'"),
        ({"cutoff": 0.2, "btype": "bandpass"}, "'cutoff'"),
        ({"cutoff": (0.3, 0.1), "btype": "bandstop"}, "'cutoff'"),
        ({"cutoff": 0.2, "btype": "lowpass"}, "'btype'"),
        ({"cutoff": 0.2, "n_taps": 4}, "'n_taps'"),
        ({"cutoff": 0.2, "window": "hann"}, "'window'"),
        ({"cutoff": 0.2, "attenuation_db": -1.0}, "'attenuation_db'"),
    ],
)
def test_fir_taps_rejects_bad_arguments(kwargs: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        fir_taps(**kwargs)


def test_application_rejects_a_short_axis_and_bad_sections() -> None:
    with pytest.raises(ValidationError, match="more than"):
        fir_filtfilt(_field((10,)), fir_taps(0.3, 5))
    with pytest.raises(ValidationError, match="'sos'"):
        sos_filtfilt(_field((60,)), np.ones((2, 5)))
    with pytest.raises(ValidationError, match="'order'"):
        butterworth_sos(0.3, 0)
