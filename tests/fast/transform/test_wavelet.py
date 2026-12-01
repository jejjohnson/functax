"""Tests for `functax.transform` 1-D continuous wavelet transform. The fast tier:
the mothers' constants, the round trip, the white-noise normalisation and
validation, on NumPy input.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from _harness import assert_matches_oracle

from functax import ValidationError
from functax.transform import Mother, cone_of_influence, cwt, icwt, wavelet_scales


def test_mother_constants_match_torrence_and_compo() -> None:
    # Table 1 of Torrence and Compo (1998): Fourier factors and e-folding times
    assert math.isclose(Mother("morlet").period, 1.033, rel_tol=1e-3)
    assert math.isclose(Mother("paul").period, 1.3963, rel_tol=1e-4)
    assert math.isclose(Mother("dog").period, 3.9738, rel_tol=1e-4)
    assert Mother("paul").reach == pytest.approx(1 / math.sqrt(2))
    assert Mother("dog", 6).reach == pytest.approx(math.sqrt(2))


@pytest.mark.parametrize("mother", [Mother("morlet"), Mother("paul"), Mother("dog")])
def test_each_mother_has_unit_energy(mother: Mother) -> None:
    # ∫ |ψ̂(η)|² dη = 1, the normalisation of Torrence and Compo (eq. 6)
    eta = np.linspace(-40.0, 40.0, 400001)
    energy = np.sum(mother.fourier(eta) ** 2) * (eta[1] - eta[0])
    assert energy == pytest.approx(1.0, rel=1e-6)


@pytest.mark.parametrize(
    "mother", [Mother("morlet"), Mother("paul", 4), Mother("dog", 2), Mother("dog", 6)]
)
def test_round_trip_recovers_a_zero_mean_series(mother: Mother) -> None:
    # Torrence and Compo reconstruct to a few percent with δj = 0.125; the
    # DoG, whose ψ̂ is broad, is the worst of the four at about 5.5 %
    t = np.arange(256)
    x = np.cos(2 * np.pi * t / 16) + 0.5 * np.sin(2 * np.pi * t / 40)
    scales = wavelet_scales(1.0, 256, s0=0.5, dj=0.125)
    back = icwt(cwt(x, 1.0, scales, mother, periodic=True), 1.0, scales, mother)
    error = np.abs(back - x).max() / np.abs(x).max()
    assert error < 0.08


def test_white_noise_has_unit_power_at_every_scale() -> None:
    # the mean of |W|² is σ² = 1 at scales well above Nyquist; at s = 16 the
    # 4096 samples hold about 4096 / (2 · 1.03 · 16) ≈ 120 independent pairs of
    # coefficients (χ²₂ each), a standard error near 9 %, so 0.3 is over 3 errors
    x = np.random.default_rng(0).normal(size=4096)
    scales = np.array([4.0, 8.0, 16.0])
    power = np.abs(cwt(x, 1.0, scales, periodic=True)) ** 2
    assert_matches_oracle(power.mean(axis=-1), np.ones(3), rtol=0.3)


def test_axis_moves_samples_last_and_back() -> None:
    x = np.random.default_rng(1).normal(size=(40, 3))
    scales = wavelet_scales(1.0, 40, dj=0.5)
    w = cwt(x, 1.0, scales, axis=0)
    assert w.shape == (3, scales.size, 40)
    assert_matches_oracle(w[1], cwt(x[:, 1], 1.0, scales), rtol=1e-12, atol=1e-12)
    assert icwt(w, 1.0, scales, axis=0).shape == (40, 3)


def test_dtype_follows_the_precision_of_x() -> None:
    w = cwt(np.ones(32, dtype=np.float32), 1.0, [2.0, 4.0])
    assert w.dtype == np.complex64
    assert icwt(w, 1.0, [2.0, 4.0]).dtype == np.float32


def test_cone_is_zero_at_the_ends_and_infinite_when_periodic() -> None:
    cone = cone_of_influence(11, 2.0, Mother("paul"))
    assert cone[0] == cone[-1] == 0.0
    assert cone[5] == pytest.approx(10.0 * math.sqrt(2))
    assert np.isinf(cone_of_influence(11, 2.0, periodic=True)).all()


@pytest.mark.parametrize(
    ("name", "param"), [("haar", None), ("paul", 2.5), ("dog", -1.0), ("morlet", 0.0)]
)
def test_mother_rejects_a_bad_name_or_param(name: str, param: float | None) -> None:
    with pytest.raises(ValidationError):
        Mother(name, param)


def test_mothers_without_an_inverse_are_rejected() -> None:
    for mother in (Mother("dog", 3), Mother("morlet", 4.0)):
        with pytest.raises(ValidationError, match="no inverse"):
            icwt(np.ones((2, 8), dtype=complex), 1.0, [1.0, 2.0], mother)


def test_validation() -> None:
    with pytest.raises(ValidationError, match="'scales'"):
        cwt(np.ones(8), 1.0, [2.0, 1.0])
    with pytest.raises(ValidationError, match="'dt'"):
        cwt(np.ones(8), 0.0, [1.0])
    with pytest.raises(ValidationError, match="real floating"):
        cwt(np.ones(8, dtype=int), 1.0, [1.0])
    with pytest.raises(ValidationError, match="geometric"):
        icwt(np.ones((3, 8), dtype=complex), 1.0, [1.0, 2.0, 3.0])
    with pytest.raises(ValidationError, match="'coefficients'"):
        icwt(np.ones((3, 8), dtype=complex), 1.0, [1.0, 2.0])
    with pytest.raises(ValidationError, match="'j_max'|largest"):
        wavelet_scales(1.0, 4, s0=8.0)
