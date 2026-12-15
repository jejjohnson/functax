"""functax's 2-D Morlet transform (#198) against diagnostix, pinned at diagnostix
de59e3a (origin/main, 1 Dec 2026) as data.

``data/diagnostix_wavelet_2d.npz`` holds ``diagnostix.spectra.wavelet_power_2d``
with ``detrend=None`` and 8 angles, its ``inside_cone``, and its admissibility
constant C, for two fields of (12, 16) cells at (Δy, Δx) = (0.5, 1.0), padded
and periodic. diagnostix's local spectrum is P = (s / C n) ∑_θ |W(s, θ)|²; its
cone is the rule `cone_of_influence_2d` keeps, √2 s from the edges.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _harness import assert_matches_oracle

from functax.transform import cone_of_influence_2d, cwt_2d


pytestmark = pytest.mark.integration


DIAGNOSTIX = np.load(Path(__file__).parent / "data" / "diagnostix_wavelet_2d.npz")
FIELD = DIAGNOSTIX["field"]
SCALES = DIAGNOSTIX["scales_2d"]
SPACING = (0.5, 1.0)


@pytest.mark.parametrize("periodic", [False, True])
def test_angle_mean_power_equals_diagnostix(periodic: bool) -> None:
    key = "periodic" if periodic else "padded"
    w = cwt_2d(FIELD, SPACING, SCALES, 8, periodic=periodic)
    constant = float(DIAGNOSTIX["admissibility_2d"])
    power = (np.abs(w) ** 2).sum(axis=-3) * (SCALES[:, None, None] / (constant * 8))
    assert_matches_oracle(power, DIAGNOSTIX[f"power_2d_{key}"], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("periodic", [False, True])
def test_cone_equals_diagnostix_without_gaps(periodic: bool) -> None:
    key = "periodic" if periodic else "padded"
    mask = np.ones(FIELD.shape[-2:], dtype=bool)
    trusted = cone_of_influence_2d(mask, SPACING, SCALES, periodic=periodic)
    np.testing.assert_array_equal(trusted, DIAGNOSTIX[f"cone_2d_{key}"])
