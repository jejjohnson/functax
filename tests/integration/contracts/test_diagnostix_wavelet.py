"""functax's 1-D continuous wavelet transform (#197) against diagnostix, pinned at
diagnostix de59e3a (origin/main, 1 Dec 2026) as data.

``data/diagnostix_wavelet_1d.npz`` holds ``diagnostix.spectra.wavelet_transform``
with ``detrend=None`` (``cwt`` never detrends), its ``inverse_wavelet_transform``
and ``inside_cone``, for two series of 64 samples at Δt = 0.5 and the scales
2^{j/2}, j = 0 … 9, with each mother, padded and periodic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _harness import assert_matches_oracle

from functax.transform import Mother, cone_of_influence, cwt, icwt


pytestmark = pytest.mark.integration


DIAGNOSTIX = np.load(Path(__file__).parent / "data" / "diagnostix_wavelet_1d.npz")
SERIES = DIAGNOSTIX["series"]
DT = float(DIAGNOSTIX["dt"])
SCALES = DIAGNOSTIX["scales"]

CASES = [
    ("morlet", 6.0, False),
    ("morlet", 6.0, True),
    ("paul", 4.0, False),
    ("dog", 2.0, False),
    ("dog", 6.0, True),
]


def _key(name: str, param: float, periodic: bool) -> str:
    return f"{name}_{param:g}_{'periodic' if periodic else 'padded'}"


@pytest.mark.parametrize(("name", "param", "periodic"), CASES)
def test_cwt_and_icwt_equal_diagnostix(name: str, param: float, periodic: bool) -> None:
    key = _key(name, param, periodic)
    mother = Mother(name, param)
    w = cwt(SERIES, DT, SCALES, mother, periodic=periodic)
    assert_matches_oracle(w, DIAGNOSTIX[f"w_{key}"], rtol=1e-12, atol=1e-12)
    back = icwt(w, DT, SCALES, mother)
    assert_matches_oracle(back, DIAGNOSTIX[f"inverse_{key}"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("name", "param", "periodic"), CASES)
def test_cone_of_influence_equals_diagnostix(
    name: str, param: float, periodic: bool
) -> None:
    cone = cone_of_influence(
        SERIES.shape[-1], DT, Mother(name, param), periodic=periodic
    )
    inside = SCALES[:, None] <= cone
    np.testing.assert_array_equal(
        inside, DIAGNOSTIX[f"cone_{_key(name, param, periodic)}"]
    )
