"""functax's weighted EOFs (#200) against diagnostix, pinned at diagnostix de59e3a
(origin/main, 1 Dec 2026) as data.

``data/diagnostix_eofs.npz`` holds ``diagnostix.eofs.eofs`` of an anomaly field of
10 times on a (3, 4) grid, with row weights (0.5, 1, 2) and without, three modes
each: the modes, the principal components and the explained shares. diagnostix
does not centre and fixes the sign of each mode by its largest loading;
``eof_basis`` keeps the SVD's sign, so the tests align signs first.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _harness import assert_matches_oracle

from functax.basis.eigen import eof_basis


pytestmark = pytest.mark.integration


DIAGNOSTIX = np.load(Path(__file__).parent / "data" / "diagnostix_eofs.npz")
ANOMALY = DIAGNOSTIX["anomaly"]
N_TIMES = ANOMALY.shape[0]


@pytest.mark.parametrize("name", ["weighted", "unweighted"])
def test_weighted_eofs_equal_diagnostix_up_to_sign(name: str) -> None:
    data = ANOMALY.reshape(N_TIMES, -1)
    if name == "weighted":
        weights = np.broadcast_to(DIAGNOSTIX["weights"], ANOMALY.shape[1:]).ravel()
    else:
        weights = np.ones(data.shape[1])
    phi, singular_values = eof_basis(
        data, 3, center=False, weights=None if name == "unweighted" else weights
    )
    expected = DIAGNOSTIX[f"modes_{name}"].reshape(3, -1).T
    signs = np.sign(np.sum(phi * expected, axis=0))
    assert_matches_oracle(phi * signs, expected, rtol=0, atol=1e-12)
    # the principal components are the projections X W Φ
    pcs = (data * weights) @ (phi * signs)
    assert_matches_oracle(pcs, DIAGNOSTIX[f"pcs_{name}"], rtol=0, atol=1e-12)
    # the explained shares σ² / ‖X W^½‖²_F
    share = singular_values**2 / np.sum(weights * data**2)
    assert_matches_oracle(share, DIAGNOSTIX[f"explained_{name}"], rtol=1e-12)
