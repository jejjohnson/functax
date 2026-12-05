"""Filter plans (#211), the slow tier: the asymmetry of each boundary mode on
the design page's case (σ = 3 cells, 200 cells), the dot-product test for every
mode with and without a mask, and reverse mode through the hand-written adjoint.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_adjoint

from functax.filter import (
    BOUNDARIES,
    Correlation,
    FFTFilter,
    FilterPlan,
    GaussianFilter,
)
from functax.geometry import Axis, RectilinearGrid


def _grid(*shape: int) -> RectilinearGrid:
    return RectilinearGrid([Axis(jnp.arange(float(n))) for n in shape])


def _asymmetry(plan) -> float:
    matrix = np.asarray(plan.operator().as_matrix())
    return float(np.linalg.norm(matrix - matrix.T) / np.linalg.norm(matrix))


@pytest.mark.parametrize(
    ("boundary", "expected"),
    [
        ("reflect", 0.0),
        ("wrap", 0.0),
        ("constant", 0.0),
        ("mirror", 0.089),
        ("nearest", 0.18),
    ],
)
def test_the_asymmetry_of_each_boundary_mode(boundary: str, expected: float) -> None:
    # §5 of the design page: σ = 3 cells, 4σ truncation, 200 cells
    plan = GaussianFilter(3.0, boundary=boundary).plan(_grid(200))
    asymmetry = _asymmetry(plan)
    if expected == 0.0:
        assert asymmetry == 0.0
    else:
        assert round(asymmetry, 3 if expected < 0.1 else 2) == expected


def test_a_mask_makes_the_filter_strongly_asymmetric() -> None:
    mask = np.random.default_rng(0).random(200) > 0.3
    plan = GaussianFilter(3.0).plan(_grid(200), mask=jnp.asarray(mask))
    # 0.84 on the prototype's mask; this mask gives 0.77
    assert _asymmetry(plan) > 0.5


@pytest.mark.parametrize("masked", [False, True], ids=["plain", "masked"])
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_the_adjoint_passes_the_dot_product_test(boundary: str, masked: bool) -> None:
    mask = None
    if masked:
        mask = jnp.asarray(np.random.default_rng(1).random((9, 7)) > 0.3)
    taps = (np.array([0.1, 0.5, 0.2, 0.2]), np.array([0.25, 0.5, 0.25]))
    for scheme in (
        GaussianFilter((1.5, 0.8), boundary=boundary),
        Correlation((np.append(taps[0], 0.0), taps[1]), boundary=boundary),
    ):
        plan = scheme.plan(_grid(9, 7), mask=mask)

        def forward(x, plan=plan):
            return plan(x.reshape(9, 7)).ravel()

        def backward(r, plan=plan):
            return plan.adjoint(r.reshape(9, 7)).ravel()

        if masked:
            # invalid cells read NaN in __call__; the linear map reads 0 there
            forward = plan.operator().mv
        assert_adjoint(forward, backward, 63, 63, key=jax.random.key(2), rtol=1e-14)


def test_the_fft_adjoint_passes_the_dot_product_test() -> None:
    rng = np.random.default_rng(3)
    response = rng.normal(size=(8, 6)) + 1j * rng.normal(size=(8, 6))
    plan = FFTFilter(jnp.asarray(response)).plan(_grid(8, 6))
    assert not plan.self_adjoint
    assert_adjoint(
        lambda x: plan(x.reshape(8, 6)).ravel(),
        lambda r: plan.adjoint(r.reshape(8, 6)).ravel(),
        48,
        48,
        key=jax.random.key(4),
        rtol=1e-14,
    )


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_the_scatter_adjoint_equals_the_linear_transpose(boundary: str) -> None:
    # GS-O2: a self-adjoint plan skips the scatter; the scatter must agree
    plan = GaussianFilter(1.5, boundary=boundary).plan(_grid(12))
    transpose = np.asarray(plan.operator().T.as_matrix())
    scattered = np.asarray(jax.vmap(plan._correlate_adjoint)(jnp.eye(12)))
    np.testing.assert_allclose(scattered, transpose.T, atol=1e-15)
    adjoint = np.asarray(jax.vmap(plan.adjoint)(jnp.eye(12)))
    np.testing.assert_allclose(adjoint, transpose.T, atol=1e-15)


def test_reverse_mode_calls_the_hand_written_adjoint(monkeypatch) -> None:
    calls = []
    original = FilterPlan.adjoint

    def counting(self, residual):
        calls.append(residual.shape)
        return original(self, residual)

    monkeypatch.setattr(FilterPlan, "adjoint", counting)
    mask = jnp.ones((6, 5), bool).at[2, 2].set(False)
    plan = GaussianFilter(1.0, boundary="nearest").plan(_grid(6, 5), mask=mask)
    weights = jax.random.normal(jax.random.key(5), (6, 5))

    def loss(field):
        return jnp.sum(weights * plan(field))

    gradient = jax.grad(loss)(jnp.ones((6, 5)))
    assert calls, "jax.grad did not call FilterPlan.adjoint"
    np.testing.assert_allclose(gradient, original(plan, weights), rtol=1e-13)
