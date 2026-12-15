"""Filter plans (#211), the slow tier: the asymmetry of each boundary mode on
the design page's case (σ = 3 cells, 200 cells), the dot-product test for every
mode with and without a mask, reverse mode through the hand-written adjoint,
and forward mode through the plan.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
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


pytestmark = pytest.mark.slow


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


@pytest.mark.parametrize("masked", [False, True], ids=["plain", "masked"])
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_the_scatter_adjoint_equals_the_linear_transpose(
    boundary: str, masked: bool
) -> None:
    # GS-O2: a self-adjoint plan skips the scatter; the scatter must agree with
    # JAX's own transpose of the forward pass, never with the plan's operator
    mask = np.ones(12, bool)
    if masked:
        mask[5] = False
    plan = GaussianFilter(1.5, boundary=boundary).plan(_grid(12), mask=mask)
    transpose = jax.linear_transpose(plan._linear, jnp.zeros(12))

    def column(basis):
        (out,) = transpose(basis)
        return out

    # row i is Bᵀ eᵢ
    expected = np.asarray(jax.vmap(column)(jnp.eye(12)))
    adjoint = np.asarray(jax.vmap(plan.adjoint)(jnp.eye(12)))
    np.testing.assert_allclose(adjoint, expected, atol=1e-15)
    if not masked:
        scattered = np.asarray(jax.vmap(plan._correlate_adjoint)(jnp.eye(12)))
        np.testing.assert_allclose(scattered, expected, atol=1e-15)


@pytest.mark.parametrize("masked", [False, True], ids=["plain", "masked"])
def test_forward_mode_and_the_transpose_of_the_call(masked: bool) -> None:
    # jvp, jacfwd and lineax's Jacobian operator see the linear map B_m, and
    # linear_transpose of __call__ is the hand-written adjoint
    mask = jnp.ones((6, 5), bool).at[2, 2].set(False) if masked else None
    taps = jnp.array([0.1, 0.6, 0.3])
    plan = Correlation(taps, boundary="nearest").plan(_grid(6, 5), mask=mask)
    field = jax.random.normal(jax.random.key(6), (6, 5))
    tangent = jax.random.normal(jax.random.key(7), (6, 5))
    matrix = np.asarray(plan.operator().as_matrix()).reshape(6, 5, 6, 5)
    linear = plan._linear(tangent)

    _, pushed = jax.jvp(plan, (field,), (tangent,))
    np.testing.assert_allclose(pushed, linear, rtol=1e-13)
    np.testing.assert_allclose(jax.jacfwd(plan)(field), matrix, atol=1e-15)
    np.testing.assert_allclose(jax.jacrev(plan)(field), matrix, atol=1e-15)

    (pulled,) = jax.linear_transpose(plan, field)(tangent)
    np.testing.assert_allclose(pulled, plan.adjoint(tangent), rtol=1e-13)

    jacobian = lx.JacobianLinearOperator(lambda f, _: plan(f), field)
    np.testing.assert_allclose(jacobian.mv(tangent), linear, rtol=1e-13)
    np.testing.assert_allclose(
        jacobian.T.mv(tangent), plan.adjoint(tangent), rtol=1e-13
    )
    batched = jax.vmap(plan)(jnp.stack([field, tangent]))
    np.testing.assert_allclose(batched[1], linear, rtol=1e-13)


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
