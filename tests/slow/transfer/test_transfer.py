"""Transfer (#212), the slow tier: R = M_H⁻¹ Pᵀ M_h against dense matrices for
linear and cubic schemes in 1-D and 2-D, the §5 numbers of the design page,
the dot-product tests, the coarse-grid correction, tracing and float32.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from _harness import assert_adjoint, assert_traces

from functax.geometry import Axis, RectilinearGrid
from functax.interp import Cubic, Linear
from functax.transfer import (
    coarsen_grid,
    conservative_transfer,
    interpolating_transfer,
)


pytestmark = pytest.mark.slow


def _dense(fn, n: int) -> np.ndarray:
    """The (M, n) matrix of a linear map on ℝⁿ, column by column."""
    return np.asarray(jax.vmap(fn, out_axes=1)(jnp.eye(n)))


def _unit_grid(n: int, dims: int) -> RectilinearGrid:
    return RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, n))] * dims)


@pytest.mark.parametrize("scheme", [Linear(), Cubic()], ids=["linear", "cubic"])
@pytest.mark.parametrize("dims", [1, 2])
def test_restrict_is_the_mass_weighted_transpose(scheme, dims: int) -> None:
    fine = _unit_grid(9, dims)
    coarse = coarsen_grid(fine)
    transfer = interpolating_transfer(coarse, fine, scheme=scheme)
    n_fine, n_coarse = 9**dims, 5**dims
    prolongation = _dense(transfer.prolong, n_coarse)
    restriction = _dense(transfer.restrict, n_fine)
    fine_mass = np.asarray(transfer.fine_mass)
    coarse_mass = np.asarray(transfer.coarse_mass)
    # R = M_H⁻¹ Pᵀ M_h
    expected = (prolongation.T * fine_mass[None, :]) / coarse_mass[:, None]
    np.testing.assert_allclose(restriction, expected, rtol=1e-13, atol=1e-15)
    # c Pᵀ with c = (h/H)^D on uniform cells
    assert transfer.uniform
    np.testing.assert_allclose(
        restriction, 0.5**dims * prolongation.T, rtol=1e-13, atol=1e-15
    )


def test_restricting_a_constant_gives_two_or_one_in_the_interior() -> None:
    # §5: R = Pᵀ against R = ½ Pᵀ, 1-D, 65 to 33 points
    fine = _unit_grid(65, 1)
    coarse = coarsen_grid(fine)
    gridax = interpolating_transfer(coarse, fine, scale=1.0)
    mass = interpolating_transfer(coarse, fine)
    ones = jnp.ones(65)
    np.testing.assert_allclose(gridax.restrict(ones)[1:-1], 2.0, rtol=1e-14)
    np.testing.assert_allclose(mass.restrict(ones)[1:-1], 1.0, rtol=1e-14)


def test_prolongation_and_restriction_are_adjoint_in_the_mass_products() -> None:
    fine = _unit_grid(9, 2)
    transfer = interpolating_transfer(coarsen_grid(fine), fine, scheme=Cubic())

    # M_h^{½} P M_H^{−½} and its transpose M_H^{½} R M_h^{−½}
    def forward(u: jax.Array) -> jax.Array:
        scaled = u / jnp.sqrt(transfer.coarse_mass)
        return jnp.sqrt(transfer.fine_mass) * transfer.prolong(scaled)

    def backward(v: jax.Array) -> jax.Array:
        scaled = v / jnp.sqrt(transfer.fine_mass)
        return jnp.sqrt(transfer.coarse_mass) * transfer.restrict(scaled)

    assert_adjoint(forward, backward, 25, 81, key=jax.random.key(0))


def test_unit_scale_restriction_is_the_plain_transpose() -> None:
    fine = _unit_grid(9, 2)
    transfer = interpolating_transfer(coarsen_grid(fine), fine, scale=1.0)
    assert_adjoint(transfer.prolong, transfer.restrict, 25, 81, key=jax.random.key(1))


@pytest.mark.parametrize("factor", [2, 3])
def test_conservative_restriction_keeps_the_integral_in_2d(factor: int) -> None:
    # §5: R = k^(−D) Pᵀ, 12 × 12 coarse cells
    fine = RectilinearGrid([Axis(jnp.arange(12.0 * factor) + 0.5)] * 2)
    coarse = coarsen_grid(fine, factor=factor, nesting="cell")
    transfer = conservative_transfer(coarse, fine)
    field = jax.random.normal(jax.random.key(factor), (144 * factor**2,))
    restricted = transfer.restrict(field)
    # ∑ |C| (R u)(C) = ∑ |c| u(c)
    coarse_integral = restricted @ transfer.coarse_mass
    fine_integral = field @ transfer.fine_mass
    scale = float(jnp.abs(field) @ transfer.fine_mass)
    assert abs(float(coarse_integral - fine_integral)) <= 1e-14 * scale
    ones = jnp.ones(144 * factor**2)
    np.testing.assert_allclose(transfer.restrict(ones), 1.0, rtol=1e-14)
    # R = k^(−D) Pᵀ
    prolongation = _dense(transfer.prolong, 144)
    np.testing.assert_allclose(
        _dense(transfer.restrict, 144 * factor**2),
        prolongation.T / factor**2,
        rtol=1e-14,
        atol=1e-16,
    )


def _poisson(n: int) -> np.ndarray:
    """The 1-D Poisson matrix on n points of [0, 1], Dirichlet rows at the ends."""
    h = 1.0 / (n - 1)
    laplacian = (
        np.diag(2.0 * np.ones(n))
        - np.diag(np.ones(n - 1), 1)
        - np.diag(np.ones(n - 1), -1)
    ) / h**2
    laplacian[0, :] = 0.0
    laplacian[-1, :] = 0.0
    laplacian[0, 0] = laplacian[-1, -1] = 1.0
    return laplacian


def test_the_coarse_grid_correction_does_not_depend_on_the_scale() -> None:
    # §5: e = P A_H⁻¹ R r with R = Pᵀ and R = ½ Pᵀ, 65 to 33 points
    fine = _unit_grid(65, 1)
    coarse = coarsen_grid(fine)
    operator = lx.MatrixLinearOperator(jnp.asarray(_poisson(65)))
    residual = jax.random.normal(jax.random.key(2), (65,))
    corrections = []
    for scale in (1.0, "mass"):
        transfer = interpolating_transfer(coarse, fine, scale=scale)
        coarse_operator = transfer.galerkin(operator)
        rhs = transfer.restrict(residual)
        solution = lx.linear_solve(coarse_operator, rhs, solver=lx.LU()).value
        corrections.append(transfer.prolong(solution))
    np.testing.assert_allclose(corrections[0], corrections[1], rtol=1e-10, atol=1e-13)


def test_restrict_traces_under_jit_and_vmap() -> None:
    fine = _unit_grid(9, 1)
    transfer = interpolating_transfer(coarsen_grid(fine), fine)
    fields = jax.random.normal(jax.random.key(3), (3, 9))
    assert_traces(lambda field: transfer.restrict(field), fields)
    assert transfer.restrict(fields).shape == (3, 5)


def test_float32_restriction_keeps_its_dtype() -> None:
    fine32 = RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, 65, dtype=jnp.float32))])
    transfer32 = interpolating_transfer(coarsen_grid(fine32), fine32)
    fine64 = _unit_grid(65, 1)
    transfer64 = interpolating_transfer(coarsen_grid(fine64), fine64)
    field = jax.random.normal(jax.random.key(4), (65,))
    restricted32 = transfer32.restrict(field.astype(jnp.float32))
    assert restricted32.dtype == jnp.float32
    assert transfer32.uniform
    # the float32 rounding of a few products and sums, measured at ~1e-7
    np.testing.assert_allclose(
        restricted32, transfer64.restrict(field), rtol=1e-6, atol=1e-6
    )
