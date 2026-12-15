"""Transfer (#212): R = M_H⁻¹ Pᵀ M_h against the dense matrices, the design
page's §5 numbers (interior values 2 and 1, conservative restriction at k = 2
and 3, the nonuniform 1.000 against 1.500), the Galerkin tags and validation.
"""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

from functax.exceptions import GeometryError, ValidationError
from functax.geometry import AffineGrid, Axis, RectilinearGrid
from functax.transfer import (
    Transfer,
    coarsen_grid,
    conservative_transfer,
    galerkin_product,
    interpolating_transfer,
)


def _dense(fn, n: int) -> np.ndarray:
    """The (M, n) matrix of a linear map on ℝⁿ, column by column."""
    return np.asarray(jax.vmap(fn, out_axes=1)(jnp.eye(n)))


def _unit_grid(n: int, dims: int) -> RectilinearGrid:
    return RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, n))] * dims)


def _nonuniform() -> tuple[RectilinearGrid, RectilinearGrid]:
    """Fine edges 0, 1, 3, 6, 10 and coarse edges 0, 3, 10 (§5)."""
    fine_edges = jnp.array([0.0, 1.0, 3.0, 6.0, 10.0])
    coarse_edges = jnp.array([0.0, 3.0, 10.0])
    fine = Axis(0.5 * (fine_edges[:-1] + fine_edges[1:]), edges=fine_edges)
    coarse = Axis(0.5 * (coarse_edges[:-1] + coarse_edges[1:]), edges=coarse_edges)
    return RectilinearGrid([coarse]), RectilinearGrid([fine])


def test_a_wrong_scalar_does_not_restrict_a_constant_to_itself() -> None:
    # §5: 2^(−D) Pᵀ at k = 3 gives 9/4
    fine = RectilinearGrid([Axis(jnp.arange(6.0) + 0.5)] * 2)
    coarse = coarsen_grid(fine, factor=3, nesting="cell")
    copy = conservative_transfer(coarse, fine).prolongation
    quarter = Transfer(copy, jnp.ones(36), jnp.full(4, 4.0))
    np.testing.assert_allclose(quarter.restrict(jnp.ones(36)), 9.0 / 4.0)


def test_conservative_restriction_on_nonuniform_cells() -> None:
    # §5: fine values 1, 0, 0, 0 have integral 1; M_H⁻¹ Pᵀ M_h keeps it,
    # ½ Pᵀ makes it 1.5
    coarse, fine = _nonuniform()
    transfer = conservative_transfer(coarse, fine)
    assert not transfer.uniform
    field = jnp.array([1.0, 0.0, 0.0, 0.0])
    assert float(field @ transfer.fine_mass) == 1.0
    kept = transfer.restrict(field) @ transfer.coarse_mass
    np.testing.assert_allclose(kept, 1.0, rtol=1e-15)
    halved = Transfer(transfer.prolongation, jnp.ones(4), jnp.full(2, 2.0))
    np.testing.assert_allclose(
        halved.restrict(field) @ transfer.coarse_mass, 1.5, rtol=1e-15
    )
    np.testing.assert_allclose(transfer.restrict(jnp.ones(4)), 1.0, rtol=1e-15)


def test_conservative_transfer_on_an_affine_grid() -> None:
    fine = AffineGrid([20.0, 0.0, 600.0, 0.0, -20.0, 1200.0], (6, 6))
    coarse = coarsen_grid(fine, factor=3, nesting="cell")
    transfer = conservative_transfer(coarse, fine)
    field = jnp.arange(36.0)
    np.testing.assert_allclose(
        transfer.restrict(field) @ transfer.coarse_mass, field @ transfer.fine_mass
    )


def test_conservative_transfer_refuses_cells_that_do_not_nest() -> None:
    fine = RectilinearGrid([Axis(jnp.arange(6.0) + 0.5)])
    coarse = RectilinearGrid(
        [Axis(jnp.array([1.25, 4.25]), edges=jnp.array([0.0, 2.5, 6.0]))]
    )
    with pytest.raises(GeometryError, match="whole blocks of fine cells"):
        conservative_transfer(coarse, fine)


def test_conservative_transfer_needs_as_many_axes() -> None:
    fine = RectilinearGrid([Axis(jnp.arange(4.0) + 0.5)] * 2)
    coarse = RectilinearGrid([Axis(jnp.array([1.0, 3.0]))])
    with pytest.raises(GeometryError, match="as many axes"):
        conservative_transfer(coarse, fine)


def _spd(n: int, key: int) -> lx.MatrixLinearOperator:
    """A random symmetric positive-definite operator, tagged symmetric."""
    draw = np.random.default_rng(key).normal(size=(n, n))
    matrix = draw @ draw.T + n * np.eye(n)
    return lx.MatrixLinearOperator(jnp.asarray(matrix), lx.symmetric_tag)


@pytest.mark.slow
def test_galerkin_of_a_symmetric_operator_on_uniform_masses_is_symmetric() -> None:
    fine = _unit_grid(9, 1)
    transfer = interpolating_transfer(coarsen_grid(fine), fine)
    coarse_operator = transfer.galerkin(_spd(9, 0))
    assert lx.is_symmetric(coarse_operator)
    matrix = np.asarray(coarse_operator.as_matrix())
    np.testing.assert_allclose(matrix, matrix.T, rtol=1e-14)


def test_galerkin_on_nonuniform_masses_is_untagged_and_not_symmetric() -> None:
    # volumes 1, 2, 3, 4 into 3, 7
    coarse, fine = _nonuniform()
    transfer = conservative_transfer(coarse, fine)
    coarse_operator = transfer.galerkin(_spd(4, 1))
    assert not lx.is_symmetric(coarse_operator)
    matrix = np.asarray(coarse_operator.as_matrix())
    asymmetry = np.linalg.norm(matrix - matrix.T) / np.linalg.norm(matrix)
    assert asymmetry > 1e-2


def test_galerkin_of_an_unsymmetric_operator_is_untagged() -> None:
    fine = _unit_grid(9, 1)
    transfer = interpolating_transfer(coarsen_grid(fine), fine)
    operator = lx.MatrixLinearOperator(jnp.asarray(np.triu(np.ones((9, 9)))))
    assert not lx.is_symmetric(transfer.galerkin(operator))


def test_galerkin_product_matches_the_transfer() -> None:
    fine = _unit_grid(9, 1)
    transfer = interpolating_transfer(coarsen_grid(fine), fine)
    operator = _spd(9, 2)
    restriction = lx.MatrixLinearOperator(jnp.asarray(_dense(transfer.restrict, 9)))
    prolongation = transfer.prolongation.operator()
    product = galerkin_product(restriction, operator, prolongation)
    np.testing.assert_allclose(
        product.as_matrix(), transfer.galerkin(operator).as_matrix(), rtol=1e-13
    )


def test_galerkin_product_needs_operators_that_chain() -> None:
    square = lx.MatrixLinearOperator(jnp.eye(3))
    tall = lx.MatrixLinearOperator(jnp.ones((4, 2)))
    with pytest.raises(ValidationError, match="must chain"):
        galerkin_product(square, square, tall)


def test_galerkin_needs_an_operator_on_the_fine_grid() -> None:
    fine = _unit_grid(9, 1)
    transfer = interpolating_transfer(coarsen_grid(fine), fine)
    with pytest.raises(ValidationError, match="'fine_operator'"):
        transfer.galerkin(lx.MatrixLinearOperator(jnp.eye(5)))


def test_masses_must_have_one_entry_per_node() -> None:
    fine = _unit_grid(9, 1)
    plan = interpolating_transfer(coarsen_grid(fine), fine).prolongation
    with pytest.raises(ValidationError, match="'fine_mass'"):
        Transfer(plan, jnp.ones(8), jnp.ones(5))
    with pytest.raises(ValidationError, match="'coarse_mass'"):
        Transfer(plan, jnp.ones(9), jnp.ones(4))


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), "volume"])
def test_scale_must_be_mass_or_positive(scale: object) -> None:
    fine = _unit_grid(9, 1)
    with pytest.raises(ValidationError, match="'scale'"):
        inspect.unwrap(interpolating_transfer)(coarsen_grid(fine), fine, scale=scale)


@pytest.mark.slow
def test_mass_restriction_of_a_constant_at_the_boundary_nodes() -> None:
    # node-centred 9 × 9 into 5 × 5: interior 1, edges 0.75, corners 0.5625
    fine = RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, 9))] * 2)
    transfer = interpolating_transfer(coarsen_grid(fine), fine)
    restricted = np.asarray(transfer.restrict(jnp.ones(81))).reshape(5, 5)
    np.testing.assert_allclose(restricted[1:-1, 1:-1], 1.0, rtol=1e-14)
    np.testing.assert_allclose(restricted[0, 1:-1], 0.75, rtol=1e-14)
    np.testing.assert_allclose(restricted[[0, 0, -1, -1], [0, -1, 0, -1]], 0.5625)
