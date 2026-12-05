"""coarsen_grid (#212): vertex and cell nesting on rectilinear and affine grids,
and the refusal (GS-O4) of an axis that does not nest, naming the padding.
"""

from __future__ import annotations

import inspect

import jax.numpy as jnp
import numpy as np
import pytest

from functax.exceptions import GeometryError, ValidationError
from functax.geometry import AffineGrid, Axis, Points, RectilinearGrid
from functax.transfer import NESTINGS, coarsen_grid


def _pixel_centres(grid: AffineGrid) -> np.ndarray:
    """The (x, y) of every pixel centre T(j + ½, i + ½), (rows, cols, 2)."""
    a, b, c, d, e, f = np.asarray(grid.transform).tolist()
    rows, cols = grid.shape
    i, j = np.meshgrid(np.arange(rows) + 0.5, np.arange(cols) + 0.5, indexing="ij")
    return np.stack([a * j + b * i + c, d * j + e * i + f], axis=-1)


def test_vertex_nesting_keeps_every_second_node() -> None:
    fine = RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, 65))])
    coarse = coarsen_grid(fine)
    assert coarse.shape == (33,)
    np.testing.assert_array_equal(coarse.axes[0].values, fine.axes[0].values[::2])


def test_vertex_nesting_at_factor_three_in_2d() -> None:
    fine = RectilinearGrid([Axis(jnp.arange(10.0)), Axis(jnp.arange(7.0))])
    coarse = coarsen_grid(fine, factor=3)
    assert coarse.shape == (4, 3)
    assert coarse.axes[1].values.tolist() == [0.0, 3.0, 6.0]


def test_cell_nesting_merges_whole_cells() -> None:
    fine = RectilinearGrid(
        [
            Axis(
                jnp.array([0.5, 2.0, 4.5, 8.0]),
                edges=jnp.array([0.0, 1.0, 3.0, 6.0, 10.0]),
            )
        ]
    )
    coarse = coarsen_grid(fine, nesting="cell")
    assert coarse.axes[0].edges.tolist() == [0.0, 3.0, 10.0]
    assert coarse.axes[0].values.tolist() == [1.5, 6.5]


def test_closed_periodic_axis_nests_by_n_over_k() -> None:
    longitude = Axis(jnp.arange(0.0, 360.0, 10.0), period=360.0)
    coarse = coarsen_grid(RectilinearGrid([longitude]), factor=3)
    assert coarse.shape == (12,)
    assert coarse.axes[0].period == 360.0
    assert coarse.axes[0].closed


def test_affine_cell_nesting_keeps_the_corner() -> None:
    fine = AffineGrid([20.0, 0.0, 600.0, 0.0, -20.0, 1200.0], (6, 9))
    coarse = coarsen_grid(fine, factor=3, nesting="cell")
    assert coarse.shape == (2, 3)
    assert coarse.transform.tolist() == [60.0, 0.0, 600.0, 0.0, -60.0, 1200.0]


def test_affine_vertex_nesting_puts_coarse_centres_on_fine_centres() -> None:
    # a rotated grid, so the off-diagonal terms are checked too
    fine = AffineGrid([2.0, 0.5, 10.0, -0.5, -2.0, 30.0], (7, 5))
    coarse = coarsen_grid(fine)
    assert coarse.shape == (4, 3)
    np.testing.assert_allclose(
        _pixel_centres(coarse), _pixel_centres(fine)[::2, ::2], rtol=1e-14
    )


@pytest.mark.parametrize(
    ("n", "factor", "nesting", "message"),
    [
        (64, 2, "vertex", "pad it by 1 nodes to 65"),
        (9, 3, "vertex", "pad it by 1 nodes to 10"),
        (7, 2, "cell", "pad it by 1 cells to 8"),
        (7, 3, "cell", "pad it by 2 cells to 9"),
    ],
)
def test_an_axis_that_does_not_nest_names_the_padding(
    n: int, factor: int, nesting: str, message: str
) -> None:
    grid = RectilinearGrid([Axis(jnp.arange(7.0)), Axis(jnp.arange(float(n)))])
    if nesting == "cell":
        grid = RectilinearGrid([Axis(jnp.arange(6.0)), Axis(jnp.arange(float(n)))])
    with pytest.raises(GeometryError, match=f"axis 1 .*{message}"):
        coarsen_grid(grid, factor=factor, nesting=nesting)


def test_an_affine_grid_that_does_not_nest_names_the_axis() -> None:
    grid = AffineGrid([1.0, 0.0, 0.0, 0.0, -1.0, 0.0], (8, 9))
    with pytest.raises(GeometryError, match=r"axis 0 \(rows\).*pad it by 1"):
        coarsen_grid(grid)


@pytest.mark.parametrize("factor", [1, 0, 2.0, True])
def test_factor_must_be_an_integer_of_at_least_two(factor: object) -> None:
    grid = RectilinearGrid([Axis(jnp.arange(5.0))])
    with pytest.raises(ValidationError, match="'factor'"):
        # unwrap skips the jaxtyping hook, so the function's own check runs
        inspect.unwrap(coarsen_grid)(grid, factor=factor)


def test_nesting_must_be_known() -> None:
    grid = RectilinearGrid([Axis(jnp.arange(5.0))])
    assert NESTINGS == ("vertex", "cell")
    with pytest.raises(ValidationError, match="'nesting'"):
        inspect.unwrap(coarsen_grid)(grid, nesting="face")


def test_points_have_no_coarse_grid() -> None:
    with pytest.raises(GeometryError, match="'grid'"):
        inspect.unwrap(coarsen_grid)(Points(jnp.zeros((3, 2))))
