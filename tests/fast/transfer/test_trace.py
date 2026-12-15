"""trace_plan and boundary_curve (#213): the trace of a linear field, the
closed boundary of a grid with its outward normals and the divergence theorem,
the dot-product test, and the refusal of a nearest-neighbour trace.
"""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_adjoint

from functax.exceptions import GeometryError, ValidationError
from functax.geometry import AffineGrid, Axis, RectilinearGrid
from functax.interp import Cubic, Nearest
from functax.quad import polyline
from functax.transfer import boundary_curve, trace_plan


def _rectangle() -> RectilinearGrid:
    return RectilinearGrid(
        [Axis(jnp.linspace(-1.0, 3.0, 9)), Axis(jnp.linspace(0.0, 2.0, 5))]
    )


def _linear_field(grid: RectilinearGrid, gradient, offset: float) -> jax.Array:
    """u(x, y) = g₀ x + g₁ y + offset at the grid's nodes, flat."""
    x, y = jnp.meshgrid(grid.axes[0].values, grid.axes[1].values, indexing="ij")
    return (gradient[0] * x + gradient[1] * y + offset).ravel()


@pytest.mark.slow
def test_the_trace_of_a_linear_field_is_exact_on_an_oblique_line() -> None:
    grid = _rectangle()
    field = _linear_field(grid, (0.7, -1.3), 0.25)
    curve = polyline(jnp.array([[-0.5, 0.2], [2.5, 1.9]]), 17)
    traced = trace_plan(grid, curve)(field)
    expected = 0.7 * curve.nodes[:, 0] - 1.3 * curve.nodes[:, 1] + 0.25
    np.testing.assert_allclose(traced, expected, rtol=1e-13)


@pytest.mark.slow
def test_the_trace_adjoint_passes_the_dot_product_test() -> None:
    grid = _rectangle()
    curve = polyline(jnp.array([[-0.9, 0.1], [2.9, 1.7], [0.0, 1.9]]), 11)
    plan = trace_plan(grid, curve)
    assert_adjoint(plan, plan.adjoint, 45, 22, key=jax.random.key(0))


def test_a_cubic_trace_is_allowed() -> None:
    grid = _rectangle()
    curve = polyline(jnp.array([[0.0, 0.5], [2.0, 1.5]]), 4)
    field = _linear_field(grid, (1.0, 2.0), 0.0)
    traced = trace_plan(grid, curve, scheme=Cubic())(field)
    np.testing.assert_allclose(traced, curve.nodes @ jnp.array([1.0, 2.0]), rtol=1e-12)


def test_a_nearest_neighbour_trace_is_refused() -> None:
    curve = polyline(jnp.array([[0.0, 0.5], [2.0, 1.5]]), 4)
    with pytest.raises(ValidationError, match="continuous interpolant"):
        trace_plan(_rectangle(), curve, scheme=Nearest())


def test_the_curve_needs_one_coordinate_per_axis() -> None:
    curve = polyline(jnp.array([[0.0, 0.5, 0.0], [2.0, 1.5, 0.0]]), 4)
    with pytest.raises(GeometryError, match="one coordinate per grid axis"):
        trace_plan(_rectangle(), curve)


def test_boundary_curve_of_a_rectangle() -> None:
    curve = boundary_curve(_rectangle())
    # perimeter 2 (4 + 2)
    np.testing.assert_allclose(curve.weights.sum(), 12.0, rtol=1e-14)
    np.testing.assert_allclose(jnp.linalg.norm(curve.normals, axis=1), 1.0)
    centre = jnp.array([1.0, 1.0])
    outward = jnp.sum((curve.nodes - centre) * curve.normals, axis=1)
    assert bool(jnp.all(outward > 0))


@pytest.mark.parametrize(
    "grid",
    [
        RectilinearGrid([Axis(jnp.linspace(3.0, -1.0, 9)), Axis(jnp.arange(5.0))]),
        AffineGrid([20.0, 0.0, 100.0, 0.0, -20.0, 400.0], (6, 8)),
        AffineGrid([2.0, 0.5, 1.0, 0.3, 1.5, -2.0], (5, 6)),
    ],
    ids=["descending", "north-up", "sheared"],
)
def test_boundary_normals_point_out_on_any_orientation(grid) -> None:
    curve = boundary_curve(grid)
    centre = jnp.mean(curve.nodes, axis=0)
    outward = jnp.sum((curve.nodes - centre) * curve.normals, axis=1)
    assert bool(jnp.all(outward > 0))


@pytest.mark.slow
def test_the_divergence_theorem_holds_on_the_boundary() -> None:
    # u = (0.7 x − 0.2 y + 1, 0.4 x + 1.5 y − 2): ∇·u = 2.2 on an area of 8
    grid = _rectangle()
    curve = boundary_curve(grid, spacing=0.3)
    plan = trace_plan(grid, curve)
    u_x = plan(_linear_field(grid, (0.7, -0.2), 1.0))
    u_y = plan(_linear_field(grid, (0.4, 1.5), -2.0))
    # ∮ u · n dℓ = ∑_q Δs_q (u_q · n_q)
    normal_flow = u_x * curve.normals[:, 0] + u_y * curve.normals[:, 1]
    flux = curve.weights @ normal_flow
    np.testing.assert_allclose(flux, 2.2 * 8.0, rtol=1e-13)


def test_boundary_curve_needs_a_2d_grid_with_area() -> None:
    with pytest.raises(GeometryError, match="2-D"):
        boundary_curve(RectilinearGrid([Axis(jnp.arange(4.0))]))
    with pytest.raises(GeometryError, match="two nodes or more"):
        boundary_curve(RectilinearGrid([Axis(jnp.arange(4.0)), Axis(jnp.zeros(1))]))
    with pytest.raises(ValidationError, match="'spacing'"):
        inspect.unwrap(boundary_curve)(_rectangle(), spacing=0.0)


@pytest.mark.slow
@pytest.mark.parametrize(
    "grid",
    [
        AffineGrid([0.01, 0.0, -120.0, 0.0, -0.01, 40.0], (100, 100)),
        AffineGrid([0.3, 0.07, 7.0, -0.05, -0.27, 3.0], (17, 23)),
    ],
    ids=["0.01-degree", "sheared"],
)
def test_the_trace_on_an_affine_boundary_reads_no_nan(grid: AffineGrid) -> None:
    # pixel sizes not exact in binary put the hull's sides at indices like
    # −8e-16 unless the nodes are kept inside
    curve = boundary_curve(grid)
    rows, cols = grid.shape
    traced = trace_plan(grid, curve)(jnp.ones(rows * cols))
    assert not bool(jnp.any(jnp.isnan(traced)))
    a, b, _, d, e, _ = np.asarray(grid.transform).tolist()
    perimeter = 2.0 * ((cols - 1) * np.hypot(a, d) + (rows - 1) * np.hypot(b, e))
    np.testing.assert_allclose(curve.weights @ traced, perimeter, rtol=1e-13)
