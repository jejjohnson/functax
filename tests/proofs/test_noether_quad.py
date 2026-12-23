"""Proofs about quadrature rules: what they integrate exactly, on any nodes.

The rules have 3 or 4 nodes, the curves 3 vertices with 1 or 2 nodes per segment.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import noether

from functax.geometry import Axis, RectilinearGrid
from functax.quad import cell_area, polyline, simpson, trapezoid

from ._scalars import claim


NODES = {"x": (4,)}
RISING = (
    lambda x0, x1: noether.lt(x0, x1),
    lambda x1, x2: noether.lt(x1, x2),
    lambda x2, x3: noether.lt(x2, x3),
)


def _missed(rule: Any, power: int) -> Any:
    """∑ₙ wₙ xₙᵖ minus the integral of xᵖ between the end nodes, times p + 1."""
    x = rule.nodes
    exact = x[-1] ** (power + 1) - x[0] ** (power + 1)
    return (power + 1) * (rule.weights @ x**power) - exact


@claim(shapes=NODES)
def trapezoid_integrates_a_line(x: Any) -> Any:
    """The trapezoid rule is exact for x on nodes in any order."""
    return _missed(trapezoid(x), 1)


@claim("h", positive=("h",), false=True)
def trapezoid_integrates_a_parabola(h: Any) -> Any:
    """It is not for x²."""
    return _missed(trapezoid(jnp.stack([0.0 * h, h, 2.0 * h])), 2)


@claim(shapes={"x": (3,)}, given=RISING[:2])
def simpson_integrates_a_parabola(x: Any) -> Any:
    """Simpson's rule is exact for x² on uneven nodes."""
    return _missed(simpson(x), 2)


@claim("start", "h", positive=("h",))
def simpson_integrates_a_cubic(start: Any, h: Any) -> Any:
    """And for x³ on even ones."""
    return _missed(simpson(start + h * jnp.arange(3.0)), 3)


@claim("h", positive=("h",), false=True)
def uneven_simpson_integrates_a_cubic(h: Any) -> Any:
    """But not on uneven ones."""
    return _missed(simpson(jnp.stack([0.0 * h, h, 3.0 * h])), 3)


@claim(shapes=NODES, given=RISING)
def simpson_with_an_even_count_integrates_a_parabola(x: Any) -> Any:
    """Cartwright's correction of the last interval keeps x² exact."""
    return _missed(simpson(x), 2)


@claim(shapes={"corners": (3, 2), "wind": (2,)})
def normals_of_a_closed_curve_cancel(corners: Any, wind: Any) -> Any:
    """∮ n ds = 0 around a triangle, so a constant wind has no net outflow."""
    closed = jnp.concatenate([corners, corners[:1]])
    rule = polyline(closed, 1)
    return rule.weights @ (rule.normals @ wind)


@claim(shapes={"corners": (3, 2)})
def inflow_is_the_convergence_times_the_area(corners: Any) -> Any:
    """∮ x · n ds = −2 |Ω| around an anticlockwise triangle: the divergence theorem.

    The normal points to the left of the curve, so into the triangle.
    """
    rule = polyline(jnp.concatenate([corners, corners[:1]]), 1)
    inflow = rule.weights @ jnp.sum(rule.nodes * rule.normals, axis=1)
    side, other = corners[1] - corners[0], corners[2] - corners[0]
    return inflow + side[0] * other[1] - side[1] * other[0]


@claim(shapes={"ends": (2, 2), "k": (2,)})
def line_integral_of_a_gradient_is_the_difference(ends: Any, k: Any) -> Any:
    """∫ k · t ds = k · (b − a) along a segment, with t to the right of the normal."""
    rule = polyline(ends, 2)
    tangent = jnp.stack([rule.normals[:, 1], -rule.normals[:, 0]], axis=1)
    return rule.weights @ (tangent @ k) - k @ (ends[1] - ends[0])


@claim(shapes=NODES, given=RISING)
def cells_tile_the_axis(x: Any) -> Any:
    """The areas of the cells between 4 edges add up to the distance they span."""
    centres = 0.5 * (x[1:] + x[:-1])
    cells = cell_area(RectilinearGrid((Axis(centres, edges=x),)))
    return jnp.sum(cells.weights) - (x[3] - x[0])
