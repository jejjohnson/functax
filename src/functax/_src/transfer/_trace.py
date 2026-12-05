"""The trace γ: a field on a grid read on a curve, and the closed boundary of a grid.

The trace γu = u|_Γ is bounded from H¹(Ω) to H^(1/2)(Γ) but not from L²(Ω), so
the discrete trace reads from an interpolant that is at least continuous
(bilinear by default, never nearest). The curve is a `functax.quad.CurveRule`,
so the flux Φ = ∑_q Δs_q u_q · n_q through it is one rule sum, which integrix
does.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

import math
from typing import Any

import einx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from functax._src.geometry._affine import from_pixel, to_pixel
from functax._src.geometry._types import AffineGrid, Points, RectilinearGrid
from functax._src.interp._bases import NearestBasis
from functax._src.interp._plan import Plan
from functax._src.interp._policies import Policies
from functax._src.interp._schemes import Linear, LocalScheme, Scheme
from functax._src.quad._curve import CurveRule, polyline
from functax.exceptions import GeometryError, ValidationError


__all__ = [
    "boundary_curve",
    "trace_plan",
]


def _n_axes(grid: Any) -> int:
    """The number of axes of an `AffineGrid` or a `RectilinearGrid`."""
    if isinstance(grid, AffineGrid):
        return 2
    if isinstance(grid, RectilinearGrid):
        return len(grid.axes)
    msg = (
        f"'grid' must be an AffineGrid or a RectilinearGrid, got {type(grid).__name__}"
    )
    raise GeometryError(msg)


def trace_plan(
    grid: AffineGrid | RectilinearGrid,
    curve: CurveRule,
    *,
    scheme: Scheme | None = None,
    policies: Policies | None = None,
) -> Plan:
    """γ_h, the plan from a grid to the nodes of a curve rule; bilinear by default.

    Row q of the plan reads the field at the curve node x_q, so with the rule's
    weights Δs_q and normals n_q the flux of a field u carried by a velocity
    v through the curve is Φ = ∑_q Δs_q γ(u)_q (v_q · n_q). The adjoint sends
    a function on the curve to a line source on the grid.

    Args:
        grid: The grid the field lives on; a field on it is flat, row-major.
        curve: Γ, a `CurveRule` whose nodes are in the grid's coordinates
            (x, y) for an `AffineGrid` and in the order of the axes for a
            `RectilinearGrid`.
        scheme: The interpolation scheme; `Linear` by default. It must be
            continuous, so `Nearest` (or any local scheme with a nearest
            axis) is refused.
        policies: The plan's policies; ``Policies()`` by default, so a node
            outside the grid's nodes reads NaN.

    Returns:
        The `Plan`, from the flat grid to the N_Γ curve nodes.

    Raises:
        GeometryError: If ``grid`` is not an `AffineGrid` or a
            `RectilinearGrid`, or the curve's nodes do not have one
            coordinate per grid axis.
        ValidationError: If ``scheme`` is nearest-neighbour on any axis.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, RectilinearGrid
        >>> from functax.quad import polyline
        >>> from functax.transfer import trace_plan
        >>> grid = RectilinearGrid([Axis(jnp.arange(5.0))] * 2)
        >>> # u = x + 2y, read on the segment from (0.5, 1) to (3.5, 1)
        >>> x, y = jnp.meshgrid(jnp.arange(5.0), jnp.arange(5.0), indexing="ij")
        >>> field = (x + 2.0 * y).ravel()
        >>> transect = polyline(jnp.array([[0.5, 1.0], [3.5, 1.0]]), 3)
        >>> trace_plan(grid, transect)(field).tolist()
        [3.0, 4.0, 5.0]

        A nearest-neighbour trace is refused:

        >>> from functax.interp import Nearest
        >>> trace_plan(
        ...     grid, transect, scheme=Nearest()
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        functax.exceptions.ValidationError: the trace needs a continuous ...
    """
    n_axes = _n_axes(grid)
    nodes = curve.nodes
    if nodes.ndim != 2 or nodes.shape[1] != n_axes:
        msg = (
            f"'curve' must have one coordinate per grid axis ({n_axes}), got "
            f"nodes of shape {nodes.shape}"
        )
        raise GeometryError(msg)
    scheme = Linear() if scheme is None else scheme
    if isinstance(scheme, LocalScheme):
        nearest = any(isinstance(basis, NearestBasis) for basis in scheme.bases(n_axes))
        if nearest:
            msg = (
                "the trace needs a continuous interpolant (it is not bounded on "
                f"L²), but {type(scheme).__name__} is nearest-neighbour on an "
                "axis; use Linear (the default) or a smoother scheme"
            )
            raise ValidationError(msg)
    return scheme.plan(grid, Points(nodes), policies=policies)


def _point(x: Any, y: Any) -> Any:
    """One 2-D point from two scalars."""
    return einx.id(", -> (1 + 1)", x, y)


def _corners(grid: AffineGrid | RectilinearGrid) -> list[Any]:
    """The four corners of the grid's node hull, each (2,), in its coordinates.

    In the order (0, 0), (0, 1), (1, 1), (1, 0) of (first index, second index):
    clockwise in the plane of the two coordinates when the grid keeps their
    orientation.
    """
    if isinstance(grid, AffineGrid):
        a, b, c, d, e, f = (grid.transform[k] for k in range(6))
        rows, cols = grid.shape
        corners = []
        for row, col in (
            (0.5, 0.5),
            (0.5, cols - 0.5),
            (rows - 0.5, cols - 0.5),
            (rows - 0.5, 0.5),
        ):
            # the pixel centre T(j + ½, i + ½) = (a j + b i + c, d j + e i + f)
            x = a * col + b * row + c
            y = d * col + e * row + f
            corners.append(_point(x, y))
        return corners
    first, second = grid.axes
    lo_0 = jnp.min(first.values)
    hi_0 = jnp.max(first.values)
    lo_1 = jnp.min(second.values)
    hi_1 = jnp.max(second.values)
    return [
        _point(lo_0, lo_1),
        _point(lo_0, hi_1),
        _point(hi_0, hi_1),
        _point(hi_0, lo_1),
    ]


def _default_spacing(grid: AffineGrid | RectilinearGrid) -> float:
    """The smallest node spacing of the grid, on the host."""
    if isinstance(grid, AffineGrid):
        a, b, _, d, e, _ = np.asarray(grid.transform).tolist()
        # ‖(a, d)‖ along a row, ‖(b, e)‖ along a column
        return float(min(math.hypot(a, d), math.hypot(b, e)))
    spacings = [np.min(np.abs(np.diff(np.asarray(axis.values)))) for axis in grid.axes]
    return float(min(spacings))


def boundary_curve(
    grid: AffineGrid | RectilinearGrid, *, spacing: float | None = None
) -> CurveRule:
    """The closed curve ∂Ω of a 2-D grid, with arc lengths and outward normals.

    Ω is the hull of the grid's nodes (the rectangle [x₀, x_{N−1}] ×
    [y₀, y_{M−1}] of a `RectilinearGrid`, the parallelogram of pixel centres of
    an `AffineGrid`), which is where a trace reads without leaving the data.
    Each side is cut into ⌈ℓ/spacing⌉ segments with a midpoint node each, so
    the rule integrates a function linear along each side exactly, and by the
    divergence theorem ∑_q Δs_q (u_q · n_q) = ∫_Ω ∇·u dA for a linear u.

    Args:
        grid: A 2-D grid.
        spacing: The longest segment, in the grid's units; by default the
            smallest node spacing of the grid.

    Returns:
        The `CurveRule`, traversed so that every normal points out of Ω.

    Raises:
        GeometryError: If ``grid`` is not an `AffineGrid` or a 2-D
            `RectilinearGrid`, or its node hull has no area (one node on an
            axis).
        ValidationError: If ``spacing`` is not positive and finite.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, RectilinearGrid
        >>> from functax.transfer import boundary_curve
        >>> grid = RectilinearGrid([Axis(jnp.arange(4.0)), Axis(jnp.arange(3.0))])
        >>> curve = boundary_curve(grid)
        >>> curve.nodes.shape, float(curve.weights.sum())
        ((10, 2), 10.0)
        >>> # the first side runs along axis 1 at the low end of axis 0
        >>> curve.normals[0].tolist()
        [-1.0, 0.0]
    """
    if _n_axes(grid) != 2:
        msg = f"'grid' must be 2-D for a boundary curve, got {_n_axes(grid)} axes"
        raise GeometryError(msg)
    if min(grid.shape) < 2:
        msg = f"'grid' must have two nodes or more per axis, got shape {grid.shape}"
        raise GeometryError(msg)
    if spacing is None:
        spacing = _default_spacing(grid)
    elif not (math.isfinite(spacing) and spacing > 0):
        msg = f"'spacing' must be positive and finite, got {spacing!r}"
        raise ValidationError(msg)
    corners = _corners(grid)
    # twice the signed area, ∑ₖ (xₖ yₖ₊₁ − xₖ₊₁ yₖ), positive when counter-clockwise
    twice_area = sum(
        float(corners[k][0] * corners[(k + 1) % 4][1])
        - float(corners[(k + 1) % 4][0] * corners[k][1])
        for k in range(4)
    )
    # polyline's normal is the tangent turned left, so outward needs clockwise
    if twice_area > 0:
        corners = [corners[0], corners[3], corners[2], corners[1]]
    sides = []
    for index in range(4):
        start = corners[index]
        end = corners[(index + 1) % 4]
        # ℓ = ‖end − start‖
        step = end - start
        length = math.sqrt(float(einx.sum("[dim]", step * step)))
        count = max(1, math.ceil(length / spacing - 1e-9))
        vertices = einx.id("dim, dim -> (1 + 1) dim", start, end)
        sides.append(polyline(vertices, count))
    pattern = "a dim, b dim, c dim, e dim -> (a + b + c + e) dim"
    nodes = einx.id(pattern, *(side.nodes for side in sides))
    weights = einx.id(
        "a, b, c, e -> (a + b + c + e)", *(side.weights for side in sides)
    )
    normals = einx.id(pattern, *(side.normals for side in sides))
    if isinstance(grid, AffineGrid):
        nodes = _onto_hull(grid, nodes)
    return CurveRule(nodes, weights, normals)


def _onto_hull(grid: AffineGrid, nodes: Float[Array, "node dim"]) -> Any:
    """``nodes`` moved just inside the hull of the pixel centres, in index space.

    The corners are pixel centres in world coordinates, so a node on a side
    maps back through the inverse transform to an index like −8 × 10⁻¹⁶ when
    the pixel size is not exact in binary, and a trace reads NaN there. Each
    node's fractional (row, col) is clipped to [η, n − 1 − η], with η a few
    roundings of the inverse map in pixels, and mapped forward again.
    """
    rows, cols = grid.shape
    a, b, c, d, e, f = np.asarray(grid.transform).tolist()
    # the rounding of x / pixel size, in pixels: ε max(|x|, |y|) / min side
    side = min(math.hypot(a, d), math.hypot(b, e))
    extent = float(np.max(np.abs(np.asarray(nodes)))) + abs(c) + abs(f)
    epsilon = float(np.finfo(np.asarray(nodes).dtype).eps)
    margin = 64.0 * epsilon * max(1.0, extent / side)
    rowcol = to_pixel(grid.transform, nodes)
    row = jnp.clip(rowcol[:, 0], margin, rows - 1 - margin)
    col = jnp.clip(rowcol[:, 1], margin, cols - 1 - margin)
    inside = einx.id("node, node -> node (1 + 1)", row, col)
    return from_pixel(grid.transform, inside)
