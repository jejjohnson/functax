"""The coarse grid nested in a fine one, by vertex or by cell, for grid transfer.

Vertex nesting keeps every k-th node, so coarse node J sits on fine node kJ
and an axis of n nodes keeps (n − 1)/k + 1 of them, the layout of a
vertex-centred multigrid. Cell nesting merges every k fine cells into one
coarse cell, so a D-dimensional coarse cell holds k^D fine cells, the layout
of a block average. An axis that does not nest is refused, never padded or
cropped, since a silent pad changes a conservative total.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

from typing import Any, Literal

import jax.numpy as jnp
import numpy as np

from functax._src.geometry._types import AffineGrid, Axis, RectilinearGrid
from functax.exceptions import GeometryError, ValidationError


__all__ = [
    "NESTINGS",
    "coarsen_grid",
]


NESTINGS: tuple[str, ...] = ("vertex", "cell")
"""The two ways a coarse grid nests in a fine one."""


def _check_factor(factor: Any) -> int:
    """``factor`` as a Python int of at least 2."""
    is_int = isinstance(factor, int | np.integer) and not isinstance(factor, bool)
    if not is_int or factor < 2:
        msg = f"'factor' must be an integer of at least 2, got {factor!r}"
        raise ValidationError(msg)
    return int(factor)


def _nested_count(
    n: int, factor: int, nesting: str, *, closed: bool, name: str
) -> int:
    """The number of coarse nodes or cells, or a `GeometryError` naming the pad.

    Vertex nesting needs k | n − 1 on an open axis (both end nodes are kept)
    and k | n on a closed periodic one (the wrap cell joins the ends); cell
    nesting needs k | n.
    """
    if nesting == "vertex" and not closed:
        # n − 1 fine intervals into (n − 1)/k coarse ones
        remainder = (n - 1) % factor
        padding = (factor - remainder) % factor
        unit = "nodes"
        count = (n - 1) // factor + 1
    else:
        remainder = n % factor
        padding = (factor - remainder) % factor
        unit = "nodes" if nesting == "vertex" else "cells"
        count = n // factor
    if padding:
        rule = "k | n − 1" if nesting == "vertex" and not closed else "k | n"
        msg = (
            f"{name} has {n} {unit}, which do not nest by {nesting} with factor "
            f"{factor} ({rule}); pad it by {padding} {unit} to {n + padding}"
        )
        raise GeometryError(msg)
    return count


def _coarsen_axis(axis: Axis, factor: int, nesting: str, name: str) -> Axis:
    """One axis of the coarse grid."""
    n = axis.values.shape[0]
    closed = bool(axis.closed)
    _nested_count(n, factor, nesting, closed=closed, name=name)
    if nesting == "vertex":
        # x_J = x_{kJ}
        values = axis.values[::factor]
        return Axis(values, period=axis.period, epoch=axis.epoch, closed=axis.closed)
    # e_J = e_{kJ}, so coarse cell J is the union of fine cells kJ, …, kJ + k − 1
    edges = axis.cell_edges()[::factor]
    # the coarse node is the midpoint of its cell, ½ (e_J + e_{J+1})
    values = 0.5 * (edges[:-1] + edges[1:])
    return Axis(
        values, period=axis.period, epoch=axis.epoch, edges=edges, closed=axis.closed
    )


def _coarsen_affine(grid: AffineGrid, factor: int, nesting: str) -> AffineGrid:
    """The coarse `AffineGrid`: pixels k times larger, aligned by vertex or by cell."""
    rows, cols = grid.shape
    n_rows = _nested_count(rows, factor, nesting, closed=False, name="axis 0 (rows)")
    n_cols = _nested_count(cols, factor, nesting, closed=False, name="axis 1 (cols)")
    a, b, c, d, e, f = (grid.transform[k] for k in range(6))
    if nesting == "cell":
        # the corner stays, the pixel grows: T_H(u) = T(k u)
        offset_x = c
        offset_y = f
    else:
        # centre J on fine centre kJ: T_H(u) = T(k u + (1 − k)/2) per axis
        shift = 0.5 * (1 - factor)
        offset_x = c + (a + b) * shift
        offset_y = f + (d + e) * shift
    transform = jnp.stack(
        [factor * a, factor * b, offset_x, factor * d, factor * e, offset_y]
    )
    return AffineGrid(transform, (n_rows, n_cols))


def coarsen_grid(
    grid: AffineGrid | RectilinearGrid,
    *,
    factor: int = 2,
    nesting: Literal["vertex", "cell"] = "vertex",
) -> AffineGrid | RectilinearGrid:
    """The coarse grid nested in ``grid``, by vertex or by cell, with factor k.

    Vertex nesting keeps every k-th node, x_J = x_{kJ}, so an open axis of n
    nodes keeps (n − 1)/k + 1 of them with both end nodes, as gridax's
    multigrid does (n to (n + 1)/2 at k = 2); a closed periodic axis keeps
    n/k. Cell nesting merges k fine cells into one per axis, so each coarse
    cell holds k^D fine cells, its edges are every k-th fine edge,
    e_J = e_{kJ}, and its node is the midpoint of its edges. An `AffineGrid`
    keeps its orientation, with pixels k times larger.

    Args:
        grid: The fine grid.
        factor: k, the nesting factor per axis, at least 2.
        nesting: ``"vertex"`` (coarse nodes on fine nodes) or ``"cell"``
            (coarse cells made of whole fine cells).

    Returns:
        The coarse grid, of the same type as ``grid``.

    Raises:
        ValidationError: If ``factor`` is not an integer of at least 2 or
            ``nesting`` is unknown.
        GeometryError: If ``grid`` is not an `AffineGrid` or a
            `RectilinearGrid`, or an axis does not nest; the message names
            the padding that would make it nest. The grid is never padded or
            cropped, since that would change a conservative total.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, RectilinearGrid
        >>> from functax.transfer import coarsen_grid
        >>> fine = RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, 65))])
        >>> coarsen_grid(fine).shape
        (33,)

        Cell nesting at k = 3, as 20 m pixels into 60 m:

        >>> pixels = RectilinearGrid([Axis(jnp.arange(6.0) + 0.5)] * 2)
        >>> coarse = coarsen_grid(pixels, factor=3, nesting="cell")
        >>> coarse.shape, coarse.axes[0].edges.tolist()
        ((2, 2), [0.0, 3.0, 6.0])

        An axis that does not nest names the padding:

        >>> coarsen_grid(
        ...     RectilinearGrid([Axis(jnp.arange(64.0))])
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        functax.exceptions.GeometryError: axis 0 has 64 nodes, ...; pad it by 1 nodes to 65
    """
    factor = _check_factor(factor)
    if nesting not in NESTINGS:
        msg = f"'nesting' must be one of {list(NESTINGS)}, got {nesting!r}"
        raise ValidationError(msg)
    if isinstance(grid, AffineGrid):
        return _coarsen_affine(grid, factor, nesting)
    if isinstance(grid, RectilinearGrid):
        axes = tuple(
            _coarsen_axis(axis, factor, nesting, f"axis {index}")
            for index, axis in enumerate(grid.axes)
        )
        return RectilinearGrid(axes)
    msg = (
        "'grid' must be an AffineGrid or a RectilinearGrid, got "
        f"{type(grid).__name__}"
    )
    raise GeometryError(msg)
