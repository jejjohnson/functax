"""Laplace and biharmonic gap fills on SciPy, solved directly on the hole pixels.

The discrete problem is the one of `fill_gaps`: the five-point Laplacian ∇² with
mirror edges, or periodic on an axis that wraps. With y₀ the image zeroed in the
holes, Q the columns of the hole pixels and z their values,

    laplace:     −Qᵀ∇²Q z = Qᵀ∇²y₀,
    biharmonic:  (∇²Q)ᵀ(∇²Q) z = −(∇²Q)ᵀ∇²y₀.

A row reaches one pixel (Laplace) or two (biharmonic), so the system holds the
hole pixels only, and its cost follows the holes and not the image. The holes set
the matrix, which makes the work irregular, so it runs on SciPy without JAX.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from functax._src._backend import import_scipy
from functax.exceptions import ValidationError


__all__ = ["FILL_METHODS", "check_fill_options", "fill_gaps_direct"]


FILL_METHODS: tuple[str, ...] = ("laplace", "biharmonic")
"""The gap fills: ∇²x = 0 or ∇⁴x = 0 in the holes."""

# (row, col) steps to the four neighbours of the five-point Laplacian
_NEIGHBOUR_STEPS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def check_fill_options(method: str, periodic: Any) -> tuple[bool, bool]:
    """``periodic`` as a tuple, once ``method`` and ``periodic`` are valid.

    Raises:
        ValidationError: If ``method`` is not in `FILL_METHODS`, or ``periodic``
            is not two booleans.

    Examples:
        >>> from functax._src.project._fill_direct import check_fill_options
        >>> check_fill_options("laplace", [False, True])
        (False, True)
    """
    if method not in FILL_METHODS:
        msg = f"'method' must be one of {FILL_METHODS}, got {method!r}"
        raise ValidationError(msg)
    periodic = tuple(periodic)
    if len(periodic) != 2 or not all(isinstance(wraps, bool) for wraps in periodic):
        msg = f"'periodic' must be two booleans (row, col), got {periodic!r}"
        raise ValidationError(msg)
    return periodic


def fill_gaps_direct(
    image: Any,
    *,
    mask: Any,
    method: str = "laplace",
    periodic: tuple[bool, bool] = (False, False),
) -> np.ndarray:
    """The image with its holes filled by a sparse direct solve on SciPy.

    It solves the equations of `fill_gaps`, ∇²x = 0 (Laplace) or ∇⁴x = 0
    (biharmonic) in the holes with the observed pixels fixed, by one
    factorisation instead of an iteration to a tolerance. The biharmonic system
    is worse conditioned, so it loses digits in a very wide hole: 200 × 200
    pixels of a constant, filled from one corner, are off by about 4e-8
    relative. Use it for a fill that runs once per field: it needs the
    ``functax[scipy]`` extra and not JAX. Use `fill_gaps` inside a compiled
    function, or where a gradient must pass through the fill. Hole values in
    ``image`` (NaN or not) are never read.

    Algorithm:
        1. ∇²Q, the Laplacian's columns at the hole pixels.
        2. ∇²y₀ at the rows ∇²Q touches, from the observed pixels.
        3. Assemble the symmetric positive definite system in z and factorise
           it once; every leading index of ``image`` is a right-hand side.

    Args:
        image: y, the image, ``(..., row, col)``; its hole pixels are ignored.
        mask: True at the observed pixels, ``(row, col)``, shared by every
            leading index.
        method: ``"laplace"`` or ``"biharmonic"``.
        periodic: Whether the rows and the columns wrap, ``(row, col)``;
            ``(False, True)`` joins the east and west edges of a global
            longitude grid. Mirror edges on both axes by default.

    Returns:
        x, a new float64 NumPy array: the observed pixels unchanged and the
        holes filled.

    Raises:
        ValidationError: If ``image`` is not a real array with at least two
            axes, ``mask`` is not boolean with the shape of its last two,
            ``method`` is unknown, ``periodic`` is not two booleans, or no
            pixel is observed.
        MissingExtraError: If there is a hole to fill and SciPy (the
            ``functax[scipy]`` extra) is missing.

    Examples:
        >>> import numpy as np
        >>> from functax.project import fill_gaps_direct
        >>> # one row [0, 1, ?, ?, 0]: linear between the samples, or a cubic
        >>> image = np.array([[0.0, 1.0, np.nan, np.nan, 0.0]])
        >>> observed = np.isfinite(image)
        >>> filled = fill_gaps_direct(image, mask=observed)
        >>> bool(np.allclose(filled, [[0.0, 1.0, 2 / 3, 1 / 3, 0.0]]))
        True
        >>> smooth = fill_gaps_direct(image, mask=observed, method="biharmonic")
        >>> bool(np.allclose(smooth, [[0.0, 1.0, 1.0, 0.5, 0.0]]))
        True
        >>> # a ring of four [0, ?, 3, ?]: each hole sits between 0 and 3
        >>> ring = np.array([[0.0, np.nan, 3.0, np.nan]])
        >>> wrapped = fill_gaps_direct(
        ...     ring, mask=np.isfinite(ring), periodic=(False, True)
        ... )
        >>> bool(np.allclose(wrapped, [[0.0, 1.5, 3.0, 1.5]]))
        True
    """
    image = np.asarray(image)
    mask = np.asarray(mask)
    if image.ndim < 2:
        msg = f"'image' must be (..., row, col), got shape {image.shape}"
        raise ValidationError(msg)
    if image.dtype.kind not in "biuf":
        msg = f"'image' must hold real numbers, got dtype {image.dtype}"
        raise ValidationError(msg)
    if mask.shape != image.shape[-2:] or mask.dtype != np.bool_:
        msg = (
            f"'mask' must be boolean with the shape {image.shape[-2:]} of the last "
            f"two axes of 'image', got {mask.dtype} {mask.shape}"
        )
        raise ValidationError(msg)
    periodic = check_fill_options(method, periodic)
    if not mask.any():
        msg = "'mask' must mark at least one observed pixel"
        raise ValidationError(msg)
    filled = np.array(image, dtype=np.float64, order="C")
    holes = np.flatnonzero(~mask)
    if holes.size == 0:
        return filled
    sparse = import_scipy("sparse", needed_by="fill_gaps_direct")
    linalg = import_scipy("sparse.linalg", needed_by="fill_gaps_direct")
    # y₀, one row per leading index; a view, so writing its holes fills ``filled``
    fields = filled.reshape(-1, mask.size)
    fields[:, holes] = 0.0

    # --- ∇²Q, on the rows it touches ---
    unknowns = np.arange(holes.size)
    n_neighbours = np.zeros(holes.size)
    touched = []
    touched_by = []
    for neighbour, exists in _neighbours(holes, mask.shape, periodic):
        n_neighbours += exists
        touched.append(neighbour[exists])
        touched_by.append(unknowns[exists])
    ones = np.ones(sum(pixels.size for pixels in touched))
    entries = np.concatenate([ones, -n_neighbours])
    entry_pixels = np.concatenate([*touched, holes])
    entry_columns = np.concatenate([*touched_by, unknowns])
    rows, entry_rows = np.unique(entry_pixels, return_inverse=True)
    # repeated entries add up: both neighbours are one pixel on a ring of two
    hole_laplacian = sparse.csc_matrix(
        (entries, (entry_rows, entry_columns)), shape=(rows.size, holes.size)
    )

    # --- ∇²y₀ on the same rows ---
    observed_laplacian = np.zeros((fields.shape[0], rows.size))
    for neighbour, exists in _neighbours(rows, mask.shape, periodic):
        here = rows[exists]
        there = neighbour[exists]
        observed_laplacian[:, exists] += fields[:, there] - fields[:, here]

    # --- the system in z ---
    if method == "laplace":
        hole_rows = np.searchsorted(rows, holes)
        # −Qᵀ∇²Q
        system = -hole_laplacian[hole_rows]
        # Qᵀ∇²y₀
        rhs = observed_laplacian[:, hole_rows].T
    else:
        # (∇²Q)ᵀ(∇²Q)
        system = hole_laplacian.T @ hole_laplacian
        # −(∇²Q)ᵀ∇²y₀
        rhs = -(hole_laplacian.T @ observed_laplacian.T)
    # symmetric positive definite: a symmetric ordering, and no pivoting
    factor = linalg.splu(
        system.tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    # x = y₀ + Qz
    fields[:, holes] = factor.solve(rhs).T
    return filled


def _neighbours(
    pixels: np.ndarray, shape: tuple[int, ...], periodic: tuple[bool, bool]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The four neighbours of flat pixel indices, and whether each one exists.

    A neighbour past a mirror edge does not exist: its ghost value is the edge
    pixel's own, so the difference is zero.
    """
    n_row, n_col = shape
    wraps_row, wraps_col = periodic
    row, col = np.divmod(pixels, n_col)
    neighbours = []
    for row_step, col_step in _NEIGHBOUR_STEPS:
        next_row = row + row_step
        next_col = col + col_step
        exists = np.ones(pixels.size, dtype=bool)
        if wraps_row:
            next_row = next_row % n_row
        else:
            exists &= (next_row >= 0) & (next_row < n_row)
        if wraps_col:
            next_col = next_col % n_col
        else:
            exists &= (next_col >= 0) & (next_col < n_col)
        neighbours.append((next_row * n_col + next_col, exists))
    return neighbours
