"""Sliding-window statistics on grids: the window stack, a reduction over it,
and the median and percentile filters.

The stack holds every window centred on every cell along a new last axis,
built from the w shifted slices of the padded field (no gather), so it runs
on NumPy and traces in JAX. It costs N · w values; ``chunk`` caps that by
building it for blocks of the leading filtered axis in turn.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

from functax._src._backend import is_tracer
from functax._src.filter._boundary import (
    as_float_array,
    check_boundary,
    normalise_axes,
    pad_axis,
    per_axis,
)
from functax.exceptions import ValidationError


__all__ = [
    "median_filter",
    "percentile_filter",
    "sliding_windows",
    "window_map",
]


def _check_sizes(window: Any, count: int) -> tuple[int, ...]:
    """One positive odd window length per filtered axis."""
    sizes = per_axis(window, count, "window")
    for size in sizes:
        if isinstance(size, bool) or int(size) != size or size < 1 or size % 2 == 0:
            msg = f"'window' must be positive odd integers, got {window}"
            raise ValidationError(msg)
    return tuple(int(size) for size in sizes)


def _pad(
    xp: ModuleType,
    x: Any,
    axes: tuple[int, ...],
    sizes: tuple[int, ...],
    boundaries: tuple[str, ...],
    cval: float,
) -> Any:
    """``x`` extended by each window radius along its filtered axis."""
    for axis, size, boundary in zip(axes, sizes, boundaries, strict=True):
        radius = size // 2
        x = pad_axis(xp, x, axis, radius, radius, boundary, cval)
    return x


def _stack(
    xp: ModuleType,
    padded: Any,
    shape: tuple[int, ...],
    axes: tuple[int, ...],
    sizes: tuple[int, ...],
) -> Any:
    """The w windows of ``padded`` cropped to ``shape``, stacked on a last axis."""
    slices = []
    for offsets in itertools.product(*(range(size) for size in sizes)):
        index = [slice(0, length) for length in shape]
        for axis, offset in zip(axes, offsets, strict=True):
            index[axis] = slice(offset, offset + shape[axis])
        slices.append(padded[tuple(index)])
    # not einx: a Python list of w arrays becomes one new axis
    return xp.stack(slices, axis=-1)


def _setup(
    x: Any, window: Any, axes: Any, boundary: Any
) -> tuple[ModuleType, Any, tuple[int, ...], tuple[int, ...], tuple[str, ...]]:
    """The namespace, the field, the axes, the sizes and the boundaries, checked."""
    xp, x = as_float_array(x)
    axes = normalise_axes(x.ndim, axes)
    sizes = _check_sizes(window, len(axes))
    boundaries = tuple(
        check_boundary(b) for b in per_axis(boundary, len(axes), "boundary")
    )
    return xp, x, axes, sizes, boundaries


def sliding_windows(
    x: Any,
    window: int | Sequence[int],
    *,
    axes: int | Sequence[int] | None = None,
    boundary: str | Sequence[str] = "reflect",
    cval: float = 0.0,
) -> Any:
    """Every window centred on every cell, flattened along a new last axis.

        windows(x)(p, :) = [x(p + q)]_{q ∈ W}

    with W the offsets of a centred box (odd length per filtered axis), in
    row-major order, and x beyond the grid given by ``boundary``. The stack
    holds N · w values for N cells and w = ∏ᵢ windowᵢ: a 7 × 7 window on a
    4000 × 4000 float32 image is 4000 · 4000 · 49 · 4 B ≈ 3.1 GB, so use
    `window_map` with ``chunk`` for large fields.

    Args:
        x: The field, NumPy or JAX; the output has its namespace and dtype.
        window: The odd window length in cells, one or one per filtered axis.
        axes: The axes to filter; ``None`` filters every axis.
        boundary: The extension beyond the grid, one name or one per axis.
        cval: The value beyond the grid for ``"constant"``.

    Returns:
        The windows, the shape of ``x`` plus a last axis of length w.

    Raises:
        ValidationError: If a window length is not a positive odd integer, or
            another argument is malformed.

    Examples:
        >>> import numpy as np
        >>> from functax.filter import sliding_windows
        >>> sliding_windows(np.ones((4, 5)), 3).shape
        (4, 5, 9)

        One axis, with the edge repeated:

        >>> sliding_windows(np.arange(4.0), 3, boundary="nearest")[0]
        array([0., 0., 1.])

        On JAX it traces under ``jit``:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> jax.jit(lambda v: sliding_windows(v, (3, 1)))(jnp.ones((4, 5))).shape
        (4, 5, 3)
    """
    xp, x, axes, sizes, boundaries = _setup(x, window, axes, boundary)
    padded = _pad(xp, x, axes, sizes, boundaries, cval)
    return _stack(xp, padded, x.shape, axes, sizes)


def _chunked(
    xp: ModuleType,
    reduce: Callable[[Any], Any],
    padded: Any,
    shape: tuple[int, ...],
    axes: tuple[int, ...],
    sizes: tuple[int, ...],
    chunk: int,
) -> Any:
    """``reduce`` of the windows, built for ``chunk`` cells of ``axes[0]`` at a time."""
    lead = axes[0]
    length = shape[lead]
    halo = sizes[0] - 1
    blocks = math.ceil(length / chunk)
    block_shape = list(shape)
    block_shape[lead] = chunk
    block_shape = tuple(block_shape)
    if xp.__name__ == "numpy":
        outs = []
        for block in range(blocks):
            start = block * chunk
            rows = min(chunk, length - start)
            index = [slice(None)] * padded.ndim
            index[lead] = slice(start, start + rows + halo)
            part_shape = list(shape)
            part_shape[lead] = rows
            part = _stack(xp, padded[tuple(index)], tuple(part_shape), axes, sizes)
            outs.append(reduce(part))
        # not einx: a Python list of blocks of varying length
        return xp.concatenate(outs, axis=lead)
    import jax

    # pad the leading axis to whole blocks; the extra cells are cropped below
    extra = blocks * chunk - length
    padded = pad_axis(xp, padded, lead, 0, extra, "nearest")

    def one(block: Any) -> Any:
        part = jax.lax.dynamic_slice_in_dim(padded, block * chunk, chunk + halo, lead)
        return reduce(_stack(xp, part, block_shape, axes, sizes))

    out = jax.lax.map(one, xp.arange(blocks))
    # not einx: the block axis joins the leading filtered axis at its position
    out = xp.moveaxis(out, 0, lead)
    merged = list(out.shape)
    merged[lead : lead + 2] = [blocks * chunk]
    out = xp.reshape(out, merged)
    index = [slice(None)] * out.ndim
    index[lead] = slice(0, length)
    return out[tuple(index)]


def window_map(
    reduce: Callable[[Any], Any],
    x: Any,
    window: int | Sequence[int],
    *,
    axes: int | Sequence[int] | None = None,
    boundary: str | Sequence[str] = "reflect",
    cval: float = 0.0,
    mask: Any = None,
    chunk: int | None = None,
) -> Any:
    """Reduce every window of ``x`` to one value per cell.

        y(p) = reduce([x(p + q)]_{q ∈ W})

    ``reduce`` takes the stack of `sliding_windows`, the shape of ``x`` plus
    a last axis of the w window values, and returns the shape of ``x``.
    Masked cells (and NaN) arrive as NaN, so a NaN-aware reduction
    (``np.nanmax``, ``jnp.nanmean``) skips them; beyond the grid a
    ``"constant"`` boundary gives ``cval``, a valid value.

    Args:
        reduce: The reduction over the last axis, in the namespace of ``x``.
        x: The field, NumPy or JAX.
        window: The odd window length in cells, one or one per filtered axis.
        axes: The axes to filter; ``None`` filters every axis.
        boundary: The extension beyond the grid, one name or one per axis.
        cval: The value beyond the grid for ``"constant"``.
        mask: True where ``x`` is valid, the shape of ``x``.
        chunk: Build the windows for this many cells of the first filtered
            axis at a time (a loop in NumPy, ``lax.map`` in JAX), so memory
            is chunk / N of the whole stack; ``None`` builds it at once.

    Returns:
        The reduced field, the shape of ``x``.

    Raises:
        ValidationError: If ``chunk`` is not a positive integer, ``mask`` has
            the wrong shape, or another argument is malformed.

    Examples:
        The local maximum over a 3 × 3 window:

        >>> import numpy as np
        >>> from functax.filter import window_map
        >>> x = np.zeros((5, 5))
        >>> x[2, 2] = 1.0
        >>> y = window_map(lambda w: np.nanmax(w, axis=-1), x, 3)
        >>> int(y.sum())
        9

        Chunked, the result is the same:

        >>> field = np.random.default_rng(0).normal(size=(7, 6))
        >>> mean = lambda w: np.mean(w, axis=-1)
        >>> bool(
        ...     np.allclose(
        ...         window_map(mean, field, 3, chunk=2), window_map(mean, field, 3)
        ...     )
        ... )
        True

        On JAX it differentiates through a smooth reduction:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> f = lambda v: window_map(lambda w: jnp.mean(w, axis=-1), v, 3).sum()
        >>> jax.grad(f)(jnp.ones(5)).shape
        (5,)
    """
    xp, x, axes, sizes, boundaries = _setup(x, window, axes, boundary)
    if chunk is not None and (
        isinstance(chunk, bool) or int(chunk) != chunk or chunk < 1
    ):
        msg = f"'chunk' must be a positive integer, got {chunk}"
        raise ValidationError(msg)
    if mask is not None:
        mask = xp.asarray(mask)
        if mask.shape != x.shape:
            msg = f"'mask' must have the shape of 'x' {x.shape}, got {mask.shape}"
            raise ValidationError(msg)
        x = xp.where(mask.astype(bool), x, xp.full_like(x, xp.nan))
    padded = _pad(xp, x, axes, sizes, boundaries, cval)
    if chunk is None or chunk >= x.shape[axes[0]]:
        return reduce(_stack(xp, padded, x.shape, axes, sizes))
    return _chunked(xp, reduce, padded, x.shape, axes, sizes, int(chunk))


def _has_nan(xp: ModuleType, x: Any, mask: Any) -> bool:
    """Whether a NaN-aware reduction is needed: a mask, a NaN, or a traced field."""
    return mask is not None or is_tracer(x) or bool(xp.any(xp.isnan(x)))


def _quiet(reduce: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """``reduce`` without NumPy's warning for a window with no valid value."""

    def wrapped(windows: Any) -> Any:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
            return reduce(windows)

    return wrapped


def median_filter(
    x: Any,
    window: int | Sequence[int],
    *,
    axes: int | Sequence[int] | None = None,
    boundary: str | Sequence[str] = "reflect",
    cval: float = 0.0,
    mask: Any = None,
    chunk: int | None = None,
) -> Any:
    """The median of the valid values in every centred window.

        y(p) = Q₀.₅{x(p + q) : q ∈ W, x(p + q) valid}

    It equals ``scipy.ndimage.median_filter(x, size=window, mode=boundary)``
    when every cell is valid. A window with no valid value gives NaN. The
    window stack costs N · w values; see `sliding_windows` and ``chunk``.

    Args:
        x: The field, NumPy or JAX; the output has its namespace and dtype.
        window: The odd window length in cells, one or one per filtered axis.
        axes: The axes to filter; ``None`` filters every axis.
        boundary: The extension beyond the grid, one name or one per axis.
        cval: The value beyond the grid for ``"constant"``.
        mask: True where ``x`` is valid, the shape of ``x``; NaN is invalid too.
        chunk: Cells of the first filtered axis per block, see `window_map`.

    Returns:
        The filtered field, the shape of ``x``.

    Raises:
        ValidationError: As `window_map`.

    Examples:
        A spike is removed:

        >>> import numpy as np
        >>> from functax.filter import median_filter
        >>> x = np.array([1.0, 1.0, 9.0, 1.0, 1.0])
        >>> median_filter(x, 3)
        array([1., 1., 1., 1., 1.])

        Masked cells are skipped:

        >>> mask = np.array([True, True, False, True, True])
        >>> bool(np.allclose(median_filter(x, 3, mask=mask), 1.0))
        True

        On JAX it traces under ``jit``:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> jax.jit(lambda v: median_filter(v, (3, 3)))(jnp.ones((4, 4))).shape
        (4, 4)

    References:
        Tukey, J. W. (1977), *Exploratory Data Analysis*, Addison-Wesley.
    """
    xp, x = as_float_array(x)
    if _has_nan(xp, x, mask):
        reduce = _quiet(lambda w: xp.nanmedian(w, axis=-1))
    else:
        reduce = lambda w: xp.median(w, axis=-1)
    return window_map(
        reduce,
        x,
        window,
        axes=axes,
        boundary=boundary,
        cval=cval,
        mask=mask,
        chunk=chunk,
    )


def percentile_filter(
    x: Any,
    q: float,
    window: int | Sequence[int],
    *,
    axes: int | Sequence[int] | None = None,
    boundary: str | Sequence[str] = "reflect",
    cval: float = 0.0,
    mask: Any = None,
    chunk: int | None = None,
) -> Any:
    """The q-th percentile of the valid values in every centred window.

        y(p) = Q_{q/100}{x(p + q′) : q′ ∈ W, x(p + q′) valid}

    with linear interpolation between order statistics, NumPy's default.
    SciPy's ``percentile_filter`` picks one order statistic instead, so the
    two agree when q (w − 1) / 100 is an integer (the median, the quartiles
    of a 3 × 3 window). A window with no valid value gives NaN.

    Args:
        x: The field, NumPy or JAX; the output has its namespace and dtype.
        q: The percentile, in [0, 100].
        window: The odd window length in cells, one or one per filtered axis.
        axes: The axes to filter; ``None`` filters every axis.
        boundary: The extension beyond the grid, one name or one per axis.
        cval: The value beyond the grid for ``"constant"``.
        mask: True where ``x`` is valid, the shape of ``x``; NaN is invalid too.
        chunk: Cells of the first filtered axis per block, see `window_map`.

    Returns:
        The filtered field, the shape of ``x``.

    Raises:
        ValidationError: If ``q`` is outside [0, 100], or as `window_map`.

    Examples:
        >>> import numpy as np
        >>> from functax.filter import percentile_filter
        >>> x = np.arange(5.0)
        >>> percentile_filter(x, 100.0, 3, boundary="nearest")
        array([1., 2., 3., 4., 4.])

        The 0th percentile is the local minimum:

        >>> percentile_filter(x, 0.0, 3, boundary="nearest")
        array([0., 0., 1., 2., 3.])
    """
    if not 0.0 <= q <= 100.0:
        msg = f"'q' must be in [0, 100], got {q}"
        raise ValidationError(msg)
    xp, x = as_float_array(x)
    if _has_nan(xp, x, mask):
        reduce = _quiet(lambda w: xp.nanpercentile(w, q, axis=-1))
    else:
        reduce = lambda w: xp.percentile(w, q, axis=-1)
    return window_map(
        reduce,
        x,
        window,
        axes=axes,
        boundary=boundary,
        cval=cval,
        mask=mask,
        chunk=chunk,
    )
