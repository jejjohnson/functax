"""Separable linear filters on grids: 1-D correlation, Gaussian and box smoothing.

A multi-axis filter here is a 1-D correlation applied once per filtered axis,
which is exact for a separable kernel k(q) = ∏ᵢ kᵢ(qᵢ). Each 1-D pass extends
the field by the kernel radius with a boundary mode and sums the shifted
slices, O(N · r) per axis with no FFT, so it runs on NumPy and traces in JAX.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from types import ModuleType
from typing import Any

import numpy as np

from functax._src.filter._boundary import (
    as_float_array,
    check_boundary,
    normalise_axes,
    normalised,
    pad_axis,
    per_axis,
    window_slice,
)
from functax.exceptions import ValidationError


__all__ = [
    "box_filter",
    "box_kernel",
    "correlate1d",
    "gaussian_filter",
    "gaussian_kernel",
    "local_moments",
]


def gaussian_kernel(sigma: float, *, truncate: float = 4.0) -> np.ndarray:
    """The 2r + 1 weights of a sampled Gaussian, normalised to sum to 1.

        r = ⌊truncate · σ + 0.5⌋,   wⱼ = exp(−j² / 2σ²) / ∑ᵢ exp(−i² / 2σ²),
        j = −r … r

    This is the radius rule of ``scipy.ndimage.gaussian_filter``, so the two
    agree tap for tap. A width of 0 gives the identity kernel ``[1.0]``.

    Args:
        sigma: The standard deviation σ ≥ 0, in grid cells.
        truncate: The radius in units of σ.

    Returns:
        The weights w, a float64 NumPy array of odd length.

    Raises:
        ValidationError: If ``sigma`` or ``truncate`` is negative or not finite.

    Examples:
        >>> from functax.filter import gaussian_kernel
        >>> gaussian_kernel(1.0).shape
        (9,)
        >>> float(gaussian_kernel(2.0, truncate=3.0).sum())
        1.0
        >>> gaussian_kernel(0.0)
        array([1.])
    """
    if not (math.isfinite(sigma) and sigma >= 0.0):
        msg = f"'sigma' must be finite and non-negative, got {sigma}"
        raise ValidationError(msg)
    if not (math.isfinite(truncate) and truncate >= 0.0):
        msg = f"'truncate' must be finite and non-negative, got {truncate}"
        raise ValidationError(msg)
    if sigma == 0.0:
        return np.ones(1)
    radius = int(truncate * sigma + 0.5)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    # e^(−j² / 2σ²)
    weights = np.exp(-0.5 / (sigma * sigma) * offsets**2)
    return weights / weights.sum()


def box_kernel(size: int) -> np.ndarray:
    """The ``size`` equal weights 1/size of a centred moving average.

    Args:
        size: The window length, odd so the window is centred on its cell.

    Returns:
        The weights, a float64 NumPy array of length ``size``.

    Raises:
        ValidationError: If ``size`` is not a positive odd integer.

    Examples:
        >>> from functax.filter import box_kernel
        >>> box_kernel(3).shape
        (3,)
        >>> bool((box_kernel(5) == 0.2).all())
        True
    """
    if isinstance(size, bool) or int(size) != size or size < 1 or size % 2 == 0:
        msg = f"'size' must be a positive odd integer, got {size}"
        raise ValidationError(msg)
    return np.full(int(size), 1.0 / size)


def _correlate_axis(
    xp: ModuleType, x: Any, weights: Any, axis: int, boundary: str, cval: float
) -> Any:
    """y(p) = ∑ⱼ wⱼ x(p + j) along ``axis``, x beyond the grid by ``boundary``."""
    taps = weights.shape[0]
    radius = taps // 2
    length = x.shape[axis]
    padded = pad_axis(xp, x, axis, radius, radius, boundary, cval)
    # y = ∑ⱼ wⱼ x(· + j), one shifted slice of the padded field per tap
    out = weights[0] * padded[window_slice(x.ndim, axis, 0, length)]
    for tap in range(1, taps):
        out = out + weights[tap] * padded[window_slice(x.ndim, axis, tap, length)]
    return out


def _check_weights(xp: ModuleType, weights: Any, dtype: Any) -> Any:
    """``weights`` as a 1-D array of odd length in ``dtype``."""
    weights = xp.asarray(weights, dtype=dtype)
    if weights.ndim != 1 or weights.shape[0] % 2 == 0:
        msg = f"'weights' must be 1-D with an odd length, got shape {weights.shape}"
        raise ValidationError(msg)
    return weights


def _separable(
    x: Any,
    kernels: Sequence[Any],
    axes: tuple[int, ...],
    boundaries: tuple[str, ...],
    *,
    cval: float,
    mask: Any,
    min_weight: float,
) -> Any:
    """One 1-D correlation per filtered axis, with the shared gap rule."""
    xp, x = as_float_array(x)
    weights = [xp.asarray(kernel, dtype=x.dtype) for kernel in kernels]

    def apply(field: Any, fill: float) -> Any:
        for axis_weights, axis, boundary in zip(weights, axes, boundaries, strict=True):
            if axis_weights.shape[0] > 1:
                field = _correlate_axis(xp, field, axis_weights, axis, boundary, fill)
        return field

    return normalised(xp, x, mask, apply, cval=cval, min_weight=min_weight)


def _boundaries(boundary: Any, count: int) -> tuple[str, ...]:
    """One checked boundary name per filtered axis."""
    return tuple(check_boundary(b) for b in per_axis(boundary, count, "boundary"))


def correlate1d(
    x: Any,
    weights: Any,
    *,
    axis: int = -1,
    boundary: str = "reflect",
    cval: float = 0.0,
    mask: Any = None,
    min_weight: float = 1e-6,
) -> Any:
    """Correlate ``x`` with 1-D weights along one axis.

        y(p) = ∑ⱼ wⱼ x(p + j),   j = −r … r

    with x beyond the grid given by ``boundary``, as
    ``scipy.ndimage.correlate1d``. With ``mask``, or where x is NaN, the
    filter skips invalid cells: y = w ⋆ (m ⊙ x) / (w ⋆ m), NaN where the
    denominator is below ``min_weight``.

    Args:
        x: The field, NumPy or JAX; the output has its namespace and dtype.
        weights: The 2r + 1 weights w, odd length, centred on the cell.
        axis: The axis to filter.
        boundary: The extension beyond the grid: ``"reflect"``, ``"mirror"``,
            ``"nearest"``, ``"wrap"`` or ``"constant"`` (SciPy's names).
        cval: The value beyond the grid for ``"constant"``.
        mask: True where ``x`` is valid, the shape of ``x``; ``None`` keeps
            every cell that is not NaN.
        min_weight: The smallest w ⋆ m that gives a value.

    Returns:
        The filtered field y, the shape of ``x``.

    Raises:
        ValidationError: If ``x`` is not floating, ``weights`` is not 1-D of
            odd length, ``axis`` is out of range, ``boundary`` is unknown or
            ``mask`` has the wrong shape.

    Examples:
        A three-point mean of a ramp keeps the ramp in the interior:

        >>> import numpy as np
        >>> from functax.filter import correlate1d
        >>> x = np.arange(6.0)
        >>> y = correlate1d(x, np.full(3, 1 / 3), boundary="nearest")
        >>> bool(np.allclose(y[1:-1], x[1:-1]))
        True

        A masked cell is filled from its neighbours:

        >>> mask = np.array([True, True, False, True, True, True])
        >>> y = correlate1d(np.ones(6), np.full(3, 1 / 3), mask=mask)
        >>> bool(np.allclose(y, 1.0))
        True

        On JAX it traces under ``jit``:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> f = jax.jit(lambda v: correlate1d(v, jnp.array([0.25, 0.5, 0.25])))
        >>> f(jnp.ones((2, 5))).shape
        (2, 5)
    """
    xp, x = as_float_array(x)
    (axis,) = normalise_axes(x.ndim, (axis,))
    w = _check_weights(xp, weights, x.dtype)
    return _separable(
        x,
        [w],
        (axis,),
        (check_boundary(boundary),),
        cval=cval,
        mask=mask,
        min_weight=min_weight,
    )


def gaussian_filter(
    x: Any,
    sigma: float | Sequence[float],
    *,
    truncate: float = 4.0,
    axes: int | Sequence[int] | None = None,
    boundary: str | Sequence[str] = "reflect",
    cval: float = 0.0,
    mask: Any = None,
    min_weight: float = 1e-6,
) -> Any:
    """Smooth ``x`` with a separable Gaussian, one 1-D pass per filtered axis.

        y = k_σ ⋆ x,   k_σ(q) = ∏ᵢ exp(−qᵢ² / 2σᵢ²) / Zᵢ

    with the weights of `gaussian_kernel` on each axis, so it equals
    ``scipy.ndimage.gaussian_filter`` tap for tap. With ``mask``, or where x
    is NaN, it is the normalised convolution y = k ⋆ (m ⊙ x) / (k ⋆ m), which
    also fills the invalid cells from their valid neighbours.

    Args:
        x: The field, NumPy or JAX; the output has its namespace and dtype.
        sigma: The width σ in grid cells, one for all filtered axes or one per
            axis; an axis with σ = 0 is left alone.
        truncate: The kernel radius in units of σ.
        axes: The axes to filter; ``None`` filters every axis.
        boundary: The extension beyond the grid, one name for all filtered
            axes or one per axis (``("reflect", "wrap")`` for a lat/lon grid).
        cval: The value beyond the grid for ``"constant"``.
        mask: True where ``x`` is valid, the shape of ``x``.
        min_weight: The smallest k ⋆ m that gives a value; below it, NaN.

    Returns:
        The smoothed field y, the shape of ``x``.

    Raises:
        ValidationError: If an argument is malformed (see `correlate1d`), or
            ``sigma`` or ``boundary`` has the wrong number of entries.

    Examples:
        A constant field is unchanged, whatever the boundary:

        >>> import numpy as np
        >>> from functax.filter import gaussian_filter
        >>> y = gaussian_filter(np.full((8, 8), 2.0), 1.5, boundary="mirror")
        >>> bool(np.allclose(y, 2.0))
        True

        Skip land and wrap in longitude on a (lat, lon) grid:

        >>> sst = np.ones((6, 12))
        >>> land = np.zeros((6, 12), dtype=bool)
        >>> land[2:4, 3:5] = True
        >>> sst[land] = -999.0
        >>> y = gaussian_filter(sst, 1.0, mask=~land, boundary=("reflect", "wrap"))
        >>> bool(np.allclose(y, 1.0))
        True

        On JAX it differentiates:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> jax.grad(lambda v: gaussian_filter(v, 1.0).sum())(jnp.ones(7)).shape
        (7,)
    """
    ndim = np.ndim(x)
    axes = normalise_axes(ndim, axes)
    sigmas = per_axis(sigma, len(axes), "sigma")
    kernels = [gaussian_kernel(float(s), truncate=truncate) for s in sigmas]
    return _separable(
        x,
        kernels,
        axes,
        _boundaries(boundary, len(axes)),
        cval=cval,
        mask=mask,
        min_weight=min_weight,
    )


def box_filter(
    x: Any,
    size: int | Sequence[int],
    *,
    axes: int | Sequence[int] | None = None,
    boundary: str | Sequence[str] = "reflect",
    cval: float = 0.0,
    mask: Any = None,
    min_weight: float = 1e-6,
) -> Any:
    """The moving average of ``x`` over a centred box window.

        y(p) = (1/n) ∑_{q ∈ B} x(p + q),   n = ∏ᵢ sizeᵢ

    as ``scipy.ndimage.uniform_filter`` with odd sizes. With ``mask``, or
    where x is NaN, it is the mean of the valid cells in each window.

    Args:
        x: The field, NumPy or JAX; the output has its namespace and dtype.
        size: The odd window length in cells, one for all filtered axes or
            one per axis; a length of 1 leaves the axis alone.
        axes: The axes to filter; ``None`` filters every axis.
        boundary: The extension beyond the grid, one name or one per axis.
        cval: The value beyond the grid for ``"constant"``.
        mask: True where ``x`` is valid, the shape of ``x``.
        min_weight: The smallest fraction of valid weight that gives a value.

    Returns:
        The averaged field y, the shape of ``x``.

    Raises:
        ValidationError: If a size is not a positive odd integer, or another
            argument is malformed (see `correlate1d`).

    Examples:
        >>> import numpy as np
        >>> from functax.filter import box_filter
        >>> box_filter(np.ones((3, 4)), 3).shape
        (3, 4)

        Only the last axis, with periodic edges:

        >>> y = box_filter(np.array([0.0, 3.0, 0.0]), 3, boundary="wrap")
        >>> bool(np.allclose(y, 1.0))
        True

        A window with no valid cell gives NaN:

        >>> x = np.array([1.0, np.nan, np.nan, np.nan, 1.0])
        >>> bool(np.isnan(box_filter(x, 3)[2]))
        True
    """
    ndim = np.ndim(x)
    axes = normalise_axes(ndim, axes)
    sizes = per_axis(size, len(axes), "size")
    kernels = [box_kernel(s) for s in sizes]
    return _separable(
        x,
        kernels,
        axes,
        _boundaries(boundary, len(axes)),
        cval=cval,
        mask=mask,
        min_weight=min_weight,
    )


def local_moments(
    x: Any,
    size: int | Sequence[int],
    *,
    axes: int | Sequence[int] | None = None,
    boundary: str | Sequence[str] = "reflect",
    cval: float = 0.0,
    mask: Any = None,
    min_weight: float = 1e-6,
) -> tuple[Any, Any]:
    """The windowed mean μ and variance σ² of ``x`` over a box window.

        μ(p) = (1/n) ∑_{q ∈ B} x(p + q),
        σ²(p) = max((1/n) ∑_{q ∈ B} x(p + q)² − μ(p)², 0)

    The local statistics of Lee and Frost despeckling and of local
    standardisation. The variance is clipped at 0, since the difference of
    two averages can round below it. With ``mask``, or where x is NaN, both
    averages run over the valid cells only.

    Args:
        x: The field, NumPy or JAX; the outputs have its namespace and dtype.
        size: The odd window length in cells, one or one per filtered axis.
        axes: The axes to filter; ``None`` filters every axis.
        boundary: The extension beyond the grid, one name or one per axis.
        cval: The value beyond the grid for ``"constant"``.
        mask: True where ``x`` is valid, the shape of ``x``.
        min_weight: The smallest fraction of valid weight that gives a value.

    Returns:
        ``(mean, variance)``, each the shape of ``x``.

    Raises:
        ValidationError: As `box_filter`.

    Examples:
        >>> import numpy as np
        >>> from functax.filter import local_moments
        >>> mean, variance = local_moments(np.full((5, 5), 3.0), 3)
        >>> bool(np.allclose(mean, 3.0)), bool(np.allclose(variance, 0.0))
        (True, True)

        The variance of ±1 in a window of three alternating cells:

        >>> x = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
        >>> _, variance = local_moments(x, 3, boundary="wrap")
        >>> bool(np.allclose(variance[1:4], 8 / 9))
        True

    References:
        Lee, J.-S. (1980), "Digital image enhancement and noise filtering by
        use of local statistics", IEEE TPAMI 2(2), 165–168.
    """
    xp, x = as_float_array(x)
    mean = box_filter(
        x,
        size,
        axes=axes,
        boundary=boundary,
        cval=cval,
        mask=mask,
        min_weight=min_weight,
    )
    # cval² beyond the grid keeps the second moment of a "constant" edge right
    second = box_filter(
        x * x,
        size,
        axes=axes,
        boundary=boundary,
        cval=cval * cval,
        mask=mask,
        min_weight=min_weight,
    )
    # σ² = E[x²] − μ², clipped at 0
    variance = xp.maximum(second - mean * mean, 0.0)
    return mean, variance
