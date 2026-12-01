"""A sharp radial band-pass in Fourier space, k_lo ≤ |k| < k_hi.

The filtered axes are transformed together with a real FFT, every mode whose
radial wavenumber |k| lies outside the band is set to 0, and the result is
transformed back. The transform takes the field to repeat along each filtered
axis, so no axis is padded.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from types import ModuleType
from typing import Any

import numpy as np

from functax._src._backend import is_tracer
from functax._src.filter._boundary import (
    as_float_array,
    normalise_axes,
    per_axis,
)
from functax.exceptions import ValidationError


__all__ = ["band_pass"]


def _radial_band(
    shape: tuple[int, ...],
    axes: tuple[int, ...],
    spacing: tuple[float, ...],
    k_lo: float,
    k_hi: float,
    ndim: int,
) -> np.ndarray:
    """Which modes of ``rfftn`` over ``axes`` (increasing) are in the band, on the host.

    The last of ``axes`` carries the half spectrum of the real transform. The
    table has rank ``ndim``, with length 1 on the axes that are not filtered.
    """
    squared = np.zeros((1,) * ndim)
    for axis, step in zip(axes, spacing, strict=True):
        n = shape[axis]
        if axis == axes[-1]:
            k = np.fft.rfftfreq(n, step)
        else:
            k = np.fft.fftfreq(n, step)
        # not einx: one axis of a table of any rank
        index = [1] * ndim
        index[axis] = k.shape[0]
        squared = squared + np.reshape(k * k, index)
    # |k| = (∑ᵢ kᵢ²)^½
    size = np.sqrt(squared)
    return (size >= k_lo) & (size < k_hi)


def _valid_mean_fill(
    xp: ModuleType, x: Any, valid: Any, axes: tuple[int, ...]
) -> Any:
    """``x`` with each invalid cell set to the mean of the valid cells of its slice."""
    weight = valid.astype(x.dtype)
    filled = xp.where(valid, x, xp.zeros_like(x))
    total = xp.sum(filled, axis=axes, keepdims=True)
    count = xp.sum(weight, axis=axes, keepdims=True)
    # a slice with no valid cell is filled with 0, and its output is all NaN
    safe = xp.where(count > 0, count, xp.ones_like(count))
    mean = total / safe
    return xp.where(valid, x, xp.broadcast_to(mean, x.shape))


def band_pass(
    x: Any,
    spacing: float | Sequence[float],
    k_lo: float,
    k_hi: float,
    *,
    axes: int | Sequence[int] | None = None,
    mask: Any = None,
) -> Any:
    """Keep the Fourier modes of ``x`` whose radial wavenumber lies in a band.

        y = 𝓕⁻¹[𝟙(k_lo ≤ |k| < k_hi) · 𝓕[x]],   |k| = (∑ᵢ kᵢ²)^½

    over the filtered axes, with kᵢ the wavenumbers of axis i in cycles per
    unit of its spacing (``numpy.fft.fftfreq(n, spacing)``). The transform
    takes the field to repeat along each filtered axis. A band from 0 to
    ``inf`` keeps every mode and returns ``x``, and the bands of a partition
    of [0, ∞) add up to ``x``.

    Algorithm:
        1. Fill each invalid cell (a false ``mask`` or a NaN) with the mean
           of the valid cells of its slice over the filtered axes.
        2. Take the real FFT over the filtered axes.
        3. Set to 0 every mode outside k_lo ≤ |k| < k_hi, and invert.
        4. Set the invalid cells to NaN.

    Gaps are filled with the mean rather than by the normalised convolution
    of the other filters: a band-pass kernel takes both signs and its weights
    sum to 0 once k_lo > 0, so the denominator k ⋆ m of the normalised
    convolution vanishes. The mean is the k = 0 mode, so the fill adds
    nothing to a band with k_lo > 0 beyond the step it makes at the gap's
    edge.

    Args:
        x: The field, NumPy or JAX; the output has its namespace and dtype.
        spacing: The distance between samples along each filtered axis, one
            number or one per axis in the order of ``axes``.
        k_lo: The lower edge of the band, k_lo ≥ 0, kept.
        k_hi: The upper edge, above k_lo, left out; ``math.inf`` keeps every
            mode from k_lo up.
        axes: The axes to transform together; ``None`` means every axis.
        mask: True where ``x`` is valid, the shape of ``x``.

    Returns:
        The band of ``x``, its shape, NaN at the invalid cells.

    Raises:
        ValidationError: If ``x`` is not floating, a spacing is not positive,
            the band is reversed or negative, no mode of the grid lies in it,
            or ``mask`` does not have the shape of ``x``.

    Examples:
        Two waves of 4 and 16 cycles over a periodic line, split by a band:

        >>> import numpy as np
        >>> from functax.filter import band_pass
        >>> t = np.arange(64) / 64
        >>> slow, fast = np.cos(2 * np.pi * 4 * t), np.cos(2 * np.pi * 16 * t)
        >>> bool(np.allclose(band_pass(slow + fast, 1 / 64, 0.0, 10.0), slow))
        True

        A band that holds every mode is the identity, over two axes of three:

        >>> x = np.random.default_rng(0).normal(size=(3, 8, 10))
        >>> y = band_pass(x, (1.0, 2.0), 0.0, np.inf, axes=(1, 2))
        >>> bool(np.allclose(y, x))
        True

        On JAX it traces under ``jit``:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> f = jax.jit(lambda v: band_pass(v, 1.0, 0.1, 0.3))
        >>> f(jnp.ones((16, 16))).shape
        (16, 16)
    """
    xp, x = as_float_array(x)
    given = normalise_axes(x.ndim, axes)
    steps = tuple(float(s) for s in per_axis(spacing, len(given), "spacing"))
    if not all(math.isfinite(s) and s > 0.0 for s in steps):
        msg = f"'spacing' must be finite and positive, got {spacing!r}"
        raise ValidationError(msg)
    if not (math.isfinite(k_lo) and 0.0 <= k_lo < k_hi):
        msg = f"the band must be 0 ≤ k_lo < k_hi, got ({k_lo}, {k_hi})"
        raise ValidationError(msg)
    order = sorted(range(len(given)), key=lambda i: given[i])
    sorted_axes = tuple(given[i] for i in order)
    sorted_steps = tuple(steps[i] for i in order)
    keep = _radial_band(x.shape, sorted_axes, sorted_steps, k_lo, k_hi, x.ndim)
    if not keep.any():
        msg = f"no wavenumber of this grid lies in the band [{k_lo}, {k_hi})"
        raise ValidationError(msg)
    valid = None
    if mask is not None:
        mask = xp.asarray(mask)
        if mask.shape != x.shape:
            msg = f"'mask' must have the shape of 'x' {x.shape}, got {mask.shape}"
            raise ValidationError(msg)
        valid = ~xp.isnan(x) & mask.astype(bool)
    elif is_tracer(x) or bool(xp.any(xp.isnan(x))):
        valid = ~xp.isnan(x)
    field = x if valid is None else _valid_mean_fill(xp, x, valid, sorted_axes)
    sizes = tuple(x.shape[axis] for axis in sorted_axes)
    # 𝓕⁻¹[𝟙(k_lo ≤ |k| < k_hi) · 𝓕[x]]
    spectrum = xp.fft.rfftn(field, axes=sorted_axes)
    kept = xp.where(xp.asarray(keep), spectrum, xp.zeros_like(spectrum))
    out = xp.fft.irfftn(kept, s=sizes, axes=sorted_axes).astype(x.dtype)
    if valid is None:
        return out
    return xp.where(valid, out, xp.full_like(out, np.nan))
