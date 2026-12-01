"""The bilateral filter and its joint form: Gaussian smoothing whose weights also
fall with the difference in value, so edges are kept.

The weights depend on the data, so the filter is nonlinear and not separable;
it runs on the window stacks of `sliding_windows` for the field, the guide and
the validity, at N · w values each.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from types import ModuleType
from typing import Any

import numpy as np

from functax._src.filter._boundary import (
    as_float_array,
    check_boundary,
    normalise_axes,
    per_axis,
)
from functax._src.filter._window import _pad, _stack
from functax.exceptions import ValidationError


__all__ = ["bilateral_filter"]


def _spatial_weights(
    sigmas: tuple[float, ...], radii: tuple[int, ...], dtype: Any
) -> np.ndarray:
    """G_s(q) = exp(−∑ᵢ qᵢ² / 2σᵢ²) over the window, row-major, normalised to sum 1."""
    weights = []
    for offsets in itertools.product(*(range(-r, r + 1) for r in radii)):
        exponent = sum(
            q * q / (2.0 * s * s) for q, s in zip(offsets, sigmas, strict=True)
        )
        weights.append(math.exp(-exponent))
    weights = np.asarray(weights, dtype=np.float64)
    return (weights / weights.sum()).astype(dtype)


def _windows(
    xp: ModuleType,
    field: Any,
    axes: tuple[int, ...],
    sizes: tuple[int, ...],
    boundaries: tuple[str, ...],
    fill: float,
) -> Any:
    """The window stack of ``field``, with ``fill`` beyond a ``"constant"`` edge."""
    padded = _pad(xp, field, axes, sizes, boundaries, fill)
    return _stack(xp, padded, field.shape, axes, sizes)


def bilateral_filter(
    x: Any,
    *,
    sigma_space: float | Sequence[float],
    sigma_range: float,
    truncate: float = 2.0,
    guide: Any = None,
    axes: int | Sequence[int] | None = None,
    boundary: str | Sequence[str] = "reflect",
    cval: float = 0.0,
    mask: Any = None,
    min_weight: float = 1e-6,
) -> Any:
    """Smooth ``x`` with weights that fall with distance and with value difference.

        y(p) = ∑_q G_s(q) G_r(p, q) m(p+q) x(p+q) / ∑_q G_s(q) G_r(p, q) m(p+q)
        G_s(q) = exp(−∑ᵢ qᵢ² / 2σ_s,ᵢ²) / Z,
        G_r(p, q) = exp(−‖g(p+q) − g(p)‖² / 2σ_r²)

    over the window of radius rᵢ = ⌊truncate · σ_s,ᵢ + 0.5⌋, with g the guide
    (``x`` itself when none is given, the joint or cross bilateral filter
    otherwise) and m the validity. A multi-channel guide sums the squared
    difference over its channels. As σ_r → ∞ the range term is 1 and the
    filter is `gaussian_filter` with the same σ_s, ``truncate`` and boundary.

    Conventions:
        - The range term compares each neighbour with the guide at the centre,
          g(p). At an invalid centre, g(p) is the G_s-weighted mean of the valid
          guide values in the window, so the cell is still filled from its
          valid neighbours.
        - Where the denominator is below ``min_weight``, the output is NaN.
        - Beyond the grid a ``"constant"`` edge gives ``cval`` to both the
          field and the guide, as a valid value.

    The window stacks cost N · w values each, w = ∏ᵢ (2rᵢ + 1).

    Args:
        x: The field, NumPy or JAX; the output has its namespace and dtype.
        sigma_space: The spatial width σ_s > 0 in grid cells, one or one per
            filtered axis.
        sigma_range: The range width σ_r > 0, in the units of the guide.
        truncate: The window radius in units of σ_s.
        guide: The guide g, the shape of ``x``, or ``(C, *x.shape)`` for C
            channels; ``None`` uses ``x``.
        axes: The axes to filter; ``None`` filters every axis.
        boundary: The extension beyond the grid, one name or one per axis.
        cval: The value beyond the grid for ``"constant"``.
        mask: True where ``x`` is valid, the shape of ``x``; NaN is invalid too.
        min_weight: The smallest total weight that gives a value; below it, NaN.

    Returns:
        The filtered field y, the shape of ``x``.

    Raises:
        ValidationError: If a width is not positive, the guide or the mask
            has the wrong shape, or another argument is malformed.

    Examples:
        A step edge is kept, where a Gaussian blurs it:

        >>> import numpy as np
        >>> from functax.filter import bilateral_filter, gaussian_filter
        >>> step = np.repeat([0.0, 1.0], 8)
        >>> sharp = bilateral_filter(step, sigma_space=2.0, sigma_range=0.1)
        >>> bool(np.allclose(sharp, step, atol=1e-6))
        True
        >>> bool(np.allclose(gaussian_filter(step, 2.0), step, atol=1e-6))
        False

        Edges from a two-band guide, values from a field on the same grid:

        >>> bands = np.stack([np.repeat([0.0, 1.0], 6), np.zeros(12)])
        >>> noisy = np.random.default_rng(0).normal(size=12)
        >>> joint = bilateral_filter(
        ...     noisy, sigma_space=1.5, sigma_range=0.2, guide=bands
        ... )
        >>> joint.shape
        (12,)

        On JAX it differentiates:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> f = lambda v: bilateral_filter(
        ...     v, sigma_space=1.0, sigma_range=1.0
        ... ).sum()
        >>> jax.grad(f)(jnp.linspace(0.0, 1.0, 6)).shape
        (6,)

    References:
        Tomasi, C. and Manduchi, R. (1998), "Bilateral filtering for gray and
        color images", ICCV, 839–846.
        Petschnigg, G. et al. (2004), "Digital photography with flash and
        no-flash image pairs", SIGGRAPH; Eisemann, E. and Durand, F. (2004),
        "Flash photography enhancement via intrinsic relighting", SIGGRAPH:
        the joint (cross) bilateral filter.
    """
    xp, x = as_float_array(x)
    axes = normalise_axes(x.ndim, axes)
    boundaries = tuple(
        check_boundary(b) for b in per_axis(boundary, len(axes), "boundary")
    )
    sigmas = tuple(float(s) for s in per_axis(sigma_space, len(axes), "sigma_space"))
    if not all(math.isfinite(s) and s > 0.0 for s in sigmas):
        msg = f"'sigma_space' must be positive and finite, got {sigma_space}"
        raise ValidationError(msg)
    if not sigma_range > 0.0:
        msg = f"'sigma_range' must be positive, got {sigma_range}"
        raise ValidationError(msg)
    if not (math.isfinite(truncate) and truncate >= 0.0):
        msg = f"'truncate' must be finite and non-negative, got {truncate}"
        raise ValidationError(msg)

    # --- validity and the guide channels ---
    valid = ~xp.isnan(x)
    if mask is not None:
        mask = xp.asarray(mask)
        if mask.shape != x.shape:
            msg = f"'mask' must have the shape of 'x' {x.shape}, got {mask.shape}"
            raise ValidationError(msg)
        valid = valid & mask.astype(bool)
    filled = xp.where(valid, x, xp.zeros_like(x))
    if guide is None:
        channels = [filled]
    else:
        guide = xp.asarray(guide, dtype=x.dtype)
        if guide.shape == x.shape:
            channels = [guide]
        elif guide.ndim == x.ndim + 1 and guide.shape[1:] == x.shape:
            channels = [guide[c] for c in range(guide.shape[0])]
        else:
            msg = (
                f"'guide' must have the shape of 'x' {x.shape} or (C, *x.shape), "
                f"got {guide.shape}"
            )
            raise ValidationError(msg)
        channels = [xp.where(xp.isnan(g), xp.zeros_like(g), g) for g in channels]

    # --- window stacks ---
    radii = tuple(int(truncate * s + 0.5) for s in sigmas)
    sizes = tuple(2 * r + 1 for r in radii)
    spatial = xp.asarray(_spatial_weights(sigmas, radii, x.dtype))
    field_windows = _windows(xp, filled, axes, sizes, boundaries, cval)
    weight = valid.astype(x.dtype)
    valid_windows = _windows(xp, weight, axes, sizes, boundaries, 1.0)
    guide_windows = [_windows(xp, g, axes, sizes, boundaries, cval) for g in channels]

    # --- the guide at the centre ---
    # ḡ = ∑_q G_s m g / ∑_q G_s m, the guide at an invalid centre
    spatial_valid = spatial * valid_windows
    spatial_total = xp.sum(spatial_valid, axis=-1)
    safe_total = xp.where(
        spatial_total > 0.0, spatial_total, xp.ones_like(spatial_total)
    )
    centres = []
    for g, windows in zip(channels, guide_windows, strict=True):
        mean = xp.sum(spatial_valid * windows, axis=-1) / safe_total
        centres.append(xp.where(valid, g, mean))

    # --- range weights ---
    # ‖g(p+q) − g(p)‖² = ∑_c (g_c(p+q) − g_c(p))²
    squared = xp.zeros_like(field_windows)
    for centre, windows in zip(centres, guide_windows, strict=True):
        difference = windows - xp.expand_dims(centre, -1)
        squared = squared + difference * difference
    # G_r = exp(−‖Δg‖² / 2σ_r²)
    range_weights = xp.exp(-squared / (2.0 * sigma_range * sigma_range))

    # --- normalised sum ---
    # y = ∑ G_s G_r m x / ∑ G_s G_r m
    weights = spatial_valid * range_weights
    numerator = xp.sum(weights * field_windows, axis=-1)
    denominator = xp.sum(weights, axis=-1)
    enough = denominator >= min_weight
    safe = xp.where(enough, denominator, xp.ones_like(denominator))
    return xp.where(enough, numerator / safe, xp.full_like(numerator, np.nan))
