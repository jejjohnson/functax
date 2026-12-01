"""Linear filters with a full kernel through the FFT, for wide or non-separable kernels.

The correlation y(p) = ∑_q k(q) x(p + q) is a product in Fourier space. Each
filtered axis is extended by the kernel radius with its boundary mode and
zero-filled to a fast transform size, so the circular product never wraps
into the result; a ``"wrap"`` axis needs neither and is transformed at its
own length. The cost is O(N log N) whatever the kernel size.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import ModuleType
from typing import Any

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


__all__ = ["fft_filter"]


def _fast_size(n: int) -> int:
    """The smallest m ≥ n with no prime factor above 5, a fast FFT length."""
    m = max(n, 1)
    while True:
        rest = m
        for prime in (2, 3, 5):
            while rest % prime == 0:
                rest //= prime
        if rest == 1:
            return m
        m += 1


def _kernel_spectrum(
    xp: ModuleType,
    kernel: Any,
    axes: tuple[int, ...],
    sizes: tuple[int, ...],
    ndim: int,
) -> Any:
    """conj 𝓕[k], k(q) at index q mod M, broadcast to a field of rank ``ndim``.

    ``axes`` is increasing and the kernel axes follow it.
    """
    kernel_axes = tuple(range(kernel.ndim))
    widths = [
        (0, size - length) for size, length in zip(sizes, kernel.shape, strict=True)
    ]
    placed = xp.pad(kernel, widths)
    # centre tap to index 0: k(q) at q mod M
    shifts = tuple(-(length // 2) for length in kernel.shape)
    placed = xp.roll(placed, shifts, axis=kernel_axes)
    spectrum = xp.conj(xp.fft.rfftn(placed, axes=kernel_axes))
    # not einx: the kernel axes land on the filtered axes of a field of any rank
    shape = [1] * ndim
    for axis, length in zip(axes, spectrum.shape, strict=True):
        shape[axis] = length
    return xp.reshape(spectrum, shape)


def fft_filter(
    x: Any,
    kernel: Any,
    *,
    axes: int | Sequence[int] | None = None,
    boundary: str | Sequence[str] = "reflect",
    cval: float = 0.0,
    mask: Any = None,
    min_weight: float = 1e-6,
) -> Any:
    """Correlate ``x`` with a full kernel through the FFT.

        y(p) = ∑_q k(q) x(p + q),
        y = crop(𝓕⁻¹[𝓕[pad(x)] · conj 𝓕[k]])

    the same correlation as ``scipy.ndimage.correlate``, with x beyond the
    grid given by ``boundary``. Each padded axis is transformed at a fast
    length M ≥ N + 2r, so the circular product never wraps; a ``"wrap"`` axis
    is transformed at N and gives the circular correlation directly. Prefer
    `gaussian_filter` or `correlate1d` for a narrow separable kernel: this
    costs O(N log N) for any kernel, which pays off once the kernel is wide
    (tens of cells) or not separable (a disc, an annulus). Round-off is about
    ε log M relative to max |x|.

    Algorithm:
        1. Extend each non-``"wrap"`` axis by its radius rᵢ with the boundary.
        2. Place k with its centre tap at index 0, zero-filled to the length.
        3. Multiply 𝓕[x] by the conjugate of 𝓕[k] and invert.
        4. Crop the N cells of each padded axis.

    With ``mask``, or where x is NaN, it is the normalised convolution
    y = k ⋆ (m ⊙ x) / (k ⋆ m) of `gaussian_filter`, which assumes k ≥ 0.

    Args:
        x: The field, NumPy or JAX; the output has its namespace and dtype.
        kernel: The weights k, one axis per filtered axis in the order of
            ``axes``, odd length on each, centred on the cell. It need not
            sum to 1.
        axes: The axes to filter; ``None`` filters every axis.
        boundary: The extension beyond the grid, one name or one per axis.
        cval: The value beyond the grid for ``"constant"``.
        mask: True where ``x`` is valid, the shape of ``x``.
        min_weight: The smallest k ⋆ m that gives a value; below it, NaN.

    Returns:
        The filtered field y, the shape of ``x``.

    Raises:
        ValidationError: If the kernel rank differs from the number of
            filtered axes, a kernel length is even, a kernel is longer than a
            ``"wrap"`` axis, or another argument is malformed.

    Examples:
        A disc average over a radius of 3 cells:

        >>> import numpy as np
        >>> from functax.filter import fft_filter
        >>> offsets = np.arange(-3, 4)
        >>> disc = (np.add.outer(offsets**2, offsets**2) <= 9).astype(float)
        >>> disc = disc / disc.sum()
        >>> y = fft_filter(np.full((16, 20), 2.0), disc)
        >>> bool(np.allclose(y, 2.0))
        True

        A delta kernel is the identity, on one axis of three:

        >>> x = np.random.default_rng(0).normal(size=(4, 5, 6))
        >>> delta = np.array([0.0, 1.0, 0.0])
        >>> bool(np.allclose(fft_filter(x, delta, axes=1), x))
        True

        On JAX it differentiates:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> kernel = jnp.full((3, 3), 1 / 9)
        >>> g = jax.grad(lambda v: fft_filter(v, kernel, boundary="wrap").sum())
        >>> bool(jnp.allclose(g(jnp.ones((6, 6))), 1.0))
        True

    References:
        Oppenheim, A. V. and Schafer, R. W. (2010), *Discrete-Time Signal
        Processing*, 3rd ed., Pearson: the convolution theorem.
    """
    xp, x = as_float_array(x)
    given = normalise_axes(x.ndim, axes)
    given_boundaries = per_axis(boundary, len(given), "boundary")
    kernel = xp.asarray(kernel, dtype=x.dtype)
    if kernel.ndim != len(given):
        msg = (
            f"'kernel' must have one axis per filtered axis ({len(given)}), "
            f"got shape {tuple(kernel.shape)}"
        )
        raise ValidationError(msg)
    # work in increasing axis order, the kernel axes permuted to follow
    order = sorted(range(len(given)), key=lambda i: given[i])
    axes = tuple(given[i] for i in order)
    boundaries = tuple(check_boundary(given_boundaries[i]) for i in order)
    kernel = xp.transpose(kernel, order)
    if any(length % 2 == 0 for length in kernel.shape):
        msg = f"'kernel' must have an odd length on every axis, got {kernel.shape}"
        raise ValidationError(msg)
    radii = tuple(length // 2 for length in kernel.shape)
    sizes = []
    for axis, b, radius, length in zip(
        axes, boundaries, radii, kernel.shape, strict=True
    ):
        n = x.shape[axis]
        if b == "wrap":
            if length > n:
                msg = (
                    f"'kernel' of length {length} is longer than the 'wrap' "
                    f"axis {axis} of length {n}"
                )
                raise ValidationError(msg)
            sizes.append(n)
        else:
            sizes.append(_fast_size(n + 2 * radius))
    sizes = tuple(sizes)
    spectrum = _kernel_spectrum(xp, kernel, axes, sizes, x.ndim)

    def apply(field: Any, fill: float) -> Any:
        return _apply(xp, field, spectrum, axes, boundaries, radii, sizes, fill)

    return normalised(xp, x, mask, apply, cval=cval, min_weight=min_weight)


def _apply(
    xp: ModuleType,
    x: Any,
    spectrum: Any,
    axes: tuple[int, ...],
    boundaries: tuple[str, ...],
    radii: tuple[int, ...],
    sizes: tuple[int, ...],
    fill: float,
) -> Any:
    """crop(𝓕⁻¹[𝓕[pad(x)] · spectrum]) over the filtered axes, in increasing order."""
    padded = x
    for axis, b, radius in zip(axes, boundaries, radii, strict=True):
        if b != "wrap":
            padded = pad_axis(xp, padded, axis, radius, radius, b, fill)
    # 𝓕⁻¹[𝓕[pad(x)] · conj 𝓕[k]]
    transformed = xp.fft.rfftn(padded, s=sizes, axes=axes)
    out = xp.fft.irfftn(transformed * spectrum, s=sizes, axes=axes)
    for axis, b, radius in zip(axes, boundaries, radii, strict=True):
        start = 0 if b == "wrap" else radius
        out = out[window_slice(out.ndim, axis, start, x.shape[axis])]
    return out.astype(x.dtype)
