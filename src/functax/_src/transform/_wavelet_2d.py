"""The directional 2-D Morlet wavelet transform of a field, and its cone of influence.

The field is transformed once with the 2-D FFT, multiplied by the Gaussian
wavelet exp(−2π² |s k − k₀ e_θ|²) of each scale and direction in the
wavenumber plane and transformed back, so each coefficient is a local, oriented
measure of the field at one wavelength. The code runs on NumPy or JAX through
the namespace of the field; the scales, the angles and the cone are host values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from functax._src._backend import namespace
from functax._src.filter._boundary import pad_axis, per_axis
from functax._src.filter._fft import fft_filter
from functax._src.transform._wavelet import _checked_scales
from functax.exceptions import ValidationError


__all__ = [
    "cone_of_influence_2d",
    "cwt_2d",
    "scale_to_wavenumber",
    "wavelet_cross_spectrum_2d",
    "wavenumber_to_scale",
]


def _checked_spacing(spacing: float | Sequence[float]) -> tuple[float, float]:
    """(Δy, Δx), each finite and positive; one number is both."""
    steps = tuple(float(s) for s in per_axis(spacing, 2, "spacing"))
    if not all(math.isfinite(s) and s > 0.0 for s in steps):
        msg = f"'spacing' must be finite and positive, got {spacing!r}"
        raise ValidationError(msg)
    return steps[0], steps[1]


def _checked_angles(angles: int | Sequence[float]) -> np.ndarray:
    """The directions θ in radians, a 1-D float64 host array; n gives π j / n."""
    if isinstance(angles, int) and not isinstance(angles, bool):
        if angles < 1:
            msg = f"'angles' must be at least 1, got {angles}"
            raise ValidationError(msg)
        return np.pi * np.arange(angles) / angles
    theta = np.asarray(angles, dtype=np.float64)
    if theta.ndim != 1 or theta.size == 0 or not np.isfinite(theta).all():
        msg = f"'angles' must be a count or 1-D finite angles, got {angles!r}"
        raise ValidationError(msg)
    return theta


def cwt_2d(
    field: Any,
    spacing: float | Sequence[float],
    scales: Any,
    angles: int | Sequence[float] = 24,
    *,
    k0: float = 1.0,
    periodic: bool = False,
) -> Any:
    """The directional Morlet wavelet coefficients of a field, per scale and angle.

        W(s, θ, r) = 𝓕⁻¹[x̂(k) ψ̂(s k − k₀ e_θ)](r),   ψ̂(q) = exp(−2π² |q|²)

    with k the wavenumber in cycles per unit of ``spacing`` and
    e_θ = (cos θ, sin θ) in (x, y). In space the wavelet is a plane wave of
    wavelength s / k₀ along e_θ under a Gaussian envelope of standard deviation
    s, so s is a length in the unit of ``spacing`` and the central wavenumber
    is k₀ / s (`scale_to_wavenumber`). The wavelet has unit
    peak in Fourier space: xrops ``cwt2`` multiplies it by 2π (s x₀)², with its
    scales in units of x₀, and diagnostix ``wavelet_power_2d`` divides the mean
    of |W|² over the angles by C / s.

    Algorithm:
        1. Zero-pad the field to (2Ny, 2Nx), unless it is periodic.
        2. Take its 2-D FFT x̂.
        3. For each angle, multiply x̂ by the separable wavelet
           exp(−2π² (s k_y − k₀ sin θ)²) exp(−2π² (s k_x − k₀ cos θ)²) of each
           scale, and invert.
        4. Keep the first (Ny, Nx) cells.

    Args:
        field: A real field that ends in (y, x), NumPy or JAX; the output has
            its namespace and the complex dtype of its precision. A NaN spreads
            to every coefficient: fill gaps first (with the mean, say) and drop
            them with `cone_of_influence_2d`.
        spacing: (Δy, Δx), or one number for both.
        scales: s, concrete, positive and ascending, in the unit of
            ``spacing``; well above twice the larger spacing, since at the
            Nyquist wavenumber half of a wavelet is missing.
        angles: θ in radians, or a count n for θ = π j / n, j = 0 … n − 1. For a
            real field θ + π gives the conjugate of θ, so [0, π) is enough; the
            power of a plane wave varies with its direction by about 4 × 10⁻³
            of itself for n = 16 and 8 × 10⁻⁷ for n = 24.
        k0: k₀, the central wavenumber of a scale of 1 (cycles per wavelength).
        periodic: Whether the field repeats; if not, it is padded with zeros to
            twice its size so nothing wraps.

    Returns:
        W, complex, with the other axes first and then (scale, angle, y, x).

    Raises:
        ValidationError: If ``field`` is not real floating or has fewer than 2
            cells along y or x, or ``spacing``, ``scales``, ``angles`` or ``k0``
            is not valid.

    Examples:
        A wave of wavelength 8 along x answers most at s = 8 and θ = 0:

        >>> import numpy as np
        >>> from functax.transform import cwt_2d
        >>> y, x = np.mgrid[:64, :64]
        >>> wave = np.cos(2 * np.pi * x / 8)
        >>> w = cwt_2d(wave, 1.0, [4.0, 8.0, 16.0], 4, periodic=True)
        >>> w.shape, w.dtype
        ((3, 4, 64, 64), dtype('complex128'))
        >>> power = np.abs(w[:, :, 32, 32]) ** 2
        >>> np.unravel_index(int(np.argmax(power)), power.shape)
        (np.int64(1), np.int64(0))

        On JAX, for a batch of float32 fields:

        >>> import jax.numpy as jnp
        >>> cwt_2d(jnp.ones((2, 8, 10), jnp.float32), (1.0, 2.0), [4.0], 3).dtype
        dtype('complex64')

    References:
        Kirby, J. F. (2005). Which wavelet best reproduces the Fourier power
        spectrum? Computers & Geosciences 31(7), 846–864.
    """
    xp = namespace(field)
    x = xp.asarray(field)
    if not np.issubdtype(x.dtype, np.floating):
        msg = f"'field' must be a real floating array, got dtype {x.dtype}"
        raise ValidationError(msg)
    if x.ndim < 2 or min(x.shape[-2:]) < 2:
        msg = f"'field' must end in (y, x) of at least 2 cells each, got {x.shape}"
        raise ValidationError(msg)
    dy, dx = _checked_spacing(spacing)
    s = _checked_scales(scales)
    theta = _checked_angles(angles)
    if not (math.isfinite(k0) and k0 > 0.0):
        msg = f"'k0' must be finite and positive, got {k0!r}"
        raise ValidationError(msg)
    ny, nx = x.shape[-2:]
    shape = (ny, nx) if periodic else (2 * ny, 2 * nx)
    complex_dtype = np.complex64 if x.dtype == np.float32 else np.complex128
    x_hat = xp.fft.fftn(x.astype(complex_dtype), s=shape, axes=(-2, -1))
    # not einx: the base install has only the array namespace
    x_hat = x_hat[..., np.newaxis, :, :]
    # s kᵧ and s kₓ, one row per scale
    s_ky = s[:, np.newaxis] * np.fft.fftfreq(shape[0], dy)
    s_kx = s[:, np.newaxis] * np.fft.fftfreq(shape[1], dx)
    per_angle = []
    for angle in theta:
        # exp(−2π² |s k − k₀ e_θ|²), the product of one factor per axis
        along_y = np.exp(-2.0 * np.pi**2 * (s_ky - k0 * np.sin(angle)) ** 2)
        along_x = np.exp(-2.0 * np.pi**2 * (s_kx - k0 * np.cos(angle)) ** 2)
        wavelet = along_y[:, :, np.newaxis] * along_x[:, np.newaxis, :]
        w_hat = x_hat * xp.asarray(wavelet, dtype=complex_dtype)
        w = xp.fft.ifftn(w_hat, axes=(-2, -1))[..., :ny, :nx]
        per_angle.append(w.astype(complex_dtype))
    return xp.stack(per_angle, axis=-3)


def wavelet_cross_spectrum_2d(
    a: Any,
    b: Any,
    spacing: float | Sequence[float],
    scales: Any,
    angles: int | Sequence[float] = 24,
    *,
    k0: float = 1.0,
    periodic: bool = False,
    isotropic: bool = True,
) -> Any:
    """The local cross-spectrum W_a W_b* of two fields, per scale.

        S_ab(s, θ, r) = W_a(s, θ, r) W_b*(s, θ, r)

    from `cwt_2d` of each field, averaged over the angles when ``isotropic``.
    Its real part is the co-spectrum and its phase the local lag between the
    fields; with ``a`` and ``b`` the same it is the power |W|².

    Args:
        a: A real field that ends in (y, x), NumPy or JAX.
        b: Another, of the same shape.
        spacing: (Δy, Δx), or one number for both.
        scales: s, as in `cwt_2d`.
        angles: θ, as in `cwt_2d`.
        k0: k₀, as in `cwt_2d`.
        periodic: Whether the fields repeat.
        isotropic: Average over the angles.

    Returns:
        S_ab, complex, ending in (scale, y, x), or (scale, angle, y, x) when
        not ``isotropic``.

    Raises:
        ValidationError: If the fields differ in shape, or as `cwt_2d`.

    Examples:
        >>> import numpy as np
        >>> from functax.transform import wavelet_cross_spectrum_2d
        >>> field = np.random.default_rng(0).normal(size=(16, 16))
        >>> s = wavelet_cross_spectrum_2d(field, -field, 1.0, [2.0, 4.0], 8)
        >>> s.shape, bool((s.real <= 0).all())
        ((2, 16, 16), True)
    """
    xp = namespace(a, b)
    a, b = xp.asarray(a), xp.asarray(b)
    if a.shape != b.shape:
        msg = f"'a' and 'b' must have one shape, got {a.shape} and {b.shape}"
        raise ValidationError(msg)
    options = {"k0": k0, "periodic": periodic}
    w_a = cwt_2d(a, spacing, scales, angles, **options)
    w_b = cwt_2d(b, spacing, scales, angles, **options)
    cross = w_a * xp.conj(w_b)
    if isotropic:
        return xp.mean(cross, axis=-3)
    return cross


def scale_to_wavenumber(scales: Any, *, k0: float = 1.0) -> Any:
    """The central wavenumber k = k₀ / s of a 2-D Morlet scale, in cycles per unit.

    Examples:
        >>> from functax.transform import scale_to_wavenumber, wavenumber_to_scale
        >>> scale_to_wavenumber(4.0)
        0.25
        >>> float(wavenumber_to_scale(scale_to_wavenumber(4.0, k0=2.0), k0=2.0))
        4.0
    """
    return k0 / scales


def wavenumber_to_scale(wavenumbers: Any, *, k0: float = 1.0) -> Any:
    """The 2-D Morlet scale s = k₀ / k of a central wavenumber.

    The inverse of `scale_to_wavenumber`.

    Examples:
        >>> from functax.transform import wavenumber_to_scale
        >>> wavenumber_to_scale(0.25)
        4.0
    """
    return k0 / wavenumbers


def _near_invalid(
    invalid: np.ndarray,
    steps: tuple[float, float],
    radius: float,
    periodic: bool,
) -> np.ndarray:
    """Which cells have an invalid cell closer than ``radius``, on the host.

    The dilation of ``invalid`` by the open disc of that radius, as a
    correlation through the FFT; a periodic field is first extended by wrap.
    """
    reach = tuple(math.ceil(radius / step) for step in steps)
    offsets = [
        np.arange(-r, r + 1) * step for r, step in zip(reach, steps, strict=True)
    ]
    # the open disc (i Δy)² + (j Δx)² < r²
    disc = np.add.outer(offsets[0] ** 2, offsets[1] ** 2) < radius * radius
    indicator = invalid.astype(np.float64)
    if periodic:
        for axis, r in enumerate(reach):
            indicator = pad_axis(np, indicator, axis, r, r, "wrap")
    # the count of invalid cells inside the disc about each cell
    count = fft_filter(indicator, disc.astype(np.float64), boundary="constant")
    if periodic:
        rows = slice(reach[0], reach[0] + invalid.shape[0])
        cols = slice(reach[1], reach[1] + invalid.shape[1])
        count = count[rows, cols]
    return count > 0.5


def cone_of_influence_2d(
    mask: Any,
    spacing: float | Sequence[float],
    scales: Any,
    *,
    reach: float = math.sqrt(2.0),
    periodic: bool = False,
) -> np.ndarray:
    """Which 2-D wavelet coefficients the edges and the gaps of a field do not reach.

        trusted(s, r) = d(r) ≥ reach · s

    with d(r) the distance from the cell r to the nearer of the grid's edge
    (the outermost cell centres, along y or x) and the nearest invalid cell
    (Euclidean, in the unit of ``spacing``), and invalid cells never trusted.

    The rule is diagnostix's: √2 s is the e-folding distance of the
    wavelet's power, where the power of a spike at an edge has fallen by e²,
    the cone of influence of Torrence and Compo and of `cone_of_influence`
    for a Morlet, because the envelope of `cwt_2d` at scale s is a Gaussian
    of standard deviation s as the 1-D Morlet's is. xrops trusted
    d > s x₀, the distance at which the power has fallen only by e, which
    keeps coefficients the edge still moves by a third of their power. What
    the rule takes from xrops is that a gap is an edge too: a land cell or a
    NaN is as untrustworthy a neighbour as the end of the grid, so the
    distance runs to it as well. Pass ``reach=1.0`` for the xrops cone
    (except at d = reach · s exactly, which it leaves out).

    Args:
        mask: True where the field is valid, (y, x); pass ``~np.isnan(field)``
            for NaN gaps. Read on the host.
        spacing: (Δy, Δx), or one number for both.
        scales: s, as in `cwt_2d`.
        reach: The distance in units of s an edge or a gap is felt over.
        periodic: Whether the field repeats, so has no edges (gaps still
            count, across the wrap).

    Returns:
        The trusted coefficients, a boolean NumPy array (scale, y, x).

    Raises:
        ValidationError: If ``mask`` is not 2-D, or ``spacing``, ``scales``
            or ``reach`` is not valid.

    Examples:
        >>> import numpy as np
        >>> from functax.transform import cone_of_influence_2d
        >>> mask = np.ones((20, 30), dtype=bool)
        >>> mask[8:11, 14:16] = False
        >>> trusted = cone_of_influence_2d(mask, 1.0, [1.0, 3.0])
        >>> trusted.shape
        (2, 20, 30)
        >>> bool(trusted[0, 2, 2]), bool(trusted[1, 2, 2]), bool(trusted[0, 9, 13])
        (True, False, False)
    """
    valid = np.asarray(mask).astype(bool)
    if valid.ndim != 2:
        msg = f"'mask' must be 2-D (y, x), got shape {valid.shape}"
        raise ValidationError(msg)
    steps = _checked_spacing(spacing)
    s = _checked_scales(scales)
    if not (math.isfinite(reach) and reach > 0.0):
        msg = f"'reach' must be finite and positive, got {reach!r}"
        raise ValidationError(msg)
    ny, nx = valid.shape
    if periodic:
        edge = np.full((ny, nx), np.inf)
    else:
        from_y, from_x = (
            step * np.minimum(np.arange(n), n - 1 - np.arange(n))
            for n, step in zip((ny, nx), steps, strict=True)
        )
        # the distance to the nearer edge, along y or along x
        edge = np.minimum(from_y[:, np.newaxis], from_x[np.newaxis, :])
    trusted = np.empty((s.size, ny, nx), dtype=bool)
    for index, scale in enumerate(s):
        radius = reach * scale
        inside = valid & (edge >= radius)
        if not valid.all():
            inside &= ~_near_invalid(~valid, steps, radius, periodic)
        trusted[index] = inside
    return trusted
