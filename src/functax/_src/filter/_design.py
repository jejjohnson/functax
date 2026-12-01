"""Filter design and zero-phase application along one axis: FIR taps and IIR sections.

`fir_taps` designs windowed-sinc taps (Lanczos or Kaiser) on the host with
NumPy, and `butterworth_sos` the second-order sections of a Butterworth filter
through SciPy (the ``functax[scipy]`` extra). `fir_filtfilt` and
`sos_filtfilt` apply them forward and backward, so the phase cancels, with
the odd extension and the steady-state start of ``scipy.signal.filtfilt``
and ``sosfiltfilt``. Both run on NumPy or JAX: the recursion of an IIR
section is a loop in NumPy and ``lax.scan`` in JAX.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

import numpy as np

from functax._src._backend import import_scipy
from functax._src.filter._boundary import (
    as_float_array,
    normalise_axes,
    pad_axis,
    window_slice,
)
from functax.exceptions import ValidationError


__all__ = ["butterworth_sos", "fir_filtfilt", "fir_taps", "sos_filtfilt"]


BTYPES: tuple[str, ...] = ("low", "high", "bandpass", "bandstop")
"""The responses `fir_taps` and `butterworth_sos` design, by SciPy's names."""

_WINDOWS: tuple[str, ...] = ("lanczos", "kaiser")


def _checked_cutoff(cutoff: float | Sequence[float], btype: str) -> tuple[float, ...]:
    """The cutoff as one or two fractions of the Nyquist rate in (0, 1).

    Raises:
        ValidationError: If ``btype`` is unknown, or the cutoff does not fit it.
    """
    if btype not in BTYPES:
        msg = f"'btype' must be one of {BTYPES}, got {btype!r}"
        raise ValidationError(msg)
    band = btype in ("bandpass", "bandstop")
    values = np.atleast_1d(np.asarray(cutoff, dtype=np.float64))
    if values.shape != ((2,) if band else (1,)):
        need = "a pair (low, high)" if band else "one number"
        msg = f"'cutoff' of a {btype!r} filter must be {need}, got {cutoff!r}"
        raise ValidationError(msg)
    if not ((values > 0.0) & (values < 1.0)).all():
        msg = f"'cutoff' must lie in (0, 1), a fraction of Nyquist, got {cutoff!r}"
        raise ValidationError(msg)
    if band and values[0] >= values[1]:
        msg = f"'cutoff' must be (low, high) with low < high, got {cutoff!r}"
        raise ValidationError(msg)
    return tuple(float(v) for v in values)


def _kaiser_beta(attenuation_db: float) -> float:
    """β of the Kaiser window for a stop-band attenuation in dB (Kaiser 1974)."""
    a = attenuation_db
    if a > 50.0:
        return 0.1102 * (a - 8.7)
    if a > 21.0:
        return 0.5842 * (a - 21.0) ** 0.4 + 0.07886 * (a - 21.0)
    return 0.0


def _default_taps(cutoff: tuple[float, ...], window: str, attenuation_db: float) -> int:
    """An odd tap count: 2⌈2/f⌉ + 1 for Lanczos, Kaiser's estimate otherwise."""
    smallest = min(cutoff)
    if window == "lanczos":
        return int(2 * math.ceil(2.0 / smallest) + 1)
    # Kaiser's order for a transition band of f/2: (A − 7.95) / (2.285 π Δf) + 1
    width = max(smallest / 2.0, np.finfo(np.float64).eps)
    taps = math.ceil((attenuation_db - 7.95) / 2.285 / (math.pi * width) + 1)
    return max(taps + (1 - taps % 2), 3)


def _lowpass(
    cutoff: float, n_taps: int, window: str, attenuation_db: float
) -> np.ndarray:
    """Windowed-sinc low-pass taps of unit sum, hₙ ∝ f sinc(f n) w(n)."""
    half = (n_taps - 1) // 2
    offsets = np.arange(-half, half + 1, dtype=np.float64)
    # f sinc(f n), the ideal low-pass at f of Nyquist
    taps = cutoff * np.sinc(cutoff * offsets)
    if window == "lanczos":
        taps = taps * np.sinc(offsets / half)
    else:
        taps = taps * np.kaiser(n_taps, _kaiser_beta(attenuation_db))
    return taps / taps.sum()


def fir_taps(
    cutoff: float | Sequence[float],
    n_taps: int | None = None,
    *,
    window: str = "lanczos",
    btype: str = "low",
    attenuation_db: float = 60.0,
) -> np.ndarray:
    """The odd-length taps of a windowed-sinc FIR filter, on the host.

        hₙ = f sinc(f n) w(n) / ∑ₘ f sinc(f m) w(m),   n = −r … r

    a low-pass at f, a fraction of the Nyquist rate, with unit gain at 0. The
    window w is Lanczos, sinc(n / r), or Kaiser, I₀(β (1 − (n/r)²)^½) / I₀(β)
    with β from the stop-band attenuation. A high-pass is δ − h, a band-pass
    the difference of two low-passes and a band-stop δ minus a band-pass.
    These are the taps of xrops ``fir_filter``.

    Args:
        cutoff: f in (0, 1), a fraction of the Nyquist rate 1/(2Δ); a pair
            (low, high) for ``"bandpass"`` and ``"bandstop"``.
        n_taps: The tap count 2r + 1, odd and at least 3. ``None`` gives
            2⌈2/f⌉ + 1 for Lanczos and Kaiser's estimate for a transition band
            of f/2 otherwise, with f the smaller cutoff.
        window: ``"lanczos"`` or ``"kaiser"``.
        btype: ``"low"``, ``"high"``, ``"bandpass"`` or ``"bandstop"``.
        attenuation_db: A, the Kaiser stop-band attenuation in decibels.

    Returns:
        The taps h, a float64 NumPy array of odd length, symmetric.

    Raises:
        ValidationError: If ``cutoff`` does not fit ``btype``, ``n_taps`` is
            not odd and at least 3, or ``window``, ``btype`` or
            ``attenuation_db`` is not valid.

    Examples:
        >>> import numpy as np
        >>> from functax.filter import fir_taps
        >>> taps = fir_taps(0.2)
        >>> taps.shape, bool(np.isclose(taps.sum(), 1.0))
        ((21,), True)

        A high-pass passes nothing at 0:

        >>> bool(
        ...     np.isclose(
        ...         fir_taps(0.2, 31, window="kaiser", btype="high").sum(), 0.0
        ...     )
        ... )
        True
    """
    bounds = _checked_cutoff(cutoff, btype)
    if window not in _WINDOWS:
        msg = f"'window' must be one of {_WINDOWS}, got {window!r}"
        raise ValidationError(msg)
    if not (math.isfinite(attenuation_db) and attenuation_db > 0.0):
        msg = f"'attenuation_db' must be positive, got {attenuation_db}"
        raise ValidationError(msg)
    if n_taps is None:
        n_taps = _default_taps(bounds, window, attenuation_db)
    if (
        isinstance(n_taps, bool)
        or int(n_taps) != n_taps
        or n_taps < 3
        or n_taps % 2 == 0
    ):
        msg = f"'n_taps' must be an odd integer of at least 3, got {n_taps!r}"
        raise ValidationError(msg)
    n_taps = int(n_taps)
    centre = (n_taps - 1) // 2
    if len(bounds) == 2:
        low, high = bounds
        taps = _lowpass(high, n_taps, window, attenuation_db) - _lowpass(
            low, n_taps, window, attenuation_db
        )
    else:
        taps = _lowpass(bounds[0], n_taps, window, attenuation_db)
    if btype in ("high", "bandstop"):
        # δ − h, the complement
        taps = -taps
        taps[centre] += 1.0
    return taps


def butterworth_sos(
    cutoff: float | Sequence[float],
    order: int,
    *,
    btype: str = "low",
) -> np.ndarray:
    """The second-order sections of a digital Butterworth filter, on the host.

        |H(f)|² = 1 / (1 + (f / f_c)^{2n})   (low-pass)

    from ``scipy.signal.butter(order, cutoff, btype, output="sos")``, so it
    needs the ``functax[scipy]`` extra. Apply them with `sos_filtfilt`.

    Args:
        cutoff: f_c in (0, 1), a fraction of the Nyquist rate; a pair (low,
            high) for ``"bandpass"`` and ``"bandstop"``.
        order: n, a positive integer.
        btype: ``"low"``, ``"high"``, ``"bandpass"`` or ``"bandstop"``.

    Returns:
        The sections, a float64 NumPy array of shape (S, 6), each row
        (b₀, b₁, b₂, 1, a₁, a₂).

    Raises:
        ValidationError: If ``cutoff`` does not fit ``btype`` or ``order`` is
            not a positive integer.
        MissingExtraError: If SciPy cannot be imported.

    Examples:
        >>> from functax.filter import butterworth_sos
        >>> butterworth_sos(0.25, 4).shape
        (2, 6)
        >>> butterworth_sos((0.1, 0.3), 2, btype="bandpass").shape
        (2, 6)
    """
    bounds = _checked_cutoff(cutoff, btype)
    if isinstance(order, bool) or int(order) != order or order < 1:
        msg = f"'order' must be a positive integer, got {order!r}"
        raise ValidationError(msg)
    signal = import_scipy("signal", needed_by="butterworth_sos")
    critical = bounds if len(bounds) == 2 else bounds[0]
    return np.asarray(signal.butter(int(order), critical, btype=btype, output="sos"))


def _odd_extension(xp: ModuleType, x: Any, axis: int, length: int) -> Any:
    """``x`` extended by ``length`` cells at both ends, odd about each end value.

    x(−j) = 2 x(0) − x(j) and x(N − 1 + j) = 2 x(N − 1) − x(N − 1 − j), the
    ``padtype="odd"`` of ``scipy.signal.filtfilt``.
    """
    n = x.shape[axis]
    first = x[window_slice(x.ndim, axis, 0, 1)]
    last = x[window_slice(x.ndim, axis, n - 1, 1)]
    # the 'mirror' pad gives x(j) at −j, the reflection without the end
    mirrored = pad_axis(xp, x, axis, length, length, "mirror")
    left = 2 * first - mirrored[window_slice(x.ndim, axis, 0, length)]
    right = 2 * last - mirrored[window_slice(x.ndim, axis, n + length, length)]
    return xp.concatenate([left, x, right], axis=axis)


def _flip(xp: ModuleType, x: Any, axis: int) -> Any:
    """``x`` reversed along ``axis``."""
    return xp.flip(x, axis=axis)


def _filtfilt(
    xp: ModuleType,
    x: Any,
    axis: int,
    pad: int,
    one_way: Callable[[Any], Any],
) -> Any:
    """Forward, then backward, on the odd extension of ``x``, cropped back to N."""
    n = x.shape[axis]
    if n <= pad:
        msg = f"'x' must have more than {pad} samples along axis {axis}, got {n}"
        raise ValidationError(msg)
    extended = _odd_extension(xp, x, axis, pad)
    forward = one_way(extended)
    backward = _flip(xp, one_way(_flip(xp, forward, axis)), axis)
    return backward[window_slice(x.ndim, axis, pad, n)]


def fir_filtfilt(x: Any, taps: Any, *, axis: int = -1) -> Any:
    """Apply FIR taps forward and backward along one axis, so the phase cancels.

        y = h ∗ flip(h ∗ x̃),   |Y(f)| = |H(f)|² |X(f)|

    with x̃ the odd extension of x by 3K samples at each end and each pass
    started in the steady state of its first value, as
    ``scipy.signal.filtfilt(h, [1], x, axis=axis)``.

    Args:
        x: The series, NumPy or JAX; the output has its namespace and dtype.
            NaN spreads to the whole series.
        taps: The K taps h, any length, as from `fir_taps`.
        axis: The axis to filter, with more than 3K samples.

    Returns:
        The filtered series, the shape of ``x``.

    Raises:
        ValidationError: If ``x`` is not floating, ``taps`` is not 1-D, or the
            axis is out of range or too short.

    Examples:
        A low-pass keeps a slow wave and removes a fast one:

        >>> import numpy as np
        >>> from functax.filter import fir_filtfilt, fir_taps
        >>> t = np.arange(400)
        >>> slow = np.sin(2 * np.pi * t / 100)
        >>> y = fir_filtfilt(slow + np.sin(2 * np.pi * t / 4), fir_taps(0.1))
        >>> bool(np.abs(y - slow)[50:-50].max() < 0.01)
        True

        On JAX it traces under ``jit``:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> f = jax.jit(lambda v: fir_filtfilt(v, jnp.full(3, 1 / 3), axis=0))
        >>> f(jnp.ones((20, 2))).shape
        (20, 2)
    """
    xp, x = as_float_array(x)
    (axis,) = normalise_axes(x.ndim, (axis,))
    h = xp.asarray(taps, dtype=x.dtype)
    if h.ndim != 1 or h.shape[0] < 1:
        msg = f"'taps' must be 1-D and not empty, got shape {tuple(h.shape)}"
        raise ValidationError(msg)
    k = h.shape[0]

    def one_way(series: Any) -> Any:
        # yₙ = ∑ⱼ hⱼ xₙ₋ⱼ, with x before the start held at its first value
        n = series.shape[axis]
        held = pad_axis(xp, series, axis, k - 1, 0, "nearest")
        out = h[0] * held[window_slice(series.ndim, axis, k - 1, n)]
        for lag in range(1, k):
            start = k - 1 - lag
            out = out + h[lag] * held[window_slice(series.ndim, axis, start, n)]
        return out

    return _filtfilt(xp, x, axis, 3 * k, one_way)


def _section_steady_state(sos: np.ndarray) -> np.ndarray:
    """The state of each section for a constant input of 1, (S, 2), on the host.

    The ``sosfilt_zi`` of SciPy: the ``lfilter_zi`` of each biquad, scaled by
    the DC gain of the sections before it.
    """
    states = np.empty((sos.shape[0], 2))
    gain = 1.0
    for index, (b0, b1, b2, a0, a1, a2) in enumerate(sos):
        b = np.array([b0, b1, b2]) / a0
        a = np.array([1.0, a1 / a0, a2 / a0])
        # (I − Aᵀ) z = b₁: − a₁: b₀, the steady state of the transposed form
        system = np.array([[1.0 + a[1], -1.0], [a[2], 1.0]])
        rhs = b[1:] - a[1:] * b[0]
        states[index] = gain * np.linalg.solve(system, rhs)
        gain *= b.sum() / a.sum()
    return states


def _scan(
    xp: ModuleType, step: Callable[[Any, Any], tuple[Any, Any]], carry: Any, xs: Any
) -> Any:
    """The outputs of ``step`` over the leading axis of ``xs``, a loop or a scan."""
    if xp.__name__ == "numpy":
        outs = []
        for sample in xs:
            carry, out = step(carry, sample)
            outs.append(out)
        return xp.stack(outs)
    import jax

    _, outs = jax.lax.scan(step, carry, xs)
    return outs


def sos_filtfilt(x: Any, sos: Any, *, axis: int = -1) -> Any:
    """Apply second-order sections forward and backward along one axis.

        H(z) = ∏ₛ (b₀ₛ + b₁ₛ z⁻¹ + b₂ₛ z⁻²) / (1 + a₁ₛ z⁻¹ + a₂ₛ z⁻²)

    run in the transposed direct form II, forward and then backward, so
    |Y| = |H|² |X| with no phase shift. As ``scipy.signal.sosfiltfilt``, the
    series is extended oddly by 3(2S + 1) samples at each end, less the
    trailing zero coefficients, and each pass starts in the steady state of
    its first value.

    Args:
        x: The series, NumPy or JAX; the output has its namespace and dtype.
            NaN spreads to the rest of the series.
        sos: The S sections, (S, 6), as from `butterworth_sos`; host values.
        axis: The axis to filter, longer than the extension.

    Returns:
        The filtered series, the shape of ``x``.

    Raises:
        ValidationError: If ``x`` is not floating, ``sos`` is not (S, 6) with
            a₀ ≠ 0, or the axis is out of range or too short.

    Examples:
        >>> import numpy as np
        >>> from functax.filter import butterworth_sos, sos_filtfilt
        >>> t = np.arange(400)
        >>> slow = np.sin(2 * np.pi * t / 100)
        >>> sos = butterworth_sos(0.1, 4)
        >>> y = sos_filtfilt(slow + np.sin(2 * np.pi * t / 4), sos)
        >>> bool(np.abs(y - slow)[50:-50].max() < 0.01)
        True

        On JAX it runs as ``lax.scan``:

        >>> import jax.numpy as jnp
        >>> sos_filtfilt(jnp.ones((2, 40)), sos).shape
        (2, 40)
    """
    xp, x = as_float_array(x)
    (axis,) = normalise_axes(x.ndim, (axis,))
    sections = np.asarray(sos, dtype=np.float64)
    if sections.ndim != 2 or sections.shape[1] != 6 or sections.shape[0] < 1:
        msg = f"'sos' must have shape (S, 6), got {sections.shape}"
        raise ValidationError(msg)
    if (sections[:, 3] == 0.0).any():
        msg = "'sos' must have a₀ ≠ 0 in every section"
        raise ValidationError(msg)
    # a₀ = 1 in every section
    sections = sections / sections[:, 3:4]
    n_sections = sections.shape[0]
    trailing = min(int((sections[:, 2] == 0).sum()), int((sections[:, 5] == 0).sum()))
    pad = 3 * (2 * n_sections + 1 - trailing)
    unit_state = xp.asarray(_section_steady_state(sections), dtype=x.dtype)
    coefficients = [
        tuple(xp.asarray(value, dtype=x.dtype) for value in row) for row in sections
    ]

    def one_way(series: Any) -> Any:
        # time leads, so the scan runs over it
        moved = xp.moveaxis(series, axis, 0)
        first = moved[0]
        states = [
            (unit_state[s, 0] * first, unit_state[s, 1] * first)
            for s in range(n_sections)
        ]

        def step(carry: Any, sample: Any) -> tuple[Any, Any]:
            new = []
            value = sample
            for (b0, b1, b2, _, a1, a2), (z1, z2) in zip(
                coefficients, carry, strict=True
            ):
                # y = b₀ x + z₁; z₁ ← b₁ x − a₁ y + z₂; z₂ ← b₂ x − a₂ y
                out = b0 * value + z1
                new.append((b1 * value - a1 * out + z2, b2 * value - a2 * out))
                value = out
            return new, value

        filtered = _scan(xp, step, states, moved)
        return xp.moveaxis(filtered, 0, axis)

    return _filtfilt(xp, x, axis, pad, one_way)
