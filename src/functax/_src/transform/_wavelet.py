"""The continuous wavelet transform along one axis, its inverse and its mothers.

The transform of Torrence and Compo (1998): the series is transformed once
with the FFT, multiplied by the conjugate Fourier transform of the mother at
each scale and transformed back, so the cost is O(J N log N) for J scales.
The Morlet, Paul and derivative-of-Gaussian mothers carry their Fourier
period, the e-folding reach of an edge and the reconstruction constant. The
code runs on NumPy or JAX through the namespace of the input; the scales and
the mother are host values.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from functax._src._backend import namespace
from functax._src.filter._boundary import normalise_axes
from functax.exceptions import ValidationError


__all__ = ["Mother", "cone_of_influence", "cwt", "icwt", "wavelet_scales"]


MOTHERS: dict[str, float] = {"morlet": 6.0, "paul": 4.0, "dog": 2.0}
"""Each mother's default parameter: ω₀ of a Morlet, the order of a Paul, the
derivative of a Gaussian (Torrence and Compo 1998)."""

# below this ω₀ a Morlet wavelet has a mean, and its inverse no constant
_SMALLEST_MORLET = 5.0


@dataclasses.dataclass(frozen=True)
class Mother:
    """A mother wavelet of Torrence and Compo (1998): Morlet, Paul or DoG.

    ``"morlet"`` is a plane wave of ω₀ under a Gaussian, ``"paul"`` the Paul
    wavelet of order m and ``"dog"`` the m-th derivative of a Gaussian (the
    Mexican hat for m = 2). The first two are complex with no negative
    frequencies; the DoG is real. Each has unit energy. The Paul and DoG of
    Torrence and Compo differ from these by a constant phase (iᵐ for Paul),
    which `phase` records, so ψ̂ here is real and non-negative for η > 0.

    Attributes:
        name: ``"morlet"``, ``"paul"`` or ``"dog"``.
        param: ω₀ for Morlet (6 by default), the order m for Paul (4) or the
            derivative m for DoG (2); ``None`` gives the default.

    Raises:
        ValidationError: If ``name`` is unknown, or ``param`` is not positive
            (a whole number for Paul and DoG).

    Examples:
        >>> from functax.transform import Mother
        >>> morlet = Mother("morlet")
        >>> morlet.param, round(morlet.period, 4), round(morlet.reach, 4)
        (6.0, 1.033, 1.4142)
        >>> Mother("dog").degrees_of_freedom
        1
    """

    name: str = "morlet"
    param: int | float | None = None

    def __post_init__(self) -> None:
        if self.name not in MOTHERS:
            msg = f"'name' must be one of {tuple(MOTHERS)}, got {self.name!r}"
            raise ValidationError(msg)
        value = MOTHERS[self.name] if self.param is None else float(self.param)
        whole = self.name == "morlet" or value.is_integer()
        if not (math.isfinite(value) and value > 0.0 and whole):
            kind = "number" if self.name == "morlet" else "whole number"
            msg = (
                f"'param' of {self.name!r} must be a positive {kind}, "
                f"got {self.param!r}"
            )
            raise ValidationError(msg)
        object.__setattr__(self, "param", value)

    @property
    def _m(self) -> float:
        """The parameter, never ``None`` after ``__post_init__``."""
        assert self.param is not None
        return self.param

    @property
    def period(self) -> float:
        """λ/s, the Fourier period of a scale of 1.

        4π / (ω₀ + (2 + ω₀²)^½) for Morlet, 4π / (2m + 1) for Paul and
        2π / (m + ½)^½ for DoG.
        """
        m = self._m
        if self.name == "morlet":
            return 4.0 * math.pi / (m + math.sqrt(2.0 + m * m))
        if self.name == "paul":
            return 4.0 * math.pi / (2.0 * m + 1.0)
        return 2.0 * math.pi / math.sqrt(m + 0.5)

    @property
    def reach(self) -> float:
        """The e-folding distance of an edge at a scale of 1: √2, or 1/√2 for Paul.

        The power of a spike at an edge falls by e² at a distance of reach · s,
        the cone of influence of Torrence and Compo.
        """
        return math.sqrt(0.5) if self.name == "paul" else math.sqrt(2.0)

    @property
    def degrees_of_freedom(self) -> int:
        """2 for a complex mother, whose power is a sum of two squares; 1 for DoG."""
        return 1 if self.name == "dog" else 2

    @property
    def phase(self) -> complex:
        """The constant phase of the conjugate of ψ̂: 1, or −i^(m mod 4) for DoG."""
        if self.name == "dog":
            return -(1j ** (int(self._m) % 4))
        return 1.0 + 0.0j

    def fourier(self, eta: Any) -> np.ndarray:
        """The conjugate of ψ̂(η) without its `phase`, on the host: real.

            Morlet: π^(−¼) exp(−(η − ω₀)²/2) H(η)
            Paul:   2ᵐ / (m (2m − 1)!)^½ ηᵐ exp(−η) H(η)
            DoG:    Γ(m + ½)^(−½) ηᵐ exp(−η²/2)

        with H the unit step.

        Args:
            eta: η = s ω, the scale times the angular frequency.

        Returns:
            The values, a float64 NumPy array the shape of ``eta``.
        """
        eta = np.asarray(eta, dtype=np.float64)
        m = self._m
        if self.name == "dog":
            norm = math.sqrt(1.0 / math.gamma(m + 0.5))
            return norm * eta**m * np.exp(-0.5 * eta**2)
        positive = np.where(eta > 0.0, eta, 0.0)
        if self.name == "morlet":
            values = math.pi**-0.25 * np.exp(-0.5 * (positive - m) ** 2)
        else:
            norm = 2.0**m / math.sqrt(m * math.gamma(2.0 * m))
            values = norm * positive**m * np.exp(-positive)
        return np.where(eta > 0.0, values, 0.0)

    @property
    def reconstruction_constant(self) -> float:
        """C in x(t) = (δj Δt^½ / C) ∑ⱼ Re W(sⱼ, t) / sⱼ^½.

        C = (√(2π) / (2 ln 2)) ∫₀^∞ ψ̂(η)/η dη for a complex mother and twice
        that for a real one, whose negative frequencies count too (Torrence
        and Compo 1998, eq. 11, with their C_δ ψ₀(0) folded in).

        Raises:
            ValidationError: If the mother has no such constant: an odd DoG,
                or a Morlet with ω₀ < 5.
        """
        m = self._m
        real = self.phase.imag == 0.0
        if not real or (self.name == "morlet" and m < _SMALLEST_MORLET):
            msg = (
                f"a {self.name!r} of param {m:g} has no inverse: 'dog' needs an "
                f"even one, and 'morlet' at least {_SMALLEST_MORLET:g}"
            )
            raise ValidationError(msg)
        if self.name == "morlet":
            # the integrand is below 1e-5 of its largest where it is cut
            eta = np.linspace(max(m - 12.0, 1e-3), m + 12.0, 40001)
            values = self.fourier(eta) / eta
            # the trapezoid rule
            integral = float(np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(eta)))
        elif self.name == "paul":
            # ∫ η^(m−1) e^(−η) dη = Γ(m)
            norm = 2.0**m / math.sqrt(m * math.gamma(2.0 * m))
            integral = norm * math.gamma(m)
        else:
            # ∫ η^(m−1) e^(−η²/2) dη = 2^(m/2 − 1) Γ(m/2), on both halves
            norm = math.sqrt(1.0 / math.gamma(m + 0.5))
            integral = 2.0 * norm * 2.0 ** (0.5 * m - 1.0) * math.gamma(0.5 * m)
        return self.phase.real * integral * math.sqrt(2.0 * math.pi) / math.log(4.0)


def _checked_step(dt: float) -> float:
    """``dt`` as a positive finite float."""
    if not (math.isfinite(dt) and dt > 0.0):
        msg = f"'dt' must be finite and positive, got {dt!r}"
        raise ValidationError(msg)
    return float(dt)


def _checked_scales(scales: Any) -> np.ndarray:
    """The scales as a 1-D float64 host array, positive, finite and ascending."""
    s = np.asarray(scales, dtype=np.float64)
    if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all():
        msg = f"'scales' must be 1-D, finite and not empty, got shape {s.shape}"
        raise ValidationError(msg)
    if s[0] <= 0.0 or (np.diff(s) <= 0.0).any():
        msg = "'scales' must be positive and ascending"
        raise ValidationError(msg)
    return s


def wavelet_scales(
    dt: float,
    n: int,
    *,
    s0: float | None = None,
    dj: float = 0.25,
    j_max: int | None = None,
) -> np.ndarray:
    """The geometric scales sⱼ = s₀ 2^{j δj}, j = 0 … J, of Torrence and Compo.

    By default s₀ = 2Δt, the smallest scale the samples resolve, and
    J = ⌊log₂(N Δt / s₀) / δj⌋, so the largest scale is at most the length of
    the series.

    Args:
        dt: Δt, the spacing of the samples.
        n: N, the number of samples.
        s0: s₀, the smallest scale; 2Δt if not given.
        dj: δj, the octaves between neighbouring scales.
        j_max: J, the index of the largest scale; from N if not given.

    Returns:
        The J + 1 scales, ascending, a float64 NumPy array.

    Raises:
        ValidationError: If ``dt``, ``s0`` or ``dj`` is not positive, ``n``
            is below 1, or J would be negative.

    Examples:
        >>> from functax.transform import wavelet_scales
        >>> scales = wavelet_scales(0.5, 256)
        >>> scales.shape, float(scales[0]), float(scales[-1])
        ((29,), 1.0, 128.0)
        >>> wavelet_scales(1.0, 64, s0=4.0, dj=1.0).tolist()
        [4.0, 8.0, 16.0, 32.0, 64.0]
    """
    step = _checked_step(dt)
    if not (math.isfinite(dj) and dj > 0.0):
        msg = f"'dj' must be finite and positive, got {dj!r}"
        raise ValidationError(msg)
    if isinstance(n, bool) or int(n) != n or n < 1:
        msg = f"'n' must be a positive integer, got {n!r}"
        raise ValidationError(msg)
    smallest = 2.0 * step if s0 is None else float(s0)
    if not (math.isfinite(smallest) and smallest > 0.0):
        msg = f"'s0' must be finite and positive, got {s0!r}"
        raise ValidationError(msg)
    if j_max is None:
        largest = math.floor(math.log2(n * step / smallest) / dj)
    else:
        largest = int(j_max)
    if largest < 0:
        msg = f"the largest scale index must be non-negative, got {largest}"
        raise ValidationError(msg)
    # sⱼ = s₀ 2^{j δj}
    return smallest * 2.0 ** (np.arange(largest + 1, dtype=np.float64) * dj)


def cwt(
    x: Any,
    dt: float,
    scales: Any,
    mother: Mother | None = None,
    *,
    axis: int = -1,
    periodic: bool = False,
) -> Any:
    """The continuous wavelet transform of a real series along one axis.

        W(s, t) = ∑ₖ x̂ₖ (2πs/Δt)^½ ψ̂*(s ωₖ) exp(i ωₖ t)

    with x̂ₖ the discrete Fourier coefficients of the series at the angular
    frequencies ωₖ and ψ̂ the unit-energy transform of the mother, so white
    noise of variance σ² has a mean power |W|² of σ² at every scale
    (Torrence and Compo 1998, eq. 4). Nothing is detrended: a mean left in
    the series is a step at both ends.

    Algorithm:
        1. Zero-pad the series to 2N samples, unless it is periodic.
        2. Take its FFT x̂.
        3. Multiply by the daughter (2πs/Δt)^½ ψ̂*(s ω) of each scale.
        4. Invert, and keep the first N samples.

    Args:
        x: N ≥ 2 samples of a real series along ``axis``, NumPy or JAX; the
            output has its namespace and the complex dtype of its precision.
        dt: Δt, the spacing of the samples.
        scales: s, concrete, positive and ascending, in the unit of ``dt``
            (`wavelet_scales`). Scales below 2Δt reach past the Nyquist
            frequency and are cut there.
        mother: The mother wavelet; a Morlet of ω₀ = 6 if not given.
        axis: The axis of the samples.
        periodic: Whether the series repeats; if not, it is padded with zeros
            to twice its length so nothing wraps.

    Returns:
        W, complex, with the other axes first and then (scale, sample).

    Raises:
        ValidationError: If ``x`` is not real floating, has fewer than 2
            samples, or ``dt``, ``scales`` or ``axis`` is not valid.

    Examples:
        The power of a cosine of period 8 peaks at the scale of that period:

        >>> import numpy as np
        >>> from functax.transform import Mother, cwt, wavelet_scales
        >>> t = 0.5 * np.arange(256)
        >>> scales = wavelet_scales(0.5, 256, dj=0.125)
        >>> w = cwt(np.cos(2 * np.pi * t / 8), 0.5, scales)
        >>> w.shape, w.dtype
        ((57, 256), dtype('complex128'))
        >>> peak = int(np.argmax(np.abs(w[:, 128])))
        >>> bool(abs(scales[peak] * Mother().period - 8.0) < 0.5)
        True

        Along the first axis of a batch, with a Mexican hat, on JAX:

        >>> import jax.numpy as jnp
        >>> cwt(jnp.ones((64, 3)), 1.0, [2.0, 4.0], Mother("dog"), axis=0).shape
        (3, 2, 64)

    References:
        Torrence, C. and Compo, G. P. (1998). A practical guide to wavelet
        analysis. Bulletin of the American Meteorological Society 79(1),
        61–78.
    """
    xp = namespace(x)
    x = xp.asarray(x)
    if not np.issubdtype(x.dtype, np.floating):
        msg = f"'x' must be a real floating array, got dtype {x.dtype}"
        raise ValidationError(msg)
    step = _checked_step(dt)
    s = _checked_scales(scales)
    kind = Mother() if mother is None else mother
    (axis,) = normalise_axes(x.ndim, (axis,))
    x = xp.moveaxis(x, axis, -1)
    n = x.shape[-1]
    if n < 2:
        msg = f"'x' must have at least 2 samples along axis {axis}, got {n}"
        raise ValidationError(msg)
    length = n if periodic else 2 * n
    omega = 2.0 * np.pi * np.fft.fftfreq(length, step)
    # (2πs/Δt)^½ ψ̂*(s ω) · phase, one row per scale
    daughters = np.sqrt(2.0 * np.pi * s / step)[:, np.newaxis] * kind.fourier(
        s[:, np.newaxis] * omega
    )
    daughters = daughters * kind.phase
    complex_dtype = np.complex64 if x.dtype == np.float32 else np.complex128
    x_hat = xp.fft.fft(x.astype(complex_dtype), n=length, axis=-1)
    # not einx: the base install has only the array namespace
    w_hat = x_hat[..., np.newaxis, :] * xp.asarray(daughters, dtype=complex_dtype)
    return xp.fft.ifft(w_hat, axis=-1)[..., :n].astype(complex_dtype)


def icwt(
    coefficients: Any,
    dt: float,
    scales: Any,
    mother: Mother | None = None,
    *,
    axis: int = -1,
) -> Any:
    """A real series back from its wavelet coefficients, by the sum over scales.

        x(t) = (δj Δt^½ / C) ∑ⱼ Re W(sⱼ, t) / sⱼ^½

    with δj the octaves between neighbouring scales and C the
    `Mother.reconstruction_constant` (Torrence and Compo 1998, eq. 11). The
    sum stands in for an integral over scale, so it is as good as the scales
    are dense and wide; the mean of the series is at no scale and does not
    come back. To keep a band of periods, pass the coefficients of those
    scales only, with the same δj.

    Args:
        coefficients: W from `cwt`, with (scale, sample) on the last two axes.
        dt: Δt, the spacing of the samples.
        scales: s, the scales of the coefficients, geometric (`wavelet_scales`).
        mother: The mother of the transform; a Morlet of ω₀ = 6 if not given.
        axis: Where the sample axis goes in the output, as in `cwt`.

    Returns:
        x, real, the other axes with the samples at ``axis``.

    Raises:
        ValidationError: If there are fewer than two scales, they are not
            geometric or do not match the coefficients, or the mother has no
            inverse (an odd DoG, or a Morlet with ω₀ < 5).

    Examples:
        Two cosines come back from a dense set of scales:

        >>> import numpy as np
        >>> from functax.transform import cwt, icwt
        >>> t = 0.5 * np.arange(256)
        >>> x = np.cos(2 * np.pi * t / 8) + np.cos(2 * np.pi * t / 32)
        >>> scales = 0.25 * 2.0 ** np.arange(0.0, 10.0, 0.125)
        >>> w = cwt(x, 0.5, scales, periodic=True)
        >>> bool(np.abs(icwt(w, 0.5, scales) - x).max() < 1e-5)
        True

        The scales of one band give that band back:

        >>> from functax.transform import Mother
        >>> band = (scales * Mother().period >= 4) & (
        ...     scales * Mother().period <= 16
        ... )
        >>> fast = icwt(w[band], 0.5, scales[band])
        >>> bool(np.abs(fast - np.cos(2 * np.pi * t / 8)).max() < 0.02)
        True
    """
    xp = namespace(coefficients)
    w = xp.asarray(coefficients)
    step = _checked_step(dt)
    s = _checked_scales(scales)
    kind = Mother() if mother is None else mother
    constant = kind.reconstruction_constant
    if w.ndim < 2 or w.shape[-2] != s.size:
        msg = (
            f"'coefficients' must have {s.size} scales on the second-to-last "
            f"axis, got shape {tuple(w.shape)}"
        )
        raise ValidationError(msg)
    octaves = np.diff(np.log2(s))
    if octaves.size == 0 or np.ptp(octaves) > 1e-6 * np.mean(octaves):
        msg = "'scales' must hold at least 2 scales, in a geometric sequence"
        raise ValidationError(msg)
    # δj Δt^½ / (C sⱼ^½), one weight per scale
    weights = float(np.mean(octaves)) * np.sqrt(step / s) / constant
    real = xp.real(w)
    weights = xp.asarray(weights[:, np.newaxis], dtype=real.dtype)
    # x = ∑ⱼ weightⱼ Re W(sⱼ)
    x = xp.sum(real * weights, axis=-2)
    (target,) = normalise_axes(x.ndim, (axis,))
    return xp.moveaxis(x, -1, target)


def cone_of_influence(
    n: int, dt: float, mother: Mother | None = None, *, periodic: bool = False
) -> np.ndarray:
    """The largest scale the ends of a series do not reach, at each sample.

        s_max(t) = Δt min(t, N − 1 − t) / reach

    with reach the e-folding distance of `Mother.reach` (√2 for Morlet and
    DoG, 1/√2 for Paul): at a scale of s an edge is felt over reach · s, where
    the power of a spike there has fallen by e² (Torrence and Compo 1998,
    section 3g). The coefficient W(s, t) is trusted where s ≤ s_max(t), so
    ``scales[:, None] <= cone`` is the mask over (scale, sample). The 2-D
    `cone_of_influence_2d` uses the same rule.

    Args:
        n: N, the number of samples.
        dt: Δt, the spacing of the samples.
        mother: The mother; a Morlet of ω₀ = 6 if not given.
        periodic: Whether the series repeats, so has no ends: s_max = ∞.

    Returns:
        s_max, a float64 NumPy array of length N, in the unit of ``dt``; 0 at
        the two ends.

    Raises:
        ValidationError: If ``n`` is below 1 or ``dt`` is not positive.

    Examples:
        >>> import numpy as np
        >>> from functax.transform import cone_of_influence, wavelet_scales
        >>> cone = cone_of_influence(256, 0.5)
        >>> cone.shape, float(cone[0]), bool(np.isclose(cone[10], 5 / np.sqrt(2)))
        ((256,), 0.0, True)
        >>> trusted = wavelet_scales(0.5, 256)[:, None] <= cone
        >>> trusted.shape
        (29, 256)
    """
    step = _checked_step(dt)
    if isinstance(n, bool) or int(n) != n or n < 1:
        msg = f"'n' must be a positive integer, got {n!r}"
        raise ValidationError(msg)
    kind = Mother() if mother is None else mother
    if periodic:
        return np.full(int(n), np.inf)
    position = np.arange(int(n))
    # Δt min(t, N − 1 − t), the distance to the nearer end
    distance = step * np.minimum(position, n - 1 - position)
    return distance / kind.reach
