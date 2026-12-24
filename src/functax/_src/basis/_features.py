"""Feature maps of coordinates: Fourier features at given frequencies, and windows.

Each map evaluates a fixed set of basis functions φ(x) at the inputs. The
frequencies, periods and window centres are arguments: drawing random
frequencies from a kernel's spectral density is sampling, which stays with the
library that owns the kernel (kernellib, geonnax). Moved from geonnax
``randfeat`` and ``basis`` at ``be5537d`` with their names and signatures.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

from collections.abc import Sequence

import einx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Real

from functax._src._checks import check_values
from functax._src._dtypes import promote_integers
from functax.exceptions import ValidationError


__all__ = [
    "fourier_features",
    "gaussian_window_features",
    "hat_features",
    "rff_cosine_forward",
    "rff_forward",
    "seasonal_features",
    "seasonal_frequencies",
]


def rff_forward(
    W: Float[Array, "dim feature"],
    lengthscale: float | Float[Array, ""],
    n_features: int,
    x: Float[Array, " dim"],
) -> Float[Array, " 2*feature"]:
    """Random Fourier features at given frequencies, cosines then sines.

    φ(x) = √(1/F) [cos(xᵀW/ℓ), sin(xᵀW/ℓ)] for x ∈ ℝ^D and W ∈ ℝ^{D×F}, so
    φ(x)ᵀφ(x′) ≈ k(x, x′), the stationary kernel whose spectral density the
    columns of W were drawn from. Concatenating cosines and sines doubles the
    width to 2F.

    Args:
        W: The frequencies, one column per feature.
        lengthscale: ℓ, which divides every projection.
        n_features: F in the normalisation √(1/F), normally the number of
            columns of ``W``.
        x: One input point.

    Returns:
        φ(x), the cosines of the F projections followed by their sines.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.basis.features import rff_forward
        >>> W = jnp.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.5]])
        >>> rff_forward(W, 1.0, 3, jnp.array([0.3, -0.2])).shape
        (6,)
        >>> features = rff_forward(W, 1.0, 3, jnp.zeros(2))
        >>> bool(jnp.allclose(features @ features, 1.0))
        True
    """
    # xᵀW
    inner = einx.dot("dim, dim feature -> feature", x, W)
    # xᵀW/ℓ
    projection = inner / lengthscale
    # √(1/F)
    scale = jnp.sqrt(1.0 / n_features)
    cosine = jnp.cos(projection)
    sine = jnp.sin(projection)
    # [cos(xᵀW/ℓ), sin(xᵀW/ℓ)]
    features = einx.id("feature, feature -> (feature + feature)", cosine, sine)
    # φ = √(1/F) [cos(xᵀW/ℓ), sin(xᵀW/ℓ)]
    return scale * features


def rff_cosine_forward(
    W: Float[Array, "dim feature"],
    b: Float[Array, " feature"],
    lengthscale: float | Float[Array, ""],
    n_features: int,
    x: Float[Array, " dim"],
) -> Float[Array, " feature"]:
    """Random Fourier features with random phases, one cosine per frequency.

    φ(x) = √(2/F) cos(xᵀW/ℓ + b) for x ∈ ℝ^D, W ∈ ℝ^{D×F} and the phases
    b ∈ ℝ^F: the single-cosine form, whose width is the number of
    frequencies F.

    Args:
        W: The frequencies, one column per feature.
        b: The phases, one per feature (uniform on [0, 2π) for the usual
            estimator).
        lengthscale: ℓ, which divides every projection.
        n_features: F in the normalisation √(2/F), normally the number of
            columns of ``W``.
        x: One input point.

    Returns:
        φ(x), one cosine per frequency.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.basis.features import rff_cosine_forward
        >>> W = jnp.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.5]])
        >>> rff_cosine_forward(W, jnp.zeros(3), 1.0, 3, jnp.ones(2)).shape
        (3,)
        >>> features = rff_cosine_forward(W, jnp.zeros(3), 1.0, 3, jnp.zeros(2))
        >>> bool(jnp.allclose(features, jnp.sqrt(2.0 / 3.0)))
        True
    """
    # xᵀW
    inner = einx.dot("dim, dim feature -> feature", x, W)
    # xᵀW/ℓ + b
    projection = inner / lengthscale + b
    # √(2/F)
    scale = jnp.sqrt(2.0 / n_features)
    cosine = jnp.cos(projection)
    # φ = √(2/F) cos(xᵀW/ℓ + b)
    return scale * cosine


def fourier_features(
    x: Real[Array, " sample"],
    max_degree: int,
    *,
    rescale: bool = False,
) -> Float[Array, "sample feature"]:
    """Cosines and sines of a coordinate at dyadic frequencies.

    φ_{d,cos}(x) = cos(2π 2ᵈ x) and φ_{d,sin}(x) = sin(2π 2ᵈ x) for
    d = 0, …, D − 1, laid out as [cos₀, …, cos_{D−1}, sin₀, …, sin_{D−1}]
    (the layout of Google's bayesnf).

    Args:
        x: The coordinate at each sample. Integers become float32.
        max_degree: D, the number of dyadic frequencies; the output has 2D
            columns.
        rescale: Divide each (cos_d, sin_d) pair by d + 1, which biases a
            prior on the coefficients toward the low frequencies.

    Returns:
        The features, 2D columns per sample, in the dtype of ``x``.

    Raises:
        ValidationError: If ``max_degree`` is negative.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.basis.features import fourier_features
        >>> fourier_features(jnp.linspace(0.0, 1.0, 5), max_degree=3).shape
        (5, 6)
        >>> features = fourier_features(jnp.array([0.0]), max_degree=2)
        >>> bool(jnp.allclose(features, jnp.array([[1.0, 1.0, 0.0, 0.0]])))
        True
        >>> # rescaling divides the pair of degree d by d + 1
        >>> rescaled = fourier_features(jnp.array([0.0]), 2, rescale=True)
        >>> bool(jnp.allclose(rescaled, jnp.array([[1.0, 0.5, 0.0, 0.0]])))
        True
    """
    if max_degree < 0:
        msg = f"'max_degree' must be non-negative, got {max_degree}"
        raise ValidationError(msg)
    x = promote_integers(x)
    if max_degree == 0:
        # einx cannot solve for an axis of length zero
        return jnp.zeros((x.shape[0], 0), dtype=x.dtype)
    # the degrees in the dtype of x, so a float32 input stays float32 under x64
    degrees = jnp.arange(max_degree, dtype=x.dtype)
    # ω_d = 2π 2ᵈ
    frequencies = 2.0 * jnp.pi * 2.0**degrees
    # x ω_d
    phase = einx.multiply("sample, degree -> sample degree", x, frequencies)
    cosine = jnp.cos(phase)
    sine = jnp.sin(phase)
    # [cos(x ω_d), sin(x ω_d)]
    features = einx.id(
        "sample degree, sample degree -> sample (degree + degree)", cosine, sine
    )
    if rescale:
        # d + 1, once for the cosines and once for the sines
        weights = degrees + 1
        divisor = einx.id("degree, degree -> (degree + degree)", weights, weights)
        # φ_d / (d + 1)
        features = einx.divide("sample feature, feature", features, divisor)
    return features


def seasonal_frequencies(
    periods: Sequence[float],
    harmonics: Sequence[int],
) -> tuple[list[int], list[float]]:
    """The frequencies of the seasonal features, as Python lists.

    For each period τ_p with H_p harmonics, the frequencies are
    f_{p,h} = h/τ_p for h = 1, …, H_p, F = ∑_p H_p in all. The inputs and the
    result are Python values, so this runs while tracing and never needs a
    concrete array under ``jax.jit``.

    Args:
        periods: The periods τ_p.
        harmonics: H_p, the number of harmonics of each period.

    Returns:
        ``(period_index, frequency)``: the index p and the frequency of each of
        the F features.

    Raises:
        ValidationError: If ``periods`` and ``harmonics`` differ in length.

    Examples:
        >>> from functax.basis.features import seasonal_frequencies
        >>> seasonal_frequencies([7.0, 365.0], [1, 2])[0]
        [0, 1, 1]
        >>> seasonal_frequencies([4.0], [2])[1]
        [0.25, 0.5]
    """
    if len(periods) != len(harmonics):
        msg = (
            "'periods' and 'harmonics' must have the same length, got "
            f"{len(periods)} and {len(harmonics)}"
        )
        raise ValidationError(msg)
    period_index: list[int] = []
    frequencies: list[float] = []
    for index, (period, count) in enumerate(zip(periods, harmonics, strict=True)):
        for harmonic in range(1, int(count) + 1):
            period_index.append(index)
            frequencies.append(float(harmonic) / float(period))
    return period_index, frequencies


def seasonal_features(
    x: Real[Array, " sample"],
    periods: Sequence[float],
    harmonics: Sequence[int],
    *,
    rescale: bool = False,
) -> Float[Array, "sample feature"]:
    """Cosines and sines of a time at the harmonics of given periods.

    φ_{p,h,cos}(x) = cos(2π h x/τ_p) and φ_{p,h,sin}(x) = sin(2π h x/τ_p) for
    h = 1, …, H_p, laid out as the F cosines followed by the F sines, with
    F = ∑_p H_p. The periods and harmonic counts are Python values, so the map
    traces under ``jax.jit`` and ``lax.scan``.

    Args:
        x: The time at each sample. Integers become float32.
        periods: The periods τ_p, in the units of ``x``.
        harmonics: H_p, the number of harmonics of each period.
        rescale: Divide each (cos, sin) pair by its harmonic h within its
            period, which biases a prior toward the long wavelengths.

    Returns:
        The features, 2F columns per sample, in the dtype of ``x`` (zero
        columns when there are no harmonics).

    Raises:
        ValidationError: If ``periods`` and ``harmonics`` differ in length.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.basis.features import seasonal_features
        >>> x = jnp.linspace(0.0, 10.0, 4)
        >>> seasonal_features(x, [7.0, 365.0], [1, 2]).shape
        (4, 6)
        >>> seasonal_features(x, [7.0], [0]).shape
        (4, 0)
        >>> # at x = 0 every cosine is 1 and every sine 0
        >>> features = seasonal_features(jnp.zeros(1), [7.0], [2])
        >>> bool(jnp.allclose(features, jnp.array([[1.0, 1.0, 0.0, 0.0]])))
        True
    """
    x = promote_integers(x)
    _, frequency_list = seasonal_frequencies(periods, harmonics)
    if not frequency_list:
        return jnp.zeros((x.shape[0], 0), dtype=x.dtype)
    # the frequencies in the dtype of x: a float64 time (seconds since an
    # epoch) keeps a float64 phase rather than a float32-rounded 1/τ
    frequencies = jnp.asarray(frequency_list, dtype=x.dtype)
    # ω_{p,h} = 2π f_{p,h}
    angular = 2.0 * jnp.pi * frequencies
    # ω_{p,h} x
    phase = einx.multiply("sample, frequency -> sample frequency", x, angular)
    cosine = jnp.cos(phase)
    sine = jnp.sin(phase)
    # [cos(ω_{p,h} x), sin(ω_{p,h} x)]
    features = einx.id(
        "sample frequency, sample frequency -> sample (frequency + frequency)",
        cosine,
        sine,
    )
    if rescale:
        within: list[float] = []
        for count in harmonics:
            within.extend(range(1, int(count) + 1))
        # h, once for the cosines and once for the sines
        weights = jnp.asarray(within, dtype=x.dtype)
        divisor = einx.id(
            "frequency, frequency -> (frequency + frequency)", weights, weights
        )
        # φ_{p,h} / h
        features = einx.divide("sample feature, feature", features, divisor)
    return features


def gaussian_window_features(
    t: Float[Array, " sample"],
    centers: Float[Array, " feature"],
    widths: Float[Array, " feature"],
) -> Float[Array, "sample feature"]:
    """Gaussian windows in time, the temporal analogue of an RBF column.

    χ_a(t) = exp(−(t − t_a)² / (2 T_a²)): a soft gate centred at the time t_a
    with width T_a, the localised counterpart of `seasonal_features`.

    Args:
        t: The time at each sample.
        centers: The window centres t_a.
        widths: The window widths T_a.

    Returns:
        χ_a(t), one column per window.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.basis.features import gaussian_window_features
        >>> t = jnp.linspace(0.0, 10.0, 5)
        >>> gaussian_window_features(
        ...     t, jnp.array([2.0, 8.0]), jnp.array([1.0, 1.0])
        ... ).shape
        (5, 2)
        >>> window = gaussian_window_features(
        ...     jnp.array([5.0]), jnp.array([5.0]), jnp.array([2.0])
        ... )
        >>> bool(jnp.allclose(window, 1.0))
        True
        >>> # one width from the centre the window is exp(−½)
        >>> window = gaussian_window_features(
        ...     jnp.array([7.0]), jnp.array([5.0]), jnp.array([2.0])
        ... )
        >>> bool(jnp.allclose(window, jnp.exp(-0.5)))
        True
    """
    # t − t_a
    offset = einx.subtract("sample, feature -> sample feature", t, centers)
    # (t − t_a)/T_a
    scaled = einx.divide("sample feature, feature", offset, widths)
    # −(t − t_a)²/(2T_a²)
    exponent = -0.5 * scaled**2
    # χ_a = exp(−(t − t_a)²/(2T_a²))
    return jnp.exp(exponent)


def hat_features(
    t: Float[Array, " sample"],
    knots: Float[Array, " feature"],
) -> Float[Array, "sample feature"]:
    """Piecewise-linear windows on knots in time, so coefficients are knot values.

    χ_a(t) = max(0, min((t − t_{a−1})/(t_a − t_{a−1}), (t_{a+1} − t)/(t_{a+1} − t_a))):
    the hat on the knot t_a, 1 there, 0 at the neighbouring knots and linear in
    between. The first and the last hat hold the value 1 outside the knots, as
    `jax.numpy.interp` does, so the rows sum to 1 at every time and ∑_a w_a χ_a(t)
    is the linear interpolant of the values w_a.

    Each hat has a kink at its knots. An ODE solver that steps across a knot
    loses order, so pass the knots as step times; the gradient with respect to
    ``t`` at a knot is one-sided.

    Args:
        t: The time at each sample.
        knots: The knots t_a, strictly increasing and not necessarily evenly
            spaced.

    Returns:
        χ_a(t), one column per knot.

    Raises:
        ValidationError: If ``knots`` is empty, not one-dimensional or not
            strictly increasing. The order of traced knots is checked when the
            compiled code runs.

    Examples:
        Halfway between two knots each carries half of the weight, and past the
        last knot its value is held:

        >>> import jax.numpy as jnp
        >>> from functax.basis.features import hat_features
        >>> knots = jnp.array([0.0, 1.0, 3.0])
        >>> hat_features(jnp.array([0.5, 10.0]), knots).tolist()
        [[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]

        The expansion is the linear interpolant of its coefficients:

        >>> t = jnp.linspace(-1.0, 4.0, 11)
        >>> values = jnp.array([1.0, 2.0, 4.0])
        >>> expansion = hat_features(t, knots) @ values
        >>> bool(jnp.allclose(expansion, jnp.interp(t, knots, values)))
        True

        Knots that do not increase are rejected:

        >>> hat_features(
        ...     t, jnp.array([0.0, 0.0])
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ValidationError: 'knots' must be strictly increasing, got array([0., 0.])
    """
    if knots.ndim != 1 or knots.size == 0:
        msg = f"'knots' must be one-dimensional and non-empty, got shape {knots.shape}"
        raise ValidationError(msg)
    knots = promote_integers(knots)
    # written so that a NaN knot fails too
    unordered = ~jnp.all(jnp.diff(knots) > 0)
    knots = check_values(knots, unordered, "'knots' must be strictly increasing")
    # e_a, the values that are 1 at t_a and 0 at every other knot
    unit_values = jnp.eye(knots.size, dtype=knots.dtype)

    def hat(values: Float[Array, " feature"]) -> Float[Array, " sample"]:
        # χ_a(t), the linear interpolant of e_a
        return jnp.interp(t, knots, values)

    return jax.vmap(hat, out_axes=1)(unit_values)
