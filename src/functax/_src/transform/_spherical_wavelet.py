"""The spherical wavelet (scale-discretised, needlet) transform on a lat/lon grid.

A multiresolution analysis built on `SphericalHarmonicTransform`: each scale j
is a band-pass window hⱼ(ℓ) over the harmonic degree ℓ, and the windowed
coefficients are synthesised back to a full-resolution map, one per scale
(Marinucci et al. 2008; Wiaux et al. 2008). The squared windows partition
unity, ∑ⱼ hⱼ(ℓ)² = 1, so synthesis after analysis is exact up to the harmonic
transform's own error. Moved from geonnax ``layers/_spherical_wavelet`` at
``6e32651``, apart from `SphericalWaveletConv`, which learns weights per scale
and stays in geonnax.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from functax._src.basis._legendre import _check_degree
from functax._src.transform._sht import SphericalHarmonicTransform


__all__ = ["SphericalWaveletTransform"]


def _meyer_nu(t: Float[np.ndarray, "*batch"]) -> Float[np.ndarray, "*batch"]:
    """The Meyer polynomial ν: 0 for t ≤ 0, 1 for t ≥ 1, smooth in between.

    ν(t) = t⁴ (35 − 84t + 70t² − 20t³) on [0, 1], and ν(t) + ν(1 − t) = 1,
    which makes the sine and cosine tapers of `_partition_filters` a squared
    partition of unity.
    """
    t = np.clip(t, 0.0, 1.0)
    # 35 − 84t + 70t² − 20t³
    polynomial = 35.0 - 84.0 * t + 70.0 * t**2 - 20.0 * t**3
    # ν(t) = t⁴ (35 − 84t + 70t² − 20t³)
    return t**4 * polynomial


def _partition_filters(
    l_max: int, n_scales: int | None = None
) -> Float[np.ndarray, "scale degree"]:
    """Dyadic harmonic windows hⱼ(ℓ) over the degrees ℓ = 0, …, ℓ_max.

    With t = log₂ max(ℓ, 1) − j and the Meyer polynomial ν, scale j rises as
    hⱼ = sin(π/2 · ν(t + 1)) for −1 < t ≤ 0 and falls as
    hⱼ = cos(π/2 · ν(t)) for 0 < t < 1, and is 0 elsewhere; scale 0 is also 1
    for ℓ ≤ 1, as it has no coarser neighbour. Two scales overlap on each
    octave, so ∑ⱼ hⱼ(ℓ)² = 1 for every ℓ when the scales cover every octave
    (the default, ⌈log₂ max(ℓ_max, 2)⌉ + 1 of them). Fewer scales leave the
    highest degrees uncovered.

    Returns:
        The windows, (n_scales, ℓ_max + 1), non-negative, in float64.
    """
    degrees = np.arange(l_max + 1)
    # log₂ max(ℓ, 1)
    octave = np.log2(np.maximum(degrees, 1))
    # j_max = ⌈log₂ max(ℓ_max, 2)⌉
    finest = int(np.ceil(np.log2(max(l_max, 2))))
    count = finest + 1 if n_scales is None else n_scales

    filters = np.zeros((count, l_max + 1))
    for scale in range(count):
        # t = log₂ max(ℓ, 1) − j
        offset = octave - scale
        window = np.zeros_like(octave)
        # the hand-off from the coarser scale: hⱼ = sin(π/2 · ν(t + 1))
        rising = (offset > -1.0) & (offset <= 0.0)
        rising_taper = _meyer_nu(offset[rising] + 1.0)
        window[rising] = np.sin(0.5 * np.pi * rising_taper)
        # the hand-off to the finer scale: hⱼ = cos(π/2 · ν(t))
        falling = (offset > 0.0) & (offset < 1.0)
        falling_taper = _meyer_nu(offset[falling])
        window[falling] = np.cos(0.5 * np.pi * falling_taper)
        if scale == 0:
            window[octave <= 0.0] = 1.0
        filters[scale] = window
    return filters


class SphericalWaveletTransform(eqx.Module):
    """Scale-discretised (needlet) wavelet analysis and synthesis on the sphere.

    Analysis maps the grid values y of a field to one band-pass map per scale
    j = 0, …, S − 1, bⱼ(r̂) = ∑_{ℓ,m} hⱼ(ℓ) c_ℓm Y_ℓm(r̂) at r̂ ∈ S², with the
    harmonic coefficients c = SHT(y) of `SphericalHarmonicTransform`, the
    windows hⱼ(ℓ) and the real harmonics Y_ℓm; synthesis sums the
    maps back through the windows again, y = ∑ⱼ SHT⁻¹(hⱼ · SHT(bⱼ)). The
    squared windows partition unity, so synthesis after analysis is the
    identity on fields band-limited to ℓ_max, up to the SHT's own error. The
    windows pass through ``lax.stop_gradient``, as the SHT tables do, and like
    them must be left out of an optimiser with weight decay.

    Algorithm:
        1. Analysis: c = SHT(y), then each scale's windowed coefficients
           hⱼ(ℓ) c_ℓm are synthesised back to a map bⱼ.
        2. Synthesis: each map is analysed again, windowed once more and
           summed over the scales, ∑ⱼ hⱼ(ℓ) SHT(bⱼ)_ℓm, before one inverse SHT.

    Attributes:
        sht: The spherical-harmonic transform it wraps.
        filters: The windows hⱼ(ℓ), (n_scales, ℓ_max + 1).
        degree_index: The degree ℓ of each harmonic coefficient.
        n_scales: S, the number of scales.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from functax.transform import (
        ...     SphericalHarmonicTransform,
        ...     SphericalWaveletTransform,
        ... )
        >>> sht = SphericalHarmonicTransform.init(n_lat=12, n_lon=24, l_max=8)
        >>> swt = SphericalWaveletTransform.init(sht)
        >>> field = sht.inverse(jr.normal(jr.key(0), (2, 81)))
        >>> bands = swt.forward(field)
        >>> bands.shape
        (4, 2, 12, 24)
        >>> bool(jnp.allclose(swt.inverse(bands), field, atol=1e-12))
        True

    References:
        Marinucci, D., Pietrobon, D., Balbi, A., Baldi, P., Cabella, P.,
        Kerkyacharian, G., Natoli, P., Picard, D., Vittorio, N. (2008).
        Spherical needlets for cosmic microwave background data analysis.
        Monthly Notices of the Royal Astronomical Society, 383(2), 539–545.

        Wiaux, Y., McEwen, J. D., Vandergheynst, P., Blanc, O. (2008).
        Exact reconstruction with directional wavelets on the sphere.
        Monthly Notices of the Royal Astronomical Society, 388(2), 770–788.
    """

    sht: SphericalHarmonicTransform
    filters: Float[Array, "scale degree"]
    degree_index: Int[Array, " feature"]
    n_scales: int = eqx.field(static=True)

    @classmethod
    def init(
        cls, sht: SphericalHarmonicTransform, *, n_scales: int | None = None
    ) -> SphericalWaveletTransform:
        """The wavelet windows for the band limit of ``sht``.

        Args:
            sht: The spherical-harmonic transform to wrap.
            n_scales: S, the number of dyadic scales. The default,
                ⌈log₂ max(ℓ_max, 2)⌉ + 1, covers every octave up to ℓ_max, so
                the round trip is exact; fewer scales leave the highest
                degrees out.

        Returns:
            The `SphericalWaveletTransform`, its windows in the default dtype.

        Raises:
            ValidationError: If ``n_scales`` is not an integer of at least 1.

        Examples:
            >>> import jax.numpy as jnp
            >>> from functax.transform import (
            ...     SphericalHarmonicTransform,
            ...     SphericalWaveletTransform,
            ... )
            >>> sht = SphericalHarmonicTransform.init(5, 9, 4)
            >>> SphericalWaveletTransform.init(sht).filters.shape
            (3, 5)
            >>> # the squared windows partition unity, ∑ⱼ hⱼ(l)² = 1
            >>> filters = SphericalWaveletTransform.init(sht).filters
            >>> bool(jnp.allclose((filters**2).sum(0), 1.0))
            True
            >>> SphericalWaveletTransform.init(sht, n_scales=2).n_scales
            2
        """
        if n_scales is not None:
            n_scales = _check_degree(n_scales, "n_scales", minimum=1)
        filters = _partition_filters(sht.l_max, n_scales)
        degree_index = jnp.asarray(sht.degrees, dtype=jnp.int32)
        return cls(
            sht=sht,
            filters=jnp.asarray(filters),
            degree_index=degree_index,
            n_scales=filters.shape[0],
        )

    def _windows(self, dtype: jnp.dtype) -> Float[Array, "scale feature"]:
        """hⱼ(ℓ) at each harmonic coefficient in ``dtype``, the gradient stopped."""
        constant = jax.lax.stop_gradient(self.filters)
        filters = constant.astype(dtype)
        return einx.get_at(
            "scale [degree], feature -> scale feature", filters, self.degree_index
        )

    def forward(
        self, field: Float[Array, "channel lat lon"]
    ) -> Float[Array, "scale channel lat lon"]:
        """Analysis, bⱼ = SHT⁻¹(hⱼ · SHT(y)), one band-pass map per scale.

        Args:
            field: The values on the (n_lat, n_lon) grid, one field per channel.

        Returns:
            The band-pass maps, (n_scales, channel, n_lat, n_lon).

        Examples:
            >>> import jax.numpy as jnp
            >>> from functax.transform import (
            ...     SphericalHarmonicTransform,
            ...     SphericalWaveletTransform,
            ... )
            >>> sht = SphericalHarmonicTransform.init(5, 9, 4)
            >>> swt = SphericalWaveletTransform.init(sht)
            >>> # a constant is degree 0, which only the coarsest scale holds
            >>> bands = swt.forward(jnp.ones((1, 5, 9)))
            >>> bool(jnp.allclose(bands[0], 1.0)), bool(jnp.allclose(bands[1:], 0.0))
            (True, True)
        """
        # c = SHT(y)
        coeffs = self.sht.forward(field)
        windows = self._windows(coeffs.dtype)
        # hⱼ(ℓ) c_ℓm for each scale
        windowed = einx.multiply(
            "scale feature, channel feature -> scale channel feature",
            windows,
            coeffs,
        )
        # bⱼ = SHT⁻¹(hⱼ · c)
        synthesis = jax.vmap(self.sht.inverse)
        return synthesis(windowed)

    def inverse(
        self, scales: Float[Array, "scale channel lat lon"]
    ) -> Float[Array, "channel lat lon"]:
        """Synthesis, y = SHT⁻¹(∑ⱼ hⱼ · SHT(bⱼ)), from the band-pass maps.

        Args:
            scales: The band-pass maps, (n_scales, channel, n_lat, n_lon).

        Returns:
            The field on the (n_lat, n_lon) grid.

        Examples:
            >>> import jax.numpy as jnp
            >>> from functax.transform import (
            ...     SphericalHarmonicTransform,
            ...     SphericalWaveletTransform,
            ... )
            >>> sht = SphericalHarmonicTransform.init(5, 9, 4)
            >>> swt = SphericalWaveletTransform.init(sht)
            >>> swt.inverse(jnp.zeros((3, 2, 5, 9))).shape
            (2, 5, 9)
            >>> # synthesis after analysis returns a constant field
            >>> field = jnp.ones((1, 5, 9))
            >>> bool(jnp.allclose(swt.inverse(swt.forward(field)), field))
            True
        """
        analysis = jax.vmap(self.sht.forward)
        # SHT(bⱼ)
        coeffs = analysis(scales)
        windows = self._windows(coeffs.dtype)
        # ∑ⱼ hⱼ(ℓ) SHT(bⱼ)_ℓm
        combined = einx.dot(
            "scale feature, scale channel feature -> channel feature",
            windows,
            coeffs,
        )
        # y = SHT⁻¹(∑ⱼ hⱼ · SHT(bⱼ))
        return self.sht.inverse(combined)
