"""The spherical-harmonic transform: dense analysis and synthesis on a lat/lon grid.

A matrix transform built from `real_spherical_harmonics` and a Gauss–Legendre
latitude rule, differentiable and with no external SHT package. On the grid
nodes r̂_q ∈ S² with weights w_q, q = 1, …, Q (Q = n_lat n_lon), analysis maps
the grid values y_q to the coefficients c_ℓm = ∑_q w_q y_q Y_ℓm(r̂_q), and
synthesis evaluates f(r̂) = ∑_{ℓ=0}^{ℓ_max} ∑_{m=−ℓ}^{ℓ} c_ℓm Y_ℓm(r̂); on a
grid with n_lat > ℓ_max and n_lon > 2ℓ_max, analysis after synthesis is exact
for band-limited fields. Moved from geonnax ``layers/_spherical_transform``
at ``be5537d``, apart from the spectral layers, which stay in geonnax.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from functax._src.basis._legendre import _check_degree
from functax._src.basis._spherical_harmonics import (
    harmonic_degrees,
    real_spherical_harmonics,
)
from functax._src.quad._rules import gauss_legendre
from functax.exceptions import ValidationError


__all__ = ["SphericalHarmonicTransform"]


def _sht_grid(
    n_lat: int, n_lon: int
) -> tuple[Float[np.ndarray, "node 3"], Float[np.ndarray, " node"]]:
    """The transform's grid: unit vectors and quadrature weights, latitude-major.

    The sines of the latitudes φ are the Gauss–Legendre nodes (ascending, south
    to north) and the longitudes are λ_j = 2πj/n_lon for j = 0, …, n_lon − 1,
    geonnax's layout.
    `gauss_legendre_grid` starts its longitudes at −π instead, which would roll
    every field by half a turn, so the transform keeps its own longitudes.
    """
    z, latitude_weights = gauss_legendre(n_lat)
    # cos φ = √(1 − sin² φ), clipped against round-off
    cos_squared = np.clip(1.0 - z**2, 0.0, None)
    cos_latitude = np.sqrt(cos_squared)
    # λ_j = 2πj / n_lon
    longitude = 2.0 * np.pi * np.arange(n_lon) / n_lon
    # --- unit vectors r̂ = (cos φ cos λ, cos φ sin λ, sin φ), latitude-major ---
    x = einx.multiply("lat, lon -> lat lon", cos_latitude, np.cos(longitude))
    y = einx.multiply("lat, lon -> lat lon", cos_latitude, np.sin(longitude))
    sin_latitude = einx.id("lat -> lat lon", z, lon=n_lon)
    xyz = einx.id(
        "lat lon, lat lon, lat lon -> (lat lon) (1 + 1 + 1)", x, y, sin_latitude
    )
    # --- weights w_q = w_φ · 2π/n_lon, w_φ the latitude weight ---
    longitude_weight = 2.0 * np.pi / n_lon
    cell_weights = latitude_weights * longitude_weight
    weights = einx.id("lat -> (lat lon)", cell_weights, lon=n_lon)
    return xyz, weights


class SphericalHarmonicTransform(eqx.Module):
    """Dense, differentiable spherical-harmonic analysis and synthesis on a grid.

    Built for one Gauss–Legendre (n_lat, n_lon) grid and band limit ℓ_max,
    with the coefficients in the layout of `real_spherical_harmonics`
    ((ℓ_max + 1)² real coefficients, degree ℓ outermost). The tables are
    construction-time constants and pass through ``lax.stop_gradient``, so
    their gradient is zero. An optimiser with weight decay would still shrink
    them (θ ← θ − ηλθ needs no gradient): leave the transform out of what it
    trains, for example with ``geonnax.layers.trainable_filter``.

    spectraldiffx's complex coefficients a_ℓm (an FFT in longitude, then
    orthonormal P̃_ℓ^{|m|} in latitude, rows north to south) hold the same
    information on the same grid: c_ℓ0 = √(2π)/n_lon Re a_ℓ0, and for m > 0,
    c_ℓm = 2√π/n_lon Re a_ℓm and c_{ℓ,−m} = −2√π/n_lon Im a_ℓm.

    Attributes:
        synth: The synthesis matrix, from coefficients to grid values.
        analy: The analysis matrix, from grid values to coefficients.
        degrees: The degree ℓ of each coefficient.
        n_lat: The number of Gauss–Legendre latitudes.
        n_lon: The number of equispaced longitudes.
        l_max: ℓ_max, the band limit.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from functax.transform import SphericalHarmonicTransform
        >>> sht = SphericalHarmonicTransform.init(n_lat=12, n_lon=24, l_max=8)
        >>> sht.forward(jnp.ones((2, 12, 24))).shape
        (2, 81)
        >>> coefficients = jr.normal(jr.key(0), (2, 81))
        >>> bool(
        ...     jnp.allclose(
        ...         sht.forward(sht.inverse(coefficients)), coefficients, atol=1e-12
        ...     )
        ... )
        True
    """

    synth: Float[Array, "node feature"]
    analy: Float[Array, "feature node"]
    degrees: tuple[int, ...] = eqx.field(static=True)
    n_lat: int = eqx.field(static=True)
    n_lon: int = eqx.field(static=True)
    l_max: int = eqx.field(static=True)

    @classmethod
    def init(cls, n_lat: int, n_lon: int, l_max: int) -> SphericalHarmonicTransform:
        """The transform matrices for a Gauss–Legendre lat/lon grid.

        The grid must resolve the band limit, or analysis and synthesis are
        not inverse on ℓ_max (high modes alias silently): Gauss–Legendre needs
        n_lat > ℓ_max (it is exact to degree 2 n_lat − 1), and equispaced
        longitudes need n_lon > 2ℓ_max to hold every order m.

        Algorithm:
            1. Lay out the Gauss–Legendre grid: unit vectors r̂_q and weights
               w_q.
            2. Tabulate the synthesis matrix Y_ℓm(r̂_q) in float64.
            3. Weight it by w_q and transpose it into the analysis matrix.

        Args:
            n_lat: The number of Gauss–Legendre latitudes, above ℓ_max.
            n_lon: The number of equispaced longitudes, above 2ℓ_max.
            l_max: ℓ_max, the band limit.

        Returns:
            The `SphericalHarmonicTransform`, its tables in the default dtype.

        Raises:
            ValidationError: If ``l_max`` is not an integer of at least 0, or
                the grid does not resolve it.

        Examples:
            >>> from functax.transform import SphericalHarmonicTransform
            >>> SphericalHarmonicTransform.init(5, 9, 4).synth.shape
            (45, 25)

            A grid too coarse for the band limit is rejected:

            >>> SphericalHarmonicTransform.init(
            ...     4, 9, 4
            ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
            Traceback (most recent call last):
            ...
            ValidationError: 'n_lat' must exceed l_max
        """
        degree = _check_degree(l_max, "l_max")
        if n_lat <= degree:
            msg = (
                "'n_lat' must exceed l_max for an exact Gauss–Legendre rule, got "
                f"n_lat={n_lat} and l_max={degree}"
            )
            raise ValidationError(msg)
        if n_lon <= 2 * degree:
            msg = (
                "'n_lon' must exceed 2 l_max to hold every order m, got "
                f"n_lon={n_lon} and l_max={degree}"
            )
            raise ValidationError(msg)
        xyz, weights = _sht_grid(n_lat, n_lon)
        # the tables are construction-time constants, so they are built in
        # float64 (finite and orthonormal far past float32's limits) and cast
        # to the default dtype once
        with jax.enable_x64(True):
            points = jnp.asarray(xyz, dtype=jnp.float64)
            # Y_ℓm(r̂_q)
            harmonics = real_spherical_harmonics(points, degree)
            synth = np.asarray(harmonics)
        # w_q Y_ℓm(r̂_q)
        weighted = einx.multiply("node feature, node -> node feature", synth, weights)
        analy = einx.id("node feature -> feature node", weighted)
        return cls(
            synth=jnp.asarray(synth),
            analy=jnp.asarray(analy),
            degrees=harmonic_degrees(degree),
            n_lat=n_lat,
            n_lon=n_lon,
            l_max=degree,
        )

    def forward(
        self, field: Float[Array, "channel lat lon"]
    ) -> Float[Array, "channel feature"]:
        """Analysis, c_ℓm = ∑_q w_q y_q Y_ℓm(r̂_q), for each channel.

        Args:
            field: The values y_q on the (n_lat, n_lon) grid, one field per
                channel.

        Returns:
            The (ℓ_max + 1)² coefficients of each channel.

        Examples:
            >>> import math
            >>> import jax.numpy as jnp
            >>> from functax.transform import SphericalHarmonicTransform
            >>> sht = SphericalHarmonicTransform.init(4, 8, 2)
            >>> # a constant 1 has c₀₀ = √(4π) and nothing else
            >>> coefficients = sht.forward(jnp.ones((1, 4, 8)))
            >>> bool(jnp.allclose(coefficients[0, 0], math.sqrt(4 * math.pi)))
            True
            >>> sht.forward(jnp.zeros((3, 4, 8))).shape
            (3, 9)
        """
        flat = einx.id("channel lat lon -> channel (lat lon)", field)
        analysis = jax.lax.stop_gradient(self.analy)
        # c_ℓm = ∑_q w_q y_q Y_ℓm(r̂_q)
        coeffs = einx.dot(
            "channel node, feature node -> channel feature", flat, analysis
        )
        return coeffs

    def inverse(
        self, coeffs: Float[Array, "channel feature"]
    ) -> Float[Array, "channel lat lon"]:
        """Synthesis, f(r̂_q) = ∑_{ℓ,m} c_ℓm Y_ℓm(r̂_q), for each channel.

        The sum runs over ℓ = 0, …, ℓ_max and m = −ℓ, …, ℓ, at the grid nodes
        r̂_q.

        Args:
            coeffs: The (ℓ_max + 1)² coefficients of each channel.

        Returns:
            The values on the (n_lat, n_lon) grid.

        Examples:
            >>> import jax.numpy as jnp
            >>> from functax.transform import SphericalHarmonicTransform
            >>> sht = SphericalHarmonicTransform.init(4, 8, 2)
            >>> sht.inverse(jnp.zeros((3, 9))).shape
            (3, 4, 8)
            >>> # c₀₀ = √(4π) synthesises the constant 1
            >>> import math
            >>> constant = jnp.zeros((1, 9)).at[0, 0].set(math.sqrt(4 * math.pi))
            >>> bool(jnp.allclose(sht.inverse(constant), 1.0))
            True
        """
        synthesis = jax.lax.stop_gradient(self.synth)
        # f(r̂_q) = ∑_{ℓ,m} c_ℓm Y_ℓm(r̂_q)
        flat = einx.dot(
            "channel feature, node feature -> channel node", coeffs, synthesis
        )
        return einx.id(
            "channel (lat lon) -> channel lat lon", flat, lat=self.n_lat, lon=self.n_lon
        )
