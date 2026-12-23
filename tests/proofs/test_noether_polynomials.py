"""Proofs about polynomial series, radial kernels and random features.

The series have 4 or 5 coefficients, and the features 1 frequency in 2 dimensions.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from functax.basis.features import rff_forward
from functax.basis.local import wendland_c2, wendland_c4
from functax.basis.polynomial import legendre_polynomials, legendre_series
from functax.interp import Polyharmonic, clenshaw

from ._scalars import claim


@claim("x", shapes={"c": (5,)})
def clenshaw_sums_the_chebyshev_series(x: Any, c: Any) -> Any:
    """The recurrence gives ∑ₖ cₖ Tₖ(x), with T₂ = 2x² − 1 and so on."""
    terms = [1.0, x, 2 * x**2 - 1, 4 * x**3 - 3 * x, 8 * x**4 - 8 * x**2 + 1]
    return clenshaw(x, c) - sum(c[k] * term for k, term in enumerate(terms))


@claim(shapes={"c": (5,)})
def chebyshev_coefficients_add_at_the_end(c: Any) -> Any:
    """At the end of an interval every Tₖ is 1."""
    return clenshaw(jnp.asarray(3.0), c, interval=(1.0, 3.0)) - jnp.sum(c)


@claim("angle", shapes={"c": (4,)})
def chebyshev_series_is_a_cosine_series(angle: Any, c: Any) -> Any:
    """At x = cos θ the series is ∑ₖ cₖ cos kθ."""
    waves = sum(c[k] * jnp.cos(k * angle) for k in range(1, 4))
    return clenshaw(jnp.cos(angle), c) - c[0] - waves


@claim("t")
def legendre_recurrence_gives_the_closed_forms(t: Any) -> Any:
    """P₂ = (3t² − 1)/2 and P₃ = (5t³ − 3t)/2, both from the recurrence."""
    values = legendre_polynomials(t, 3)
    second = 2.0 * values[2] - (3.0 * t**2 - 1.0)
    third = 2.0 * values[3] - (5.0 * t**3 - 3.0 * t)
    return second**2 + third**2


@claim("t", shapes={"c": (4,)}, within={"t": (-1.0, 1.0)})
def legendre_series_sums_the_polynomials(t: Any, c: Any) -> Any:
    """The series and the table of polynomials agree on [−1, 1]."""
    return legendre_series(t, c) - legendre_polynomials(t, 3) @ c


@claim("t", positive=("t",), false=True)
def legendre_series_extrapolates(t: Any) -> Any:
    """Past 1 the series is held, where the polynomial goes on."""
    c = jnp.array([0.0, 1.0])
    return legendre_series(1.0 + t, c) - legendre_polynomials(1.0 + t, 1) @ c


@claim("r", within={"r": (0.0, 1.0)}, never_positive=True)
def wendland_c2_is_at_most_one(r: Any) -> Any:
    """ψ(r) never passes ψ(0) = 1, as a correlation must not."""
    return wendland_c2(r) - 1.0


@claim("r", within={"r": (0.0, 1.0)}, never_positive=True)
def wendland_c4_is_at_most_one(r: Any) -> Any:
    """The same for the smoother one."""
    return wendland_c4(r) - 1.0


@claim("s", positive=("s",))
def wendland_vanishes_past_its_support(s: Any) -> Any:
    """ψ(r) = 0 from r = 1 on, so distant cells do not correlate."""
    return wendland_c2(1.0 + s) + wendland_c4(1.0 + s)


@claim("s", "r", positive=("s", "r"))
def thin_plate_needs_no_length_scale(s: Any, r: Any) -> Any:
    """φ(s r) = s² φ(r) + s² r² log s, and the tail absorbs the last term."""
    plate = Polyharmonic(2)
    scaled = s**2 * plate.profile(r) + (s * r) ** 2 * jnp.log(s)
    return plate.profile(s * r) - scaled


@claim("s", "r", positive=("s", "r"), false=True)
def thin_plate_is_homogeneous(s: Any, r: Any) -> Any:
    """Without that term it does not hold."""
    plate = Polyharmonic(2)
    return plate.profile(s * r) - s**2 * plate.profile(r)


@claim("scale", shapes={"w": (2, 1), "x": (2,), "y": (2,)}, positive=("scale",))
def random_features_see_only_the_distance(scale: Any, w: Any, x: Any, y: Any) -> Any:
    """φ(x) · φ(y) = cos(wᵀ(x − y)/ℓ): the kernel is stationary."""
    product = rff_forward(w, scale, 1, x) @ rff_forward(w, scale, 1, y)
    return product - jnp.cos(((x - y) @ w)[0] / scale)
