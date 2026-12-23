"""Proofs about derivatives of fields and about filters on a grid.

The fields are polynomials with any coefficients, at any point; the filters have
3 taps and run over 4 cells.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import noether

from functax.diffops import (
    curl2d,
    divergence,
    gradient,
    laplace_beltrami,
    laplacian,
    surface_grad,
)
from functax.filter import Correlation, correlate1d
from functax.geometry import Axis, RectilinearGrid

from ._scalars import claim


COEFFICIENTS = {"c": (4,), "x": (2,)}


def _cubic(c: Any) -> Any:
    """ψ(x, y) = c₀ x³ + c₁ x² y + c₂ x y² + c₃ y³."""
    return lambda x: (
        c[0] * x[0] ** 3
        + c[1] * x[0] ** 2 * x[1]
        + c[2] * x[0] * x[1] ** 2
        + c[3] * x[1] ** 3
    )


def _flow(c: Any) -> Any:
    """The velocity (−∂ψ/∂y, ∂ψ/∂x) of the streamfunction ψ."""
    slope = gradient(_cubic(c))
    return lambda x: jnp.stack([-slope(x)[1], slope(x)[0]])


@claim(shapes=COEFFICIENTS)
def flow_of_a_streamfunction_does_not_diverge(c: Any, x: Any) -> Any:
    """∇ · (−∂ψ/∂y, ∂ψ/∂x) = 0."""
    return divergence(_flow(c))(x)


@claim(shapes=COEFFICIENTS)
def vorticity_is_the_laplacian_of_the_streamfunction(c: Any, x: Any) -> Any:
    """curl u = ∇²ψ, from two different ways to differentiate."""
    return curl2d(_flow(c))(x) - laplacian(_cubic(c))(x)


@claim(shapes=COEFFICIENTS)
def gradient_does_not_rotate(c: Any, x: Any) -> Any:
    """curl ∇φ = 0."""
    return curl2d(gradient(_cubic(c)))(x)


@claim("c", "x", false=True)
def gradient_does_not_diverge(c: Any, x: Any) -> Any:
    """∇ · ∇φ is the Laplacian, not 0."""
    return divergence(gradient(lambda p: c * p[0] ** 3))(jnp.stack([x, x]))


@claim("x", "y", "z", shapes={"a": (3,)}, given=(lambda z: noether.gt(z, 0.0),))
def surface_gradient_is_tangent(x: Any, y: Any, z: Any, a: Any) -> Any:
    """n · ∇_S f = 0 for f = a · n, at any point of the upper half."""
    point = jnp.stack([x, y, z])
    return surface_grad(lambda n: a @ n)(point) @ point


@claim("x", "y", "z", shapes={"a": (3,)}, given=(lambda z: noether.gt(z, 0.0),))
def linear_field_is_a_first_harmonic(x: Any, y: Any, z: Any, a: Any) -> Any:
    """∇²_S (a · n) = −2 a · n: degree 1 has the eigenvalue −ℓ(ℓ + 1)."""
    point = jnp.stack([x, y, z])
    length = jnp.sqrt(jnp.sum(point**2))
    return laplace_beltrami(lambda n: a @ n)(point) * length + 2.0 * (a @ point)


CELLS = RectilinearGrid((Axis(jnp.arange(4.0)),))
SMOOTH = jnp.array([0.25, 0.5, 0.25])
SKEWED = jnp.array([0.5, 0.25, 0.125])

REFLECTED = Correlation(SMOOTH, boundary="reflect").plan(CELLS)
SKEW = Correlation(SKEWED, boundary="nearest").plan(CELLS)
GAPPY = Correlation(SMOOTH).plan(CELLS, mask=jnp.array([True, True, False, True]))


@claim(shapes={"field": (4,), "residual": (4,)})
def filter_adjoint_is_the_transpose(field: Any, residual: Any) -> Any:
    """⟨B x, r⟩ = ⟨x, Bᵀ r⟩ for uneven taps that repeat the end cells."""
    return SKEW.operator().mv(field) @ residual - field @ SKEW.adjoint(residual)


@claim(shapes={"field": (4,), "residual": (4,)})
def masked_filter_adjoint_is_the_transpose(field: Any, residual: Any) -> Any:
    """The same for smoothing around a gap."""
    return GAPPY.operator().mv(field) @ residual - field @ GAPPY.adjoint(residual)


@claim("a", "b", false=True)
def uneven_filter_is_its_own_adjoint(a: Any, b: Any) -> Any:
    """Only even taps with reflected ends make B symmetric."""
    x, y = jnp.stack([a, a, 0.0 * a, a]), jnp.stack([0.0 * b, b, b, b])
    return SKEW.operator().mv(x) @ y - SKEW.operator().mv(y) @ x


@claim(shapes={"field": (4,), "other": (4,)})
def reflected_filter_is_symmetric(field: Any, other: Any) -> Any:
    """⟨B x, y⟩ = ⟨x, B y⟩, which the plan relies on to skip the transpose."""
    apply = REFLECTED.operator().mv
    return apply(field) @ other - field @ apply(other)


@claim(shapes={"field": (4,)})
def reflected_filter_keeps_the_total(field: Any) -> Any:
    """Smoothing with reflected ends moves the tracer and loses none."""
    return jnp.sum(REFLECTED.operator().mv(field)) - jnp.sum(field)


@claim("a", "b", false=True)
def masked_filter_keeps_the_total(a: Any, b: Any) -> Any:
    """Smoothing around a gap does not."""
    field = jnp.stack([a, b, 0.0 * a, a])
    return jnp.sum(GAPPY.operator().mv(field)) - jnp.sum(field)


@claim("value", shapes={"u": (4,)})
def masked_filter_keeps_a_constant(value: Any, u: Any) -> Any:
    """Around a gap the weights are renormalised, so a constant stays."""
    return u @ (GAPPY.operator().mv(jnp.full(4, value)) - value)


@claim(shapes={"taps": (3,), "field": (4,)})
def correlation_reads_the_taps_in_order(taps: Any, field: Any) -> Any:
    """In the interior (w ⋆ x)₁ = w₀ x₀ + w₁ x₁ + w₂ x₂, without a flip."""
    return correlate1d(field, taps)[1] - taps @ field[:3]
