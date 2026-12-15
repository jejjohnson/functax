"""Tests for the separable filters in `functax.filter`. The slow tier: JAX input
against the NumPy path, ``jit`` and ``vmap``, gradients and the adjoint identity.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_matches_oracle, assert_traces

from functax.filter import (
    BOUNDARIES,
    box_filter,
    correlate1d,
    gaussian_filter,
    local_moments,
)


pytestmark = pytest.mark.slow


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_jax_input_matches_numpy_input(boundary: str) -> None:
    x = _field((6, 7, 5))
    expected = gaussian_filter(x, (1.0, 0.7, 1.5), boundary=boundary, cval=0.3)
    actual = gaussian_filter(
        jnp.asarray(x), (1.0, 0.7, 1.5), boundary=boundary, cval=0.3
    )
    assert isinstance(actual, jax.Array)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_jit_and_vmap_agree_with_a_loop() -> None:
    x = jnp.asarray(_field((3, 8, 9)))
    assert_traces(lambda v: gaussian_filter(v, 1.2, boundary=("reflect", "wrap")), x)


def test_masked_filter_traces() -> None:
    x = jnp.asarray(_field((3, 10)))
    mask = jnp.asarray(_field((3, 10), 4) > 0.0)
    assert_traces(lambda v, m: box_filter(v, 3, mask=m), x, mask)


def test_traced_and_eager_masked_paths_agree() -> None:
    x = jnp.asarray(_field((12,)))
    eager = gaussian_filter(x, 1.0)
    traced = jax.jit(lambda v: gaussian_filter(v, 1.0))(x)
    assert_matches_oracle(traced, eager, rtol=1e-12, atol=1e-12)


def test_nan_under_jit_is_skipped() -> None:
    x = jnp.asarray(_field((9,))).at[4].set(jnp.nan)
    y = jax.jit(lambda v: box_filter(v, 3))(x)
    assert bool(jnp.isfinite(y).all())


def test_gradient_matches_finite_differences() -> None:
    x = jnp.asarray(_field((7,)))
    mask = jnp.asarray([True, True, False, True, True, True, True])
    assert_grad_matches_fd(lambda v: gaussian_filter(v, 1.0, mask=mask), x)


def test_local_moments_gradient_matches_finite_differences() -> None:
    x = jnp.asarray(_field((6,)))
    assert_grad_matches_fd(lambda v: local_moments(v, 3)[1], x)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_the_gradient_is_the_adjoint_filter(boundary: str) -> None:
    x = jnp.asarray(_field((11,)))
    g = jnp.asarray(_field((11,), 1))
    weights = jnp.asarray(_field((5,), 2))
    grad = jax.grad(lambda v: jnp.vdot(g, correlate1d(v, weights, boundary=boundary)))(
        x
    )
    # the rows of Kᵀ are the images K eᵢ of the unit vectors, so ∇ₓ⟨g, K x⟩ = Kᵀ g
    images = jax.vmap(lambda e: correlate1d(e, weights, boundary=boundary))(jnp.eye(11))
    adjoint = images @ g
    assert_matches_oracle(grad, adjoint, rtol=1e-12, atol=1e-12)
    if boundary == "wrap":
        # a symmetric kernel on a ring is self-adjoint
        symmetric = weights + weights[::-1]
        grad = jax.grad(
            lambda v: jnp.vdot(g, correlate1d(v, symmetric, boundary="wrap"))
        )(x)
        expected = correlate1d(g, symmetric, boundary="wrap")
        assert_matches_oracle(grad, expected, rtol=1e-12, atol=1e-12)


def test_a_difference_kernel_stays_exact_away_from_a_nan() -> None:
    x = _field((15,))
    weights = np.array([-0.5, 0.0, 0.5])
    expected = correlate1d(x, weights)
    x[12] = np.nan
    for y in (
        correlate1d(x, weights),
        jax.jit(lambda v: correlate1d(v, weights))(jnp.asarray(x)),
    ):
        assert_matches_oracle(y[:10], expected[:10], rtol=1e-12, atol=1e-12)
