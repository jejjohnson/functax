"""Tests for `functax.filter.band_pass`. The slow tier: JAX input against the
NumPy path, ``jit`` and ``vmap``, and gradients.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_matches_oracle, assert_traces

from functax.filter import band_pass


pytestmark = pytest.mark.slow


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


def test_jax_input_matches_numpy_input() -> None:
    x = _field((3, 10, 12))
    x[0, 2, 3] = np.nan
    mask = _field(x.shape, 1) > -1.0
    expected = band_pass(x, (1.0, 2.0), 0.05, 0.3, axes=(1, 2), mask=mask)
    actual = band_pass(
        jnp.asarray(x), (1.0, 2.0), 0.05, 0.3, axes=(1, 2), mask=jnp.asarray(mask)
    )
    assert isinstance(actual, jax.Array)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_jit_and_vmap_agree_with_a_loop() -> None:
    x = jnp.asarray(_field((3, 8, 10)))
    assert_traces(lambda v: band_pass(v, 1.0, 0.1, 0.35), x)


def test_gradient_matches_finite_differences() -> None:
    x = jnp.asarray(_field((12,)))
    assert_grad_matches_fd(lambda v: band_pass(v, 1.0, 0.1, 0.3), x)
