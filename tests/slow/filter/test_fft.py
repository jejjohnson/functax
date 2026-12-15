"""Tests for `functax.filter.fft_filter`. The slow tier: JAX input against the
NumPy path, ``jit`` and ``vmap``, and gradients.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_matches_oracle, assert_traces

from functax.filter import BOUNDARIES, fft_filter


pytestmark = pytest.mark.slow


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_jax_input_matches_numpy_input(boundary: str) -> None:
    x, kernel = _field((7, 9)), _field((3, 5), 1)
    expected = fft_filter(x, kernel, boundary=boundary)
    actual = fft_filter(jnp.asarray(x), jnp.asarray(kernel), boundary=boundary)
    assert isinstance(actual, jax.Array)
    assert_matches_oracle(actual, expected, rtol=1e-10, atol=1e-10)


def test_jit_and_vmap_agree_with_a_loop() -> None:
    kernel = jnp.asarray(_field((5, 5), 1))
    x = jnp.asarray(_field((3, 8, 10)))
    assert_traces(
        lambda v: fft_filter(v, kernel, boundary=("reflect", "wrap")), x, rtol=1e-10
    )


def test_gradient_matches_finite_differences() -> None:
    kernel = jnp.asarray(_field((3,), 1))
    x = jnp.asarray(_field((9,)))
    assert_grad_matches_fd(lambda v: fft_filter(v, kernel, boundary="nearest"), x)
