"""Tests for the sliding-window filters in `functax.filter`. The slow tier: JAX
input against the NumPy path, ``jit``, ``vmap``, chunking with ``lax.map`` and
gradients.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_matches_oracle, assert_traces

from functax.filter import BOUNDARIES, median_filter, percentile_filter, window_map


pytestmark = pytest.mark.slow


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_jax_input_matches_numpy_input(boundary: str) -> None:
    x = _field((6, 7))
    expected = median_filter(x, 3, boundary=boundary)
    actual = median_filter(jnp.asarray(x), 3, boundary=boundary)
    assert isinstance(actual, jax.Array)
    np.testing.assert_array_equal(actual, expected)


def test_jit_and_vmap_agree_with_a_loop() -> None:
    x = jnp.asarray(_field((3, 6, 7)))
    assert_traces(lambda v: percentile_filter(v, 30.0, (3, 5), boundary="wrap"), x)


@pytest.mark.parametrize("chunk", [1, 3, 4])
def test_chunking_with_lax_map_matches(chunk: int) -> None:
    x = jnp.asarray(_field((10, 7)))
    expected = median_filter(x, 3, axes=(1, 0))
    actual = jax.jit(lambda v: median_filter(v, 3, axes=(1, 0), chunk=chunk))(x)
    np.testing.assert_array_equal(actual, expected)


def test_masked_median_under_jit_matches_numpy() -> None:
    x = _field((8, 8))
    mask = _field((8, 8), 3) > 0.0
    expected = median_filter(x, 3, mask=mask)
    actual = jax.jit(lambda v, m: median_filter(v, 3, mask=m))(
        jnp.asarray(x), jnp.asarray(mask)
    )
    assert_matches_oracle(actual, expected, rtol=1e-14, where=~np.isnan(expected))
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))


def test_gradient_of_a_smooth_reduction_matches_finite_differences() -> None:
    x = jnp.asarray(_field((7,)))
    assert_grad_matches_fd(
        lambda v: window_map(lambda w: jnp.mean(w**2, axis=-1), v, 3), x
    )
