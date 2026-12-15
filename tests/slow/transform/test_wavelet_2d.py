"""Tests for `functax.transform.cwt_2d`. The slow tier: JAX input against the
NumPy path, ``jit`` and ``vmap``, and gradients.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_matches_oracle, assert_traces

from functax.transform import cwt_2d, wavelet_cross_spectrum_2d


pytestmark = pytest.mark.slow


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


SCALES = np.array([2.0, 4.0])


def test_jax_input_matches_numpy_input() -> None:
    a, b = _field((2, 8, 10)), _field((2, 8, 10), 1)
    expected = wavelet_cross_spectrum_2d(a, b, (0.5, 1.0), SCALES, 4)
    actual = wavelet_cross_spectrum_2d(
        jnp.asarray(a), jnp.asarray(b), (0.5, 1.0), SCALES, 4
    )
    assert isinstance(actual, jax.Array)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_jit_and_vmap_agree_with_a_loop() -> None:
    x = jnp.asarray(_field((3, 8, 8)))
    assert_traces(lambda v: cwt_2d(v, 1.0, SCALES, 3), x)


def test_gradient_matches_finite_differences() -> None:
    x = jnp.asarray(_field((5, 6)))
    assert_grad_matches_fd(lambda v: jnp.abs(cwt_2d(v, 1.0, [2.0], 2)) ** 2, x)
