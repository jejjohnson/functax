"""Tests for `functax.transform` 1-D continuous wavelet transform. The slow tier:
JAX input against the NumPy path, ``jit`` and ``vmap``, and gradients.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_matches_oracle, assert_traces

from functax.transform import Mother, cwt, icwt, wavelet_scales


pytestmark = pytest.mark.slow


SCALES = wavelet_scales(1.0, 32, dj=0.5)


def _series(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


def test_jax_input_matches_numpy_input() -> None:
    x = _series((2, 32))
    for mother in (Mother("morlet"), Mother("paul"), Mother("dog")):
        expected = cwt(x, 1.0, SCALES, mother)
        actual = cwt(jnp.asarray(x), 1.0, SCALES, mother)
        assert isinstance(actual, jax.Array)
        assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)
    w = cwt(x, 1.0, SCALES)
    assert_matches_oracle(
        icwt(jnp.asarray(w), 1.0, SCALES), icwt(w, 1.0, SCALES), rtol=1e-12, atol=1e-12
    )


def test_jit_and_vmap_agree_with_a_loop() -> None:
    x = jnp.asarray(_series((3, 32)))
    assert_traces(lambda v: icwt(cwt(v, 1.0, SCALES), 1.0, SCALES), x)


def test_gradient_matches_finite_differences() -> None:
    x = jnp.asarray(_series((16,)))
    scales = np.array([2.0, 4.0])
    assert_grad_matches_fd(lambda v: jnp.abs(cwt(v, 1.0, scales)) ** 2, x)
