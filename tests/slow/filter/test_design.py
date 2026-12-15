"""Tests for `functax.filter.fir_filtfilt` and `sos_filtfilt`. The slow tier: JAX
input against the NumPy path, ``jit`` and ``vmap``, and gradients.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_matches_oracle, assert_traces

from functax.filter import butterworth_sos, fir_filtfilt, fir_taps, sos_filtfilt


pytestmark = pytest.mark.slow


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


TAPS = fir_taps(0.3, 7)
SOS = butterworth_sos(0.25, 3)


def test_jax_input_matches_numpy_input() -> None:
    x = _field((40, 3))
    for apply in (
        lambda v: fir_filtfilt(v, TAPS, axis=0),
        lambda v: sos_filtfilt(v, SOS, axis=0),
    ):
        actual = apply(jnp.asarray(x))
        assert isinstance(actual, jax.Array)
        assert_matches_oracle(actual, apply(x), rtol=1e-12, atol=1e-12)


def test_jit_and_vmap_agree_with_a_loop() -> None:
    x = jnp.asarray(_field((3, 40)))
    assert_traces(lambda v: fir_filtfilt(v, TAPS), x)
    assert_traces(lambda v: sos_filtfilt(v, SOS), x)


def test_gradient_matches_finite_differences() -> None:
    x = jnp.asarray(_field((30,)))
    assert_grad_matches_fd(lambda v: fir_filtfilt(v, TAPS), x)
    assert_grad_matches_fd(lambda v: sos_filtfilt(v, SOS), x)
