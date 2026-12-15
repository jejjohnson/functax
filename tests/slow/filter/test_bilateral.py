"""Tests for `functax.filter.bilateral_filter`. The slow tier: JAX input against
the NumPy path, ``jit`` and ``vmap``, and gradients.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_matches_oracle, assert_traces

from functax.filter import bilateral_filter


pytestmark = pytest.mark.slow


def _field(shape: tuple[int, ...], seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


def test_jax_input_matches_numpy_input() -> None:
    x, guide = _field((6, 7)), _field((2, 6, 7), 1)
    mask = _field((6, 7), 2) > -0.5
    kwargs = {"sigma_space": 1.0, "sigma_range": 0.7, "boundary": ("wrap", "mirror")}
    expected = bilateral_filter(x, guide=guide, mask=mask, **kwargs)
    actual = bilateral_filter(
        jnp.asarray(x), guide=jnp.asarray(guide), mask=jnp.asarray(mask), **kwargs
    )
    assert isinstance(actual, jax.Array)
    assert_matches_oracle(actual, expected, rtol=1e-12, atol=1e-12)


def test_jit_and_vmap_agree_with_a_loop() -> None:
    x = jnp.asarray(_field((3, 6, 7)))
    assert_traces(lambda v: bilateral_filter(v, sigma_space=1.0, sigma_range=0.5), x)


def test_gradient_matches_finite_differences() -> None:
    x = jnp.asarray(_field((7,)))
    assert_grad_matches_fd(
        lambda v: bilateral_filter(v, sigma_space=1.0, sigma_range=0.8), x
    )


def test_gradient_with_a_mask_and_a_guide_matches_finite_differences() -> None:
    x = jnp.asarray(_field((7,)))
    guide = jnp.asarray(_field((7,), 1))
    mask = jnp.asarray([True, True, False, True, True, True, True])
    assert_grad_matches_fd(
        lambda v: bilateral_filter(
            v, sigma_space=1.0, sigma_range=0.8, guide=guide, mask=mask
        ),
        x,
    )
