"""The slow tier of the wave packets: gradients and transform invariance."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
from _harness import assert_grad_matches_fd, assert_traces

from functax.basis.local import wave_packets


KEY = jr.key(0)
CENTERS = jnp.array([[0.0, 0.0], [0.5, -0.5]])
HALF_WIDTHS = jnp.array([1.5, 2.0])
WAVEVECTORS = jnp.array([[3.0, 0.0], [1.0, 2.0]])


def test_gradients_in_the_points_and_the_wavevectors():
    x = jr.uniform(KEY, (3, 2), minval=-1.0)
    assert_grad_matches_fd(
        lambda points: wave_packets(points, CENTERS, HALF_WIDTHS, WAVEVECTORS), x
    )
    assert_grad_matches_fd(
        lambda waves: wave_packets(x, CENTERS, HALF_WIDTHS, waves), WAVEVECTORS
    )


def test_transforms_agree_with_a_loop():
    batches = jr.uniform(KEY, (3, 4, 2), minval=-1.0)
    assert_traces(
        lambda points: wave_packets(points, CENTERS, HALF_WIDTHS, WAVEVECTORS), batches
    )
