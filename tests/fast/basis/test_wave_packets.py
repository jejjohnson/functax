"""Tests for the wave packets of `functax.basis.local`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from _harness import assert_matches_oracle

from functax.basis.local import raised_cosine, wave_packets


def test_raised_cosine_is_the_hann_window_and_zero_outside():
    r = np.linspace(-1.5, 1.5, 31)
    # the Hann window, ½(1 + cos πr)
    expected = np.where(np.abs(r) < 1, 0.5 * (1 + np.cos(np.pi * r)), 0.0)
    assert_matches_oracle(
        raised_cosine(jnp.asarray(r)), expected, rtol=1e-12, atol=1e-15
    )


def test_wave_packets_match_the_formula():
    rng = np.random.default_rng(0)
    x = rng.uniform(-2, 2, (7, 2))
    centers = rng.uniform(-1, 1, (3, 2))
    half_widths = np.array([0.5, 1.5, 3.0])
    wavevectors = rng.normal(size=(3, 2))
    phases = np.array([0.0, 0.5 * np.pi, 1.0])

    expected = np.empty((7, 3))
    for n in range(7):
        for a in range(3):
            offset = x[n] - centers[a]
            scaled = offset / half_widths[a]
            hann = np.where(np.abs(scaled) < 1, 0.5 * (1 + np.cos(np.pi * scaled)), 0)
            wave = np.cos(wavevectors[a] @ offset - phases[a])
            expected[n, a] = wave * hann.prod()

    packets = wave_packets(
        jnp.asarray(x),
        jnp.asarray(centers),
        jnp.asarray(half_widths),
        jnp.asarray(wavevectors),
        phases=jnp.asarray(phases),
    )
    assert np.any(expected == 0) and np.any(expected != 0)
    assert_matches_oracle(packets, expected, rtol=1e-12, atol=1e-14)


def test_wave_packets_keep_float32():
    ones = jnp.ones((1, 2), dtype=jnp.float32)
    packets = wave_packets(ones, ones, ones[0, :1], ones, phases=ones[0, :1])
    assert packets.dtype == jnp.float32


def test_slope_of_the_taper_inside_on_the_edge_and_outside():
    slope = jax.vmap(jax.grad(raised_cosine))(jnp.array([0.5, 1.0, 1.5]))
    # −½π sin(πr) for |r| < 1, and zero elsewhere
    np.testing.assert_allclose(slope, [-0.5 * np.pi, 0.0, 0.0], atol=1e-12)
