"""Tests for the affine raster kernels in `functax.geometry.affine`. The slow tier:
oracle sweeps, dot-product tests across policies, gradient and trace checks, each a
second or more (mostly einx compiling new shapes).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_grad_matches_fd, assert_traces

from functax.geometry import from_pixel, slice_transform, to_pixel


pytestmark = pytest.mark.slow


NORTH_UP = np.array([20.0, 0.0, 600000.0, 0.0, -20.0, 3550000.0])


def _random_transforms(count: int, seed: int) -> np.ndarray:
    """Random rotated, sheared and scaled transforms with |det A| ≥ 0.1."""
    rng = np.random.default_rng(seed)
    transforms = []
    while len(transforms) < count:
        a, b, d, e = rng.uniform(-30.0, 30.0, size=4)
        if abs(a * e - b * d) < 0.1:
            continue
        c, f = rng.uniform(-1e6, 1e6, size=2)
        transforms.append([a, b, c, d, e, f])
    return np.array(transforms)


class TestTraces:
    def test_to_pixel_under_jit_and_vmap(self) -> None:
        transforms = jnp.asarray(_random_transforms(4, seed=6))
        points = jnp.asarray(
            np.random.default_rng(7).uniform(-1e3, 1e3, size=(4, 5, 2))
        )
        assert_traces(to_pixel, transforms, points)

    def test_grad_in_the_points_and_the_transform(self) -> None:
        # rotated and sheared, with det A = −3.15, so central differences
        # with ε = 1e-6 are accurate to about 1e-10
        transform = jnp.asarray([2.0, 0.5, 10.0, -0.3, -1.5, 20.0])
        xy = jnp.asarray([[12.0, -7.0], [3.0, 4.0]])
        assert_grad_matches_fd(lambda p: to_pixel(transform, p), xy)
        assert_grad_matches_fd(lambda t: to_pixel(t, xy), transform)

    def test_from_pixel_under_jit_and_vmap(self) -> None:
        transforms = jnp.asarray(_random_transforms(4, seed=8))
        rowcol = jnp.asarray(
            np.random.default_rng(9).uniform(0.0, 100.0, size=(4, 5, 2))
        )
        assert_traces(from_pixel, transforms, rowcol)

    def test_slice_transform_traces_with_traced_offsets(self) -> None:
        transforms = jnp.asarray(_random_transforms(3, seed=25))
        offsets = jnp.array([[0.0, 1.0], [4.0, 2.0], [9.0, 5.0]])

        def chip(transform: jax.Array, offset: jax.Array) -> jax.Array:
            return slice_transform(transform, offset[0], offset[1], col_step=2)

        assert_traces(chip, transforms, offsets)

    def test_from_pixel_grad_in_the_pixels_and_the_transform(self) -> None:
        # differentiated in rowcol, then in the six coefficients of T
        transform = jnp.asarray([2.0, 0.5, 10.0, -0.3, -1.5, 20.0])
        rowcol = jnp.asarray([[1.5, -2.0], [7.0, 3.25]])
        assert_grad_matches_fd(lambda p: from_pixel(transform, p), rowcol)
        assert_grad_matches_fd(lambda t: from_pixel(t, rowcol), transform)

    def test_slice_transform_grad_in_the_transform_and_the_offsets(self) -> None:
        # differentiated in T, then in the offsets (i₀, j₀) and steps (sᵢ, sⱼ)
        transform = jnp.asarray([2.0, 0.5, 10.0, -0.3, -1.5, 20.0])
        offsets = jnp.asarray([4.0, -3.0, 2.0, 3.0])
        assert_grad_matches_fd(
            lambda t: slice_transform(t, *offsets.tolist()), transform
        )
        assert_grad_matches_fd(lambda o: slice_transform(transform, *o), offsets)

    def test_grad_matches_the_inverse_matrix(self) -> None:
        transform = jnp.asarray(NORTH_UP)
        # row = (−d·Δx + a·Δy) / det A and col = (e·Δx − b·Δy) / det A; for
        # north-up (a = 20, e = −20, det A = −400) ∂(row, col)/∂(x, y) is
        # [[0, −1/20], [1/20, 0]]
        jacobian = jax.jacrev(lambda p: to_pixel(transform, p))(jnp.zeros(2))
        np.testing.assert_allclose(jacobian, [[0.0, -0.05], [0.05, 0.0]], rtol=1e-15)
