"""Slow tests for `fill_gaps`: the observed pixels kept, NaN holes never read,
linear fields reproduced, the hole equations, gradients through the solve against
finite differences, and jit/vmap agreement.
"""

from __future__ import annotations

import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from _harness import (
    assert_adjoint,
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_traces,
)
from hypothesis import given, settings

from functax._src.project._fill import mirror_laplacian, periodic_laplacian
from functax.project import fill_gaps


pytestmark = pytest.mark.slow


TIGHT = lx.CG(rtol=1e-14, atol=1e-14)


ROW = jnp.array([[0.0, 1.0, jnp.nan, jnp.nan, 0.0]])


def _image_and_mask(seed: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    rng = np.random.default_rng(seed)
    image = jnp.asarray(rng.normal(size=(5, 6)))
    mask = jnp.asarray(rng.uniform(size=(5, 6)) > 0.4)
    return image, mask


@pytest.mark.parametrize("method", ["laplace", "biharmonic"])
def test_observed_pixels_are_kept_and_hole_values_never_read(method: str) -> None:
    rng = np.random.default_rng(0)
    image = jnp.asarray(rng.normal(size=(6, 7)))
    mask = jnp.asarray(rng.uniform(size=(6, 7)) > 0.3)
    with_nan = jnp.where(mask, image, jnp.nan)
    with_junk = jnp.where(mask, image, 1e6)
    filled = fill_gaps(with_nan, mask=mask, method=method, solver=TIGHT)
    assert bool(jnp.all(jnp.where(mask, filled == image, True)))
    assert bool(jnp.all(jnp.isfinite(filled)))
    other = fill_gaps(with_junk, mask=mask, method=method, solver=TIGHT)
    assert_matches_oracle(other, filled, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("method", ["laplace", "biharmonic"])
def test_a_linear_field_is_reproduced_in_an_interior_hole(method: str) -> None:
    rows, cols = jnp.meshgrid(jnp.arange(9.0), jnp.arange(11.0), indexing="ij")
    field = 1.0 + 0.5 * rows - 0.25 * cols
    mask = jnp.ones(field.shape, dtype=bool).at[3:6, 4:8].set(False)
    filled = fill_gaps(field, mask=mask, method=method, solver=TIGHT)
    assert_matches_oracle(filled, field, rtol=1e-12)


@pytest.mark.parametrize("method", ["laplace", "biharmonic"])
def test_the_holes_satisfy_their_equation(method: str) -> None:
    rng = np.random.default_rng(1)
    image = jnp.asarray(rng.normal(size=(8, 8)))
    mask = jnp.asarray(rng.uniform(size=(8, 8)) > 0.4)
    filled = fill_gaps(image, mask=mask, method=method, solver=TIGHT)
    residual = mirror_laplacian(filled)
    if method == "biharmonic":
        residual = mirror_laplacian(residual)
    holes = ~mask
    assert_matches_oracle(
        residual, jnp.zeros_like(residual), rtol=0, atol=1e-11, where=holes
    )


@pytest.mark.parametrize("method", ["laplace", "biharmonic"])
def test_gradient_in_the_image_matches_finite_differences(method: str) -> None:
    image, mask = _image_and_mask(0)
    assert_grad_matches_fd(
        lambda field: fill_gaps(field, mask=mask, method=method, solver=TIGHT),
        image,
        rtol=1e-6,
    )


@pytest.mark.parametrize("method", ["laplace"])
def test_jit_and_vmap_agree_with_a_loop(method: str) -> None:
    pairs = [_image_and_mask(seed) for seed in range(3)]
    images = jnp.stack([image for image, _ in pairs])
    masks = jnp.stack([mask for _, mask in pairs])
    assert_traces(
        lambda field, observed: fill_gaps(
            field, mask=observed, method=method, solver=TIGHT
        ),
        images,
        masks,
        rtol=1e-10,
    )


def test_the_default_solver_works_under_jit() -> None:
    image, mask = _image_and_mask(2)
    eager = fill_gaps(image, mask=mask)
    jitted = jax.jit(lambda field, observed: fill_gaps(field, mask=observed))
    assert_matches_oracle(jitted(image, mask), eager, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    ("method", "expected"),
    [("laplace", [2.0 / 3.0, 1.0 / 3.0]), ("biharmonic", [1.0, 0.5])],
)
def test_the_one_dimensional_checks(method: str, expected: list[float]) -> None:
    # gate of #42: [0, 1, ?, ?, 0] with mirror edges, to 1e-12
    filled = fill_gaps(ROW, mask=jnp.isfinite(ROW), method=method, solver=TIGHT)
    assert_matches_oracle(filled[0, 2:4], np.array(expected), rtol=1e-12)
    # the same row as a column
    column = fill_gaps(ROW.T, mask=jnp.isfinite(ROW.T), method=method, solver=TIGHT)
    assert_matches_oracle(column[2:4, 0], np.array(expected), rtol=1e-12)


def test_a_fully_observed_image_is_returned_unchanged() -> None:
    image = jnp.arange(12.0).reshape(3, 4)
    filled = fill_gaps(image, mask=jnp.ones((3, 4), dtype=bool))
    assert bool(jnp.all(filled == image))


def test_float32_is_kept() -> None:
    image = ROW.astype(jnp.float32)
    filled = fill_gaps(image, mask=jnp.isfinite(image))
    assert filled.dtype == jnp.float32
    assert_matches_oracle(
        filled[0, 2:4], np.array([2.0 / 3.0, 1.0 / 3.0]), rtol=0, atol=1e-5
    )


@pytest.mark.parametrize("method", ["laplace", "biharmonic"])
def test_a_ring_of_four_fills_across_the_seam(method: str) -> None:
    # [0, ?, 3, ?] on a ring: each hole sits between 0 and 3
    ring = jnp.array([[0.0, jnp.nan, 3.0, jnp.nan]])
    observed = jnp.isfinite(ring)
    wrapped = fill_gaps(ring, mask=observed, method=method, periodic=(False, True))
    assert_matches_oracle(wrapped, np.array([[0.0, 1.5, 3.0, 1.5]]), rtol=1e-12)
    # the rows wrap the same way when the ring is a column
    column = fill_gaps(ring.T, mask=observed.T, method=method, periodic=(True, False))
    assert_matches_oracle(column, wrapped.T, rtol=1e-12)


def test_mirror_edges_stay_the_default() -> None:
    ring = jnp.array([[0.0, jnp.nan, 3.0, jnp.nan]])
    filled = fill_gaps(ring, mask=jnp.isfinite(ring))
    assert_matches_oracle(filled, np.array([[0.0, 1.5, 3.0, 3.0]]), rtol=1e-12)


def test_a_hole_across_the_seam_is_symmetric() -> None:
    # a field symmetric about the seam, with a hole two columns wide each side
    lon = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    field = np.tile(np.cos(lon), (5, 1))
    image = field.copy()
    image[1:4, [0, 1, 11]] = np.nan
    filled = np.asarray(
        fill_gaps(
            jnp.asarray(image),
            mask=jnp.isfinite(jnp.asarray(image)),
            periodic=(False, True),
        )
    )
    # cos is even about λ = 0, so column k mirrors column (12 − k) mod 12
    assert_matches_oracle(filled[:, 1], filled[:, 11], rtol=1e-10)


@pytest.mark.parametrize("method", ["biharmonic"])
def test_periodic_fill_traces_and_satisfies_its_hole_equation(method: str) -> None:
    pairs = [_image_and_mask(seed) for seed in range(3)]
    images = jnp.stack([image for image, _ in pairs])
    masks = jnp.stack([mask for _, mask in pairs])

    def fill(field: jax.Array, observed: jax.Array) -> jax.Array:
        return fill_gaps(
            field, mask=observed, method=method, periodic=(True, True), solver=TIGHT
        )

    assert_traces(fill, images, masks, rtol=1e-10)
    # Δx = 0 (or Δ²x = 0) at the holes, with both axes wrapping
    filled = fill(images[0], masks[0])
    laplacian = periodic_laplacian(filled, periodic=(True, True))
    if method == "biharmonic":
        laplacian = periodic_laplacian(laplacian, periodic=(True, True))
    holes = ~masks[0]
    assert_matches_oracle(
        laplacian[holes], jnp.zeros(int(holes.sum())), rtol=0, atol=1e-10
    )


_LAPLACE_FILL = jax.jit(
    lambda image, mask: fill_gaps(image, mask=mask, method="laplace", solver=TIGHT)
)


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 2**31 - 1))
def test_the_laplace_fill_obeys_the_maximum_principle(seed: int) -> None:
    # a discrete harmonic fill stays within the range of the observed pixels
    rng = np.random.default_rng(seed)
    image = rng.normal(size=(6, 7))
    mask = rng.uniform(size=(6, 7)) > 0.5
    mask[0, 0] = True
    filled = np.asarray(_LAPLACE_FILL(jnp.asarray(image), jnp.asarray(mask)))
    observed = image[mask]
    # CG stops at 1e-14 relative, so allow that much past the range
    slack = 1e-10 * float(np.max(np.abs(observed)))
    assert bool(np.all(filled >= observed.min() - slack))
    assert bool(np.all(filled <= observed.max() + slack))


_PERIODIC = {
    periodic: jax.jit(
        lambda image, periodic=periodic: periodic_laplacian(image, periodic=periodic)
    )
    for periodic in [(False, False), (True, False), (False, True), (True, True)]
}


@settings(max_examples=20, deadline=None)
@given(
    seed=st.integers(0, 2**31 - 1),
    periodic=st.sampled_from(list(_PERIODIC)),
    shift=st.integers(-6, 6),
)
def test_the_laplacians_are_self_adjoint_and_commute_with_a_periodic_roll(
    seed: int, periodic: tuple[bool, bool], shift: int
) -> None:
    # ⟨∇²x, y⟩ = ⟨x, ∇²y⟩, ∇²1 = 0, and rolling a periodic axis commutes with ∇²
    laplacian = _PERIODIC[periodic]
    shape = (5, 6)

    def apply(flat: jax.Array) -> jax.Array:
        return laplacian(flat.reshape(shape)).ravel()

    assert_adjoint(apply, apply, 30, 30, key=jax.random.key(seed))
    assert_matches_oracle(laplacian(jnp.ones(shape)), np.zeros(shape), rtol=0, atol=0)
    image = jnp.asarray(np.random.default_rng(seed).normal(size=shape))
    for axis, wraps in enumerate(periodic):
        if wraps:
            assert_matches_oracle(
                laplacian(jnp.roll(image, shift, axis=axis)),
                jnp.roll(laplacian(image), shift, axis=axis),
                rtol=0,
                atol=1e-14,
            )
    if periodic == (False, False):
        assert_matches_oracle(laplacian(image), mirror_laplacian(image), rtol=0, atol=0)


@pytest.mark.parametrize("periodic", [None, (True, False)])
def test_the_laplacians_gradients_match_finite_differences(periodic) -> None:  # type: ignore[no-untyped-def]
    # differentiated in the image; both are linear, so the Jacobian is ∇² itself
    image, _ = _image_and_mask(3)
    if periodic is None:
        assert_grad_matches_fd(mirror_laplacian, image)
    else:
        assert_grad_matches_fd(
            lambda x: periodic_laplacian(x, periodic=periodic), image
        )
