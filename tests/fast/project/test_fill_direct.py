"""Tests for `fill_gaps_direct`: agreement with `fill_gaps`, the hole equations across
the periodic seam, leading axes, and validation.
"""

from __future__ import annotations

import inspect

import hypothesis.extra.numpy as hnp
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from _harness import assert_matches_oracle
from hypothesis import assume, given, settings, strategies as st

from functax import ValidationError
from functax._src.project._fill import periodic_laplacian
from functax.project import fill_gaps, fill_gaps_direct


TIGHT = lx.CG(rtol=1e-14, atol=1e-14)

METHODS = ["laplace", "biharmonic"]

EDGES = [(False, False), (False, True), (True, False), (True, True)]


def _image_and_mask(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    image = rng.normal(size=(6, 8))
    mask = rng.uniform(size=(6, 8)) > 0.4
    # a hole across the column seam and one across the row seam
    mask[2:4, [0, -1]] = False
    mask[[0, -1], 4] = False
    return np.where(mask, image, np.nan), mask


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("periodic", EDGES)
def test_it_agrees_with_the_jax_fill(method: str, periodic: tuple[bool, bool]) -> None:
    image, mask = _image_and_mask(0)
    direct = fill_gaps_direct(image, mask=mask, method=method, periodic=periodic)
    iterative = fill_gaps(
        jnp.asarray(image),
        mask=jnp.asarray(mask),
        method=method,
        periodic=periodic,
        solver=TIGHT,
    )
    # CG stops at 1e-14 in the residual; the biharmonic condition number of
    # these holes costs it a few digits
    assert_matches_oracle(direct, iterative, rtol=0, atol=1e-11)


@pytest.mark.parametrize("method", METHODS)
@given(
    mask=hnp.arrays(
        bool, st.tuples(st.integers(1, 6), st.integers(1, 6)), elements=st.booleans()
    ),
    periodic=st.sampled_from(EDGES),
    seed=st.integers(0, 2**16),
)
@settings(max_examples=30, deadline=None)
def test_the_holes_satisfy_their_equation(
    method: str, mask: np.ndarray, periodic: tuple[bool, bool], seed: int
) -> None:
    # grids of one or two pixels on an axis included, where a ring's two
    # neighbours are the same pixel, or the pixel itself
    assume(mask.any())
    image = np.random.default_rng(seed).normal(size=mask.shape)
    filled = fill_gaps_direct(image, mask=mask, method=method, periodic=periodic)
    residual = periodic_laplacian(jnp.asarray(filled), periodic=periodic)
    if method == "biharmonic":
        residual = periodic_laplacian(residual, periodic=periodic)
    zeros = np.zeros(mask.shape)
    assert_matches_oracle(residual, zeros, rtol=0, atol=1e-10, where=~mask)
    np.testing.assert_array_equal(filled[mask], image[mask])


@pytest.mark.parametrize("method", METHODS)
def test_leading_axes_share_one_mask(method: str) -> None:
    images = np.stack([_image_and_mask(0)[0], 2.0 + _image_and_mask(0)[0]])
    mask = _image_and_mask(0)[1]
    batch = fill_gaps_direct(images[None], mask=mask, method=method)
    loop = [fill_gaps_direct(image, mask=mask, method=method) for image in images]
    assert batch.shape == (1, 2, 6, 8)
    assert_matches_oracle(batch[0], np.stack(loop), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("order", ["C", "F"])
def test_the_input_is_not_written(order: str) -> None:
    image, mask = _image_and_mask(1)
    # a transposed view is not contiguous in the order the fill writes
    image = np.array(image, order=order)
    before = image.copy()
    filled = fill_gaps_direct(image, mask=mask)
    np.testing.assert_array_equal(image, before)
    assert np.isfinite(filled).all()


def test_the_result_is_float64() -> None:
    row = np.array([[0, 7, 4]], dtype=np.int16)
    mask = np.array([[True, False, True]])
    filled = fill_gaps_direct(row, mask=mask)
    assert filled.dtype == np.float64
    assert_matches_oracle(filled, np.array([[0.0, 2.0, 4.0]]), rtol=1e-14)
    # nothing to fill: a new array all the same
    whole = np.ones((2, 2), dtype=np.float32)
    copy = fill_gaps_direct(whole, mask=np.ones((2, 2), dtype=bool))
    assert copy.dtype == np.float64
    assert not np.shares_memory(copy, whole)


@pytest.mark.parametrize(
    ("image", "mask", "options", "match"),
    [
        (np.ones(4), np.ones(4, dtype=bool), {}, "'image'"),
        (np.ones((2, 2), dtype=complex), np.ones((2, 2), dtype=bool), {}, "'image'"),
        (np.ones((2, 2)), np.ones((2, 3), dtype=bool), {}, "'mask'"),
        (np.ones((2, 2)), np.ones((2, 2)), {}, "'mask'"),
        (np.ones((2, 2)), np.zeros((2, 2), dtype=bool), {}, "observed"),
        (np.ones((2, 2)), np.ones((2, 2), dtype=bool), {"method": "rbf"}, "'method'"),
        (
            np.ones((2, 2)),
            np.ones((2, 2), dtype=bool),
            {"periodic": (True,)},
            "'periodic'",
        ),
    ],
)
def test_it_validates(image, mask, options, match) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError, match=match):
        inspect.unwrap(fill_gaps_direct)(image, mask=mask, **options)
