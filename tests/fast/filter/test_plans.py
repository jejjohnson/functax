"""Filter plans (#211): the boundary index maps, SciPy oracles for every mode,
the self_adjoint flag, the hand-written adjoint and validation.
"""

from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.ndimage as ndimage

from functax.exceptions import GeometryError, ValidationError
from functax.filter import (
    BOUNDARIES,
    BoxFilter,
    Correlation,
    FFTFilter,
    GaussianFilter,
    gaussian_filter,
)
from functax.geometry import AffineGrid, Axis, Points, RectilinearGrid


def _grid(*shape: int) -> RectilinearGrid:
    return RectilinearGrid([Axis(jnp.arange(float(n))) for n in shape])


@pytest.mark.parametrize(
    ("boundary", "left"),
    [
        ("reflect", [1, 0, 0, 1, 2]),
        ("mirror", [2, 1, 0, 1, 2]),
        ("nearest", [0, 0, 0, 1, 2]),
        ("wrap", [2, 3, 0, 1, 2]),
        ("constant", [4, 4, 0, 1, 2]),
    ],
)
def test_the_gather_index_extends_like_scipy(boundary: str, left: list[int]) -> None:
    from functax._src.filter._plans import gather_index

    assert gather_index(4, 2, boundary)[0].tolist() == left


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_the_plan_equals_scipy_gaussian_filter(boundary: str) -> None:
    field = np.random.default_rng(0).normal(size=(2, 9, 7))
    plan = GaussianFilter((1.5, 0.8), boundary=boundary).plan(_grid(9, 7))
    expected = ndimage.gaussian_filter(
        field, (0.0, 1.5, 0.8), mode=boundary, truncate=4.0, cval=0.0
    )
    np.testing.assert_allclose(plan(jnp.asarray(field)), expected, rtol=1e-12)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_the_box_plan_equals_scipy_uniform_filter(boundary: str) -> None:
    field = np.random.default_rng(1).normal(size=(6, 8))
    plan = BoxFilter(3, boundary=boundary).plan(_grid(6, 8))
    expected = ndimage.uniform_filter(field, 3, mode=boundary, cval=0.0)
    np.testing.assert_allclose(plan(jnp.asarray(field)), expected, rtol=1e-12)


def test_an_asymmetric_correlation_equals_scipy() -> None:
    field = np.random.default_rng(2).normal(size=(6, 8))
    taps = (np.array([0.1, 0.5, 0.2]), np.array([-1.0, 0.0, 2.0, 0.5, 0.25]))
    plan = Correlation(taps, boundary="mirror").plan(_grid(6, 8))
    expected = ndimage.correlate1d(field, taps[0], axis=0, mode="mirror")
    expected = ndimage.correlate1d(expected, taps[1], axis=1, mode="mirror")
    np.testing.assert_allclose(plan(jnp.asarray(field)), expected, rtol=1e-12)
    assert not plan.self_adjoint


def test_the_fft_plan_equals_a_circular_correlation() -> None:
    field = np.random.default_rng(3).normal(size=(8, 6))
    kernel = np.zeros((8, 6))
    kernel[0, 0], kernel[1, 0], kernel[-1, 0] = 0.5, 0.25, 0.25
    response = np.fft.fftn(kernel)
    plan = FFTFilter(jnp.asarray(response)).plan(_grid(8, 6))
    expected = ndimage.correlate1d(field, [0.25, 0.5, 0.25], axis=0, mode="wrap")
    np.testing.assert_allclose(plan(jnp.asarray(field)), expected, atol=1e-14)
    # a real response: symmetric kernel, so the plan is self-adjoint
    assert plan.self_adjoint


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_the_masked_plan_equals_the_masked_filter(boundary: str) -> None:
    rng = np.random.default_rng(4)
    field = rng.normal(size=(9, 7))
    mask = rng.random((9, 7)) > 0.3
    filter_ = GaussianFilter(1.2, boundary=boundary)
    plan = filter_.plan(_grid(9, 7), mask=jnp.asarray(mask))
    expected = gaussian_filter(field, 1.2, mask=mask, boundary=boundary)
    np.testing.assert_allclose(plan(jnp.asarray(field)), expected, rtol=1e-12)


def test_a_masked_constant_boundary_counts_the_cells_beyond_as_valid() -> None:
    # beyond a constant boundary the cells are valid zeros, so a field of ones
    # with one gap falls off at the edges, as in gaussian_filter
    mask = np.ones(8, bool)
    mask[4] = False
    plan = GaussianFilter(1.5, boundary="constant").plan(_grid(8), mask=mask)
    filtered = plan(jnp.ones(8))
    expected = gaussian_filter(np.ones(8), 1.5, mask=mask, boundary="constant")
    np.testing.assert_allclose(filtered, expected, rtol=1e-12)
    np.testing.assert_allclose(filtered[:3], [0.630, 0.840, 0.950], atol=5e-4)


@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_self_adjoint_is_set_by_the_boundary(boundary: str) -> None:
    plan = GaussianFilter(1.0, boundary=boundary).plan(_grid(5, 6))
    assert plan.self_adjoint == (boundary in ("reflect", "wrap", "constant"))
    assert lx.is_symmetric(plan.operator()) == plan.self_adjoint


def test_a_mask_clears_self_adjoint() -> None:
    mask = jnp.ones((5, 6), bool).at[2, 3].set(False)
    plan = GaussianFilter(1.0).plan(_grid(5, 6), mask=mask)
    assert not plan.self_adjoint


def test_the_plan_works_on_an_affine_grid_and_batches() -> None:
    grid = AffineGrid([20.0, 0.0, 0.0, 0.0, -20.0, 0.0], (6, 5))
    plan = GaussianFilter(1.0, boundary="nearest").plan(grid)
    field = jax.random.normal(jax.random.key(0), (3, 6, 5))
    assert plan(field).shape == (3, 6, 5)
    np.testing.assert_allclose(plan(field)[1], plan(field[1]), rtol=1e-14)


def test_cells_below_min_weight_read_nan_and_zero() -> None:
    mask = jnp.zeros(7, bool).at[0].set(True)
    plan = BoxFilter(3, min_weight=0.2).plan(_grid(7), mask=mask)
    out = plan(jnp.ones(7))
    assert bool(jnp.isnan(out[3]))
    assert float(out[1]) == 1.0
    assert float(plan.operator().mv(jnp.ones(7))[3]) == 0.0


def test_the_plan_preserves_float32() -> None:
    plan = GaussianFilter(1.0, boundary="mirror").plan(_grid(6, 6))
    field = jnp.ones((6, 6), jnp.float32)
    assert plan(field).dtype == jnp.float32
    assert plan.adjoint(field).dtype == jnp.float32


def test_validation() -> None:
    grid = _grid(5, 6)
    with pytest.raises(ValidationError, match="'mask'"):
        GaussianFilter(1.0).plan(grid, mask=jnp.ones((5, 5), bool))
    with pytest.raises(ValidationError, match="'boundary'"):
        GaussianFilter(1.0, boundary="edge").plan(grid)
    with pytest.raises(ValidationError, match="'sigma'"):
        GaussianFilter(-1.0).plan(grid)
    with pytest.raises(ValidationError, match="'taps'"):
        Correlation(jnp.ones(4)).plan(grid)
    with pytest.raises(ValidationError, match="'response'"):
        FFTFilter(jnp.ones((5, 5))).plan(grid)
    with pytest.raises(ValidationError, match="'min_weight'"):
        BoxFilter(3, min_weight=-1.0).plan(grid)
    with pytest.raises(GeometryError, match="'grid'"):
        # unwrap skips the jaxtyping hook, so the plan's own check runs
        plan = inspect.unwrap(GaussianFilter.plan)
        plan(GaussianFilter(1.0), Points(jnp.zeros((3, 2))))
