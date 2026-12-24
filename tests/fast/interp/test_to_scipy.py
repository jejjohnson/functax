"""Tests for `Plan.to_scipy`: the sparse matrix against the plan and its adjoint, NaN
samples, invalid rows, and the plans that have no such matrix. The fast tier.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse
from _harness import assert_matches_oracle

from functax import PolicyError, ValidationError
from functax.geometry import Axis, Points, RectilinearGrid
from functax.interp import (
    RBF,
    BSpline,
    Conservative,
    Cubic,
    Identity,
    Linear,
    Plan,
    Policies,
    Polyharmonic,
    Scheme,
    Stencil,
)


SOURCE = RectilinearGrid((Axis(jnp.arange(6.0)), Axis(jnp.arange(8.0))))

# its last column of nodes lies outside SOURCE
TARGET = RectilinearGrid(
    (Axis(jnp.linspace(0.3, 4.7, 5)), Axis(jnp.linspace(0.0, 7.5, 6)))
)


def _plan(scheme: Scheme, policies: Policies | None = None) -> Plan:
    return scheme.plan(SOURCE, TARGET, policies=policies)


@pytest.mark.parametrize(
    "scheme", [Linear(), Cubic(), Conservative()], ids=["linear", "cubic", "cells"]
)
def test_it_is_the_plan_and_its_adjoint(scheme: Scheme) -> None:
    plan = _plan(scheme)
    matrix, valid = plan.to_scipy()
    assert isinstance(matrix, scipy.sparse.csr_array)
    assert matrix.shape == (30, 48)
    np.testing.assert_array_equal(valid, plan.valid)
    rng = np.random.default_rng(0)
    fields = rng.normal(size=(3, 48))
    read = np.where(valid, (matrix @ fields.T).T, np.nan)
    assert_matches_oracle(read, plan(jnp.asarray(fields)), rtol=1e-12, atol=1e-14)
    residual = rng.normal(size=30)
    # Hᵀ r
    spread = matrix.T @ residual
    expected = plan.adjoint(jnp.asarray(residual))
    assert_matches_oracle(spread, expected, rtol=1e-12, atol=1e-14)


def test_nan_samples_reach_the_same_rows_as_in_the_plan() -> None:
    # sample 0 is what an invalid row's padding points at, and the first target
    # column lies on nodes, so it reads its right neighbours with weight 0
    plan = _plan(Linear())
    matrix, valid = plan.to_scipy()
    assert not valid.all()
    for sample in (0, 1, 20):
        field = np.ones(48)
        field[sample] = np.nan
        read = matrix @ field
        expected = np.isnan(plan(jnp.asarray(field)))
        np.testing.assert_array_equal(np.isnan(read) | ~valid, expected)
        # an invalid row is empty
        np.testing.assert_array_equal(read[~valid], 0.0)


def test_repeated_taps_are_summed_and_the_dtype_is_kept() -> None:
    # at the edge, clamped cubic taps repeat the edge node
    policies = Policies(outside="clamp", boundary="edge")
    axis = Axis(jnp.arange(5.0, dtype=jnp.float32))
    target = Points(jnp.array([[0.25], [-3.0]], dtype=jnp.float32))
    plan = Cubic().plan(axis, target, policies=policies)
    matrix, _ = plan.to_scipy()
    assert matrix.dtype == np.float32
    assert matrix.has_canonical_format
    np.testing.assert_allclose(matrix.toarray(), plan.read.to_dense(), rtol=1e-6)


def test_writing_to_the_matrix_leaves_the_plan_alone() -> None:
    plan = _plan(Linear())
    before = np.array(plan.read.weights)
    matrix, valid = plan.to_scipy()
    matrix.data[:] = 0.0
    valid[:] = False
    np.testing.assert_array_equal(plan.read.weights, before)
    assert bool(plan.valid.any())


def test_plans_without_fixed_sparse_weights_say_so() -> None:
    with pytest.raises(PolicyError, match=r"to_scipy\(\) needs a local plan"):
        _plan(BSpline(order=3)).to_scipy()
    points = Points(jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))
    with pytest.raises(PolicyError, match=r"to_scipy\(\) needs a local plan"):
        RBF(Polyharmonic(2)).plan(points, points).to_scipy()
    with pytest.raises(PolicyError, match="depend on the data"):
        _plan(Linear(), Policies(missing="renormalise")).to_scipy()


def test_a_traced_plan_says_to_leave_jit() -> None:
    def export(nodes: jax.Array) -> jax.Array:
        matrix, _ = Linear().plan(Axis(jnp.arange(3.0)), Points(nodes)).to_scipy()
        return matrix

    with pytest.raises(ValidationError, match="outside jit"):
        jax.jit(export)(jnp.array([[0.5]]))


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_half_precision_weights_are_refused(dtype) -> None:  # type: ignore[no-untyped-def]
    stencil = Stencil(jnp.array([[1, 1]]), jnp.ones((1, 2), dtype), n_source=2)
    with pytest.raises(ValidationError, match="float32 or float64"):
        Plan(Identity(), stencil).to_scipy()
