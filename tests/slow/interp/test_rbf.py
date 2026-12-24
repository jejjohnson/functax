"""Tests for `RBF`, `KernelSolve` and `KernelReadout`. The slow tier: the SciPy
oracle sweep, the dot-product test, gradients and trace checks, each a second
or more (mostly einx compiling new shapes).
"""

from __future__ import annotations

import warnings

import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
import scipy.interpolate
from _harness import (
    assert_adjoint,
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_traces,
    assert_transpose_matches,
)
from hypothesis import given, settings

from functax import ValidationError
from functax._src.interp import _rbf
from functax.geometry import Axis, Points, RectilinearGrid
from functax.interp import (
    RBF,
    Policies,
    Polyharmonic,
    RadialKernel,
    Wendland,
)


def _scattered(seed: int, n_source: int = 30, n_target: int = 20):
    """Random sources in the unit square, a smooth field on them, random targets."""
    rng = np.random.default_rng(seed)
    sources = rng.uniform(size=(n_source, 2))
    targets = rng.uniform(-0.1, 1.1, size=(n_target, 2))
    data = np.sin(3.0 * sources[:, 0]) + sources[:, 1] ** 2
    return sources, targets, data


def _gaussian(targets: jax.Array, sources: jax.Array) -> jax.Array:
    """A user kernel: k(x, x′) = exp(−‖x − x′‖² / 0.1)."""
    difference = targets[:, None, :] - sources[None, :, :]
    return jnp.exp(-jnp.sum(difference**2, axis=-1) / 0.1)


class TestOracle:
    @pytest.mark.parametrize("smoothing", [0.0, 1e-2], ids=["exact", "smoothed"])
    @pytest.mark.parametrize("degree", [0, 1])
    @pytest.mark.parametrize(
        ("name", "order"), [("thin_plate_spline", 2), ("cubic", 3)]
    )
    def test_equals_scipy_rbf_interpolator(
        self, name: str, order: int, degree: int, smoothing: float
    ) -> None:
        sources, targets, data = _scattered(seed=order + 2 * degree)
        plan = RBF(Polyharmonic(order), degree=degree, smoothing=smoothing).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        with warnings.catch_warnings():
            # degree 0 is below SciPy's minimum for both kernels, and it warns
            warnings.simplefilter("ignore", UserWarning)
            expected = scipy.interpolate.RBFInterpolator(
                sources, data, kernel=name, degree=degree, smoothing=smoothing
            )(targets)
        # 1e-9 relative to the field's scale (the issue's tolerance for a solve;
        # measured about 1e-14)
        scale = float(np.max(np.abs(expected)))
        assert_matches_oracle(
            plan(jnp.asarray(data)), expected, rtol=1e-9, atol=1e-9 * scale
        )


class TestAdjoint:
    @pytest.mark.parametrize(
        ("scheme", "rtol"),
        [
            (RBF(Polyharmonic(2)), 1e-12),
            # cubic with a constant tail is indefinite on the null space, so it
            # is solved by LU; cond(M) ≈ 2e5 there, and the forward and the
            # transposed LU solves differ by about cond(M) · ε ≈ 4e-11
            (RBF(Polyharmonic(3), degree=0), 1e-10),
            (RBF(Wendland(2)), 1e-12),
        ],
        ids=["tail", "lu", "no-tail"],
    )
    def test_dot_product(self, scheme: RBF, rtol: float) -> None:
        sources, targets, _ = _scattered(seed=6)
        plan = scheme.plan(Points(jnp.asarray(sources)), Points(jnp.asarray(targets)))
        assert_adjoint(plan, plan.adjoint, 30, 20, key=jax.random.key(0), rtol=rtol)
        assert_transpose_matches(plan, plan.adjoint, jnp.zeros(30), rtol=rtol)

    def test_operator_is_the_plan(self) -> None:
        sources, targets, data = _scattered(seed=7)
        plan = RBF(Polyharmonic(2)).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        operator = plan.operator()
        assert operator.in_structure().shape == (30,)
        assert_matches_oracle(
            operator.mv(jnp.asarray(data)), plan(jnp.asarray(data)), rtol=1e-12
        )


class TestShapes:
    def test_callable_kernel_equals_the_dense_solve(self) -> None:
        sources, targets, data = _scattered(seed=4, n_source=12)
        plan = RBF(_gaussian, smoothing=1e-3).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        gram = np.asarray(_gaussian(jnp.asarray(sources), jnp.asarray(sources)))
        weights = np.linalg.solve(gram + 1e-3 * np.eye(12), data)
        cross = np.asarray(_gaussian(jnp.asarray(targets), jnp.asarray(sources)))
        assert_matches_oracle(plan(jnp.asarray(data)), cross @ weights, rtol=1e-10)

    def test_batches_over_leading_dims(self) -> None:
        sources, targets, data = _scattered(seed=5)
        plan = RBF(Polyharmonic(3)).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        batch = jnp.stack([jnp.asarray(data), 2.0 * jnp.asarray(data)])
        values = plan(batch)
        assert values.shape == (2, 20)
        assert_matches_oracle(values[1], 2.0 * values[0], rtol=1e-12)

    def test_grid_target_keeps_its_shape(self) -> None:
        sources, _, data = _scattered(seed=9)
        grid = RectilinearGrid(
            (Axis(jnp.linspace(0.0, 1.0, 3)), Axis(jnp.linspace(0.0, 1.0, 4)))
        )
        plan = RBF(Polyharmonic(2)).plan(Points(jnp.asarray(sources)), grid)
        assert plan.grid_shape == (3, 4)
        assert plan(jnp.asarray(data)).shape == (12,)

    def test_float32_stays_float32(self) -> None:
        sources, targets, data = _scattered(seed=13)
        plan = RBF(Wendland(2, support=2.0)).plan(
            Points(jnp.asarray(sources, jnp.float32)),
            Points(jnp.asarray(targets, jnp.float32)),
        )
        assert plan(jnp.asarray(data, jnp.float32)).dtype == jnp.float32


class TestTransforms:
    def test_jit_and_vmap_agree_with_a_loop(self) -> None:
        sources, targets, data = _scattered(seed=14)
        plan = RBF(Polyharmonic(2)).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        batch = jnp.stack([jnp.asarray(data) * scale for scale in (1.0, -0.5, 2.0)])
        assert_traces(lambda values: plan(values), batch)

    def test_gradient_in_the_data_matches_finite_differences(self) -> None:
        sources, targets, data = _scattered(seed=15, n_source=12, n_target=5)
        plan = RBF(Polyharmonic(3), smoothing=1e-2).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        assert_grad_matches_fd(plan, jnp.asarray(data))


class TestInterpolation:
    @pytest.mark.parametrize(
        "kernel",
        [Polyharmonic(2), Polyharmonic(3), Wendland(4, support=1.5), _gaussian],
        ids=["thin-plate", "cubic", "wendland", "callable"],
    )
    def test_passes_through_the_samples_without_smoothing(self, kernel) -> None:
        sources, _, data = _scattered(seed=1)
        points = Points(jnp.asarray(sources))
        plan = RBF(kernel).plan(points, points)
        assert_matches_oracle(plan(jnp.asarray(data)), data, rtol=1e-10, atol=1e-10)

    def test_degree_one_tail_reproduces_an_affine_field(self) -> None:
        sources, targets, _ = _scattered(seed=2)
        affine = 1.0 - 2.0 * sources[:, 0] + 0.5 * sources[:, 1]
        plan = RBF(Polyharmonic(2), smoothing=0.3).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        expected = 1.0 - 2.0 * targets[:, 0] + 0.5 * targets[:, 1]
        assert_matches_oracle(
            plan(jnp.asarray(affine)), expected, rtol=1e-10, atol=1e-10
        )

    def test_operator_kernel_equals_the_array_kernel(self) -> None:
        sources, targets, data = _scattered(seed=3)

        def operator_kernel(targets: jax.Array, sources: jax.Array):
            return lx.MatrixLinearOperator(_gaussian(targets, sources))

        source, target = Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        expected = RBF(_gaussian).plan(source, target)(jnp.asarray(data))
        actual = RBF(operator_kernel).plan(source, target)(jnp.asarray(data))
        assert_matches_oracle(actual, expected, rtol=1e-12)


class TestTargetsAndPolicies:
    def test_padding_targets_read_the_fill_value(self) -> None:
        sources, targets, data = _scattered(seed=10)
        valid = jnp.arange(20) % 4 != 0
        padded = jnp.where(valid[:, None], jnp.asarray(targets), jnp.nan)
        plan = RBF(Polyharmonic(2)).plan(
            Points(jnp.asarray(sources)), Points(padded, valid=valid)
        )
        values = plan(jnp.asarray(data))
        assert bool(jnp.all(jnp.isnan(values) == ~valid))
        assert bool(jnp.all(jnp.isfinite(plan.adjoint(jnp.ones(20)))))

    def test_missing_fill_fills_before_the_fit(self) -> None:
        sources, targets, data = _scattered(seed=11)
        source, target = Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        gappy = jnp.asarray(data).at[3].set(jnp.nan)
        filled = jnp.asarray(data).at[3].set(0.0)
        policies = Policies(missing="fill", fill_value=0.0)
        plan = RBF(Polyharmonic(2)).plan(source, target, policies=policies)
        expected = RBF(Polyharmonic(2)).plan(source, target)(filled)
        assert_matches_oracle(plan(gappy), expected, rtol=1e-12)


@jax.jit
def _thin_plate_read(
    sources: jax.Array, targets: jax.Array, data: jax.Array
) -> jax.Array:
    """f̂ at the sources and the targets of a thin-plate RBF with a linear tail."""
    nodes = jnp.concatenate([sources, targets])
    return RBF(Polyharmonic(2)).plan(Points(sources), Points(nodes))(data)


class TestProperties:
    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(0, 2**31 - 1))
    def test_interpolates_the_nodes_and_reproduces_its_tail(self, seed: int) -> None:
        # without smoothing f̂(xⱼ) = yⱼ at every source; with a degree-1 tail an
        # affine field f = a + bᵀx is read exactly everywhere (f̂ = f)
        rng = np.random.default_rng(seed)
        sources = rng.uniform(0.0, 1.0, (20, 2))
        targets = rng.uniform(-0.2, 1.2, (10, 2))
        data = rng.normal(size=20)
        offset, slope = rng.normal(), rng.normal(size=2)
        read = _thin_plate_read(jnp.asarray(sources), jnp.asarray(targets), data)
        # a solve on random clouds with close pairs: the worst of 300 seeds was
        # 4e-12 at the nodes and 3e-15 relative on the affine field
        assert_matches_oracle(read[:20], data, rtol=1e-9, atol=1e-9)
        affine = _thin_plate_read(
            jnp.asarray(sources), jnp.asarray(targets), offset + sources @ slope
        )
        expected = offset + np.concatenate([sources, targets]) @ slope
        scale = float(np.max(np.abs(expected)))
        assert_matches_oracle(affine, expected, rtol=1e-12, atol=1e-12 * scale)


class TestValidationAndConfig:
    def test_rejects_too_many_tail_terms(self) -> None:
        points = Points(jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
        # the fit checks the tail after the plan builds the Gram matrix
        with pytest.raises(ValidationError, match="'terms'"):
            RBF(Polyharmonic(2), degree=1).plan(points, points)


class TestLocal:
    """``neighbors=Q``: the RBF on each target's Q nearest sources (#121)."""

    @pytest.mark.parametrize("smoothing", [0.0, 1e-2], ids=["exact", "smoothed"])
    @pytest.mark.parametrize(
        ("name", "order"),
        [("linear", 1), ("thin_plate_spline", 2), ("cubic", 3), ("quintic", 5)],
    )
    def test_equals_scipy_rbf_interpolator_with_neighbors(
        self, name: str, order: int, smoothing: float
    ) -> None:
        sources, targets, data = _scattered(seed=20 + order, n_source=60, n_target=40)
        plan = RBF(Polyharmonic(order), smoothing=smoothing, neighbors=12).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        expected = scipy.interpolate.RBFInterpolator(
            sources, data, kernel=name, smoothing=smoothing, neighbors=12
        )(targets)
        scale = float(np.max(np.abs(expected)))
        assert_matches_oracle(
            plan(jnp.asarray(data)), expected, rtol=1e-10, atol=1e-10 * scale
        )
        assert plan.read.indices.shape == (40, 12)

    def test_all_neighbours_is_the_global_rbf(self) -> None:
        sources, targets, data = _scattered(seed=30)
        global_plan = RBF(Polyharmonic(2)).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        local_plan = RBF(Polyharmonic(2), neighbors=30).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        scale = float(np.max(np.abs(data)))
        assert_matches_oracle(
            local_plan(jnp.asarray(data)),
            global_plan(jnp.asarray(data)),
            rtol=1e-10,
            atol=1e-10 * scale,
        )

    def test_dot_product(self) -> None:
        sources, targets, _ = _scattered(seed=31)
        plan = RBF(Polyharmonic(2), neighbors=8).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        assert_adjoint(plan, plan.adjoint, 30, 20, key=jax.random.key(1), rtol=1e-12)
        assert_transpose_matches(plan, plan.adjoint, jnp.zeros(30))

    @pytest.mark.slow
    def test_traced_coordinates_and_gradients(self) -> None:
        sources, targets, data = _scattered(seed=32, n_source=25, n_target=6)

        def read(source_xy: jax.Array, target_xy: jax.Array) -> jax.Array:
            plan = RBF(Polyharmonic(2), neighbors=10).plan(
                Points(source_xy), Points(target_xy)
            )
            return plan(jnp.asarray(data))

        eager = read(jnp.asarray(sources), jnp.asarray(targets))
        traced = jax.jit(read)(jnp.asarray(sources), jnp.asarray(targets))
        assert_matches_oracle(traced, eager, rtol=1e-10)
        # the neighbour sets are fixed near these targets, so the read-out is
        # smooth in them
        assert_grad_matches_fd(
            lambda target_xy: read(jnp.asarray(sources), target_xy).sum(),
            jnp.asarray(targets),
            rtol=1e-6,
        )

    def test_padding_targets_are_invalid(self) -> None:
        sources, targets, data = _scattered(seed=33)
        valid = jnp.asarray(np.arange(20) % 3 != 0)
        plan = RBF(Polyharmonic(2), neighbors=8).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets), valid=valid)
        )
        assert plan.valid.tolist() == valid.tolist()
        assert bool(jnp.all(jnp.isnan(plan(jnp.asarray(data))[~valid])))


class TestLocalBlocks:
    """The local solves run in one compiled function, block by block (#241)."""

    @pytest.mark.parametrize("n_target", [1, 7, 8, 20])
    def test_the_blocks_give_the_weights_of_one_batch(
        self, n_target: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # blocks of 8 targets, so that 7 and 20 pad the last block
        monkeypatch.setattr(_rbf, "_BLOCK_ENTRIES", 8 * 8**2)
        sources, targets, _ = _scattered(seed=40, n_target=n_target)
        kernel = Polyharmonic(2)
        plan = RBF(kernel, neighbors=8).plan(
            Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        )
        # the same maths, one operation at a time
        neighbours = jnp.asarray(sources)[plan.read.indices]
        expected = _rbf._block_weights(
            kernel, None, jnp.asarray(targets), neighbours, None, 1, True
        )
        assert_matches_oracle(plan.read.weights, expected, rtol=1e-12, atol=1e-13)

    def test_more_neighbours_than_a_block_holds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # one target per block at the least
        monkeypatch.setattr(_rbf, "_BLOCK_ENTRIES", 4)
        sources, targets, data = _scattered(seed=41, n_target=3)
        source, target = Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        expected = scipy.interpolate.RBFInterpolator(
            sources, data, kernel="cubic", neighbors=6
        )(targets)
        plan = RBF(Polyharmonic(3), neighbors=6).plan(source, target)
        assert_matches_oracle(plan(jnp.asarray(data)), expected, rtol=1e-9)

    def test_plans_share_one_compiled_function(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        traces = []
        tap_weights = _rbf._tap_weights

        def counted(*args):  # type: ignore[no-untyped-def]
            traces.append(len(args))
            return tap_weights(*args)

        monkeypatch.setattr(_rbf, "_tap_weights", counted)
        # a tap count no other test uses, so nothing is compiled yet
        for support, smoothing, n_source, n_target in [
            (1.5, 0.1, 30, 20),
            (2.5, np.float64(0.2), 40, 27),
        ]:
            sources, targets, _ = _scattered(43, n_source, n_target)
            scheme = RBF(Wendland(2, support=support), smoothing=smoothing, neighbors=7)
            plan = scheme.plan(
                Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
            )
            # each plan holds its own settings, not those of the first
            neighbours = jnp.asarray(sources)[plan.read.indices]
            count = len(traces)
            expected = _rbf._block_weights(
                scheme.kernel,
                None,
                jnp.asarray(targets),
                neighbours,
                jnp.asarray(float(smoothing)),
                -1,
                True,
            )
            assert_matches_oracle(plan.read.weights, expected, rtol=1e-12, atol=1e-13)
            del traces[count:]
        # another number of sources and targets, another width, another β
        assert len(traces) == 1

    @pytest.mark.parametrize("entries", [2**20, 8 * 6**2], ids=["one", "many"])
    @pytest.mark.parametrize("kind", ["function", "module"])
    def test_a_callers_kernel_sees_a_changed_variable(
        self, kind: str, entries: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(_rbf, "_BLOCK_ENTRIES", entries)
        sources, targets, _ = _scattered(seed=45)
        width = {"value": 0.1}

        class Module(RadialKernel):
            def profile(self, distance: jax.Array) -> jax.Array:
                return jnp.exp(-(distance**2) / width["value"])

        def function(targets: jax.Array, sources: jax.Array) -> jax.Array:
            difference = targets[:, None, :] - sources[None, :, :]
            squared = jnp.sum(difference**2, axis=-1)
            return jnp.exp(-squared / width["value"])

        kernel = function if kind == "function" else Module()
        scheme = RBF(kernel, neighbors=6)
        source, target = Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
        narrow = scheme.plan(source, target)
        width["value"] = 1.0
        wide = scheme.plan(source, target)
        assert not np.allclose(narrow.read.weights, wide.read.weights)

    def test_gradient_in_the_kernel_width_matches_finite_differences(self) -> None:
        sources, targets, data = _scattered(seed=46, n_target=5)
        source, target = Points(jnp.asarray(sources)), Points(jnp.asarray(targets))

        def read(support: jax.Array) -> jax.Array:
            plan = RBF(Wendland(2, support=support), neighbors=6).plan(source, target)
            return plan(jnp.asarray(data)).sum()

        assert_grad_matches_fd(read, jnp.asarray(1.5), rtol=1e-6)
