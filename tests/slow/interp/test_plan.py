"""Tests for `Plan`, `Nearest`, `Linear` and `Tensor`. The slow tier:
oracle sweeps, dot-product tests across policies, gradient and trace checks, each a
second or more (mostly einx compiling new shapes).
"""

from __future__ import annotations

import functools

import einx
import equinox as eqx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import (
    assert_adjoint,
    assert_grad_matches_fd,
    assert_matches_oracle,
    assert_traces,
    assert_transpose_matches,
)
from hypothesis import given, settings
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates

from functax import OutsideDomainError
from functax.geometry import AffineGrid, Axis, Points, RectilinearGrid
from functax.interp import BSpline, Cubic, Linear, Nearest, Policies, Tensor


pytestmark = pytest.mark.slow


def _rectilinear(
    shape: tuple[int, ...], seed: int
) -> tuple[RectilinearGrid, list[np.ndarray]]:
    """A grid with random, uneven spacing on every axis."""
    rng = np.random.default_rng(seed)
    nodes = [np.cumsum(rng.uniform(0.5, 1.5, size=n)) for n in shape]
    return RectilinearGrid(tuple(Axis(jnp.asarray(values)) for values in nodes)), nodes


def _interior(nodes: list[np.ndarray], count: int, seed: int) -> np.ndarray:
    """Random targets strictly inside every axis."""
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(n[0], n[-1], size=count) for n in nodes])


def _policy_grid() -> list[Policies]:
    """Each outside (but raise), boundary and extent option in at least one policy."""
    combinations = [
        ("nan", "mirror", "nodes"),
        ("clamp", "wrap", "cells"),
        ("extrapolate", "edge", "nodes"),
        ("nan", "constant", "cells"),
    ]
    return [Policies(outside=o, boundary=b, extent=e) for o, b, e in combinations]


class TestOracle:
    @pytest.mark.parametrize(
        ("scheme", "method"),
        [(Linear(), "linear"), (Nearest(), "nearest")],
        ids=["linear", "nearest"],
    )
    @pytest.mark.parametrize(
        "shape", [(9,), (6, 7), (5, 4, 6), (4, 3, 5, 3)], ids=["1d", "2d", "3d", "4d"]
    )
    def test_equals_regular_grid_interpolator(
        self, scheme, method: str, shape: tuple[int, ...]
    ) -> None:  # type: ignore[no-untyped-def]
        grid, nodes = _rectilinear(shape, seed=len(shape))
        field = np.random.default_rng(10 + len(shape)).normal(size=shape)
        targets = _interior(nodes, 200, seed=20 + len(shape))
        plan = scheme.plan(grid, Points(jnp.asarray(targets)))
        flat = einx.id("... -> (...)", jnp.asarray(field))
        expected = RegularGridInterpolator(tuple(nodes), field, method=method)(targets)
        assert_matches_oracle(plan(flat), expected, rtol=1e-12, atol=1e-14)

    def test_linear_reproduces_affine_functions(self) -> None:
        grid, nodes = _rectilinear((5, 6, 4), seed=50)
        slope = np.array([0.7, -1.3, 2.1])
        mesh = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1)
        field = mesh @ slope + 4.0
        targets = _interior(nodes, 100, seed=51)
        plan = Linear().plan(grid, Points(jnp.asarray(targets)))
        flat = einx.id("... -> (...)", jnp.asarray(field))
        assert_matches_oracle(plan(flat), targets @ slope + 4.0, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize(
        ("scheme", "order"), [(Linear(), 1), (Nearest(), 0)], ids=["linear", "nearest"]
    )
    @pytest.mark.parametrize(
        "shape", [(9,), (6, 7), (5, 4, 6), (4, 3, 5, 3)], ids=["1d", "2d", "3d", "4d"]
    )
    def test_equals_map_coordinates(
        self, scheme, order: int, shape: tuple[int, ...]
    ) -> None:  # type: ignore[no-untyped-def]
        # integer node coordinates, so grid coordinates are index positions
        grid = RectilinearGrid(tuple(Axis(jnp.arange(float(n))) for n in shape))
        field = np.random.default_rng(30 + len(shape)).normal(size=shape)
        rng = np.random.default_rng(40 + len(shape))
        targets = np.column_stack([rng.uniform(0.0, n - 1.0, size=200) for n in shape])
        plan = scheme.plan(grid, Points(jnp.asarray(targets)))
        expected = map_coordinates(field, targets.T, order=order)
        flat = einx.id("... -> (...)", jnp.asarray(field))
        assert_matches_oracle(plan(flat), expected, rtol=1e-12, atol=1e-14)


LOCAL_SCHEMES = [Nearest(), Linear(), Cubic(), BSpline(3)]


LOCAL_IDS = ["nearest", "linear", "cubic", "bspline3"]


@functools.cache
def _compiled_read(scheme):  # type: ignore[no-untyped-def]
    """``(nodes, targets, data) ↦ H y``, the plan built and applied in one jit.

    Hypothesis draws new node values each example; under ``jit`` the plan
    compiles once per scheme rather than dispatching every op eagerly.
    """

    def read(
        rows: jax.Array, cols: jax.Array, targets: jax.Array, data: jax.Array
    ) -> jax.Array:
        grid = RectilinearGrid((Axis(rows), Axis(cols)))
        return scheme.plan(grid, Points(targets))(data)

    return jax.jit(read)


class TestProperties:
    """Invariants of the local plans H = ⊗_d H_d built by `tensor_stencil`."""

    @pytest.mark.parametrize("scheme", LOCAL_SCHEMES, ids=LOCAL_IDS)
    @settings(max_examples=20, deadline=None)
    @given(
        seed=st.integers(0, 2**31 - 1),
        scale=st.floats(-3.0, 3.0),
        level=st.floats(-10.0, 10.0),
    )
    def test_linear_in_the_data_and_reproduces_constants(
        self, scheme, seed: int, scale: float, level: float
    ) -> None:  # type: ignore[no-untyped-def]
        # H(a y₁ + y₂ + c 1) = a H y₁ + H y₂ + c, since every row sums to one
        _, nodes = _rectilinear((5, 6), seed=seed)
        targets = _interior(nodes, 20, seed=seed + 1)
        first, second = np.random.default_rng(seed + 2).normal(size=(2, 30))
        data = np.stack([scale * first + second + level, first, second])
        values = _compiled_read(scheme)(
            *(jnp.asarray(n) for n in nodes), jnp.asarray(targets), jnp.asarray(data)
        )
        expected = scale * values[1] + values[2] + level
        assert_matches_oracle(values[0], expected, rtol=1e-12, atol=1e-12)

    @settings(max_examples=20, deadline=None)
    @given(
        seed=st.integers(0, 2**31 - 1),
        slope=st.tuples(st.floats(-5.0, 5.0), st.floats(-5.0, 5.0)),
        offset=st.floats(-5.0, 5.0),
    )
    def test_linear_reproduces_affine_fields_on_uneven_grids(
        self, seed: int, slope: tuple[float, float], offset: float
    ) -> None:
        # f(x) = aᵀx + b is exact: u is affine in x within a cell
        _, nodes = _rectilinear((5, 6), seed=seed)
        mesh = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1)
        field = einx.id("... -> (...)", mesh @ np.asarray(slope) + offset)
        targets = _interior(nodes, 20, seed=seed + 1)
        values = _compiled_read(Linear())(
            *(jnp.asarray(n) for n in nodes), jnp.asarray(targets), jnp.asarray(field)
        )
        expected = targets @ np.asarray(slope) + offset
        assert_matches_oracle(values, expected, rtol=1e-12, atol=1e-12)


class TestAdjoint:
    @pytest.mark.parametrize("scheme", [Linear(), Nearest()], ids=["linear", "nearest"])
    @pytest.mark.parametrize(
        "policies", _policy_grid(), ids=lambda p: f"{p.outside}-{p.boundary}-{p.extent}"
    )
    def test_dot_product_for_every_policy(self, scheme, policies: Policies) -> None:  # type: ignore[no-untyped-def]
        grid, nodes = _rectilinear((5, 6), seed=60)
        rng = np.random.default_rng(61)
        # targets inside, in the half-cell border and outside
        targets = np.column_stack(
            [rng.uniform(n[0] - 2.0, n[-1] + 2.0, size=40) for n in nodes]
        )
        plan = scheme.plan(grid, Points(jnp.asarray(targets)), policies=policies)
        operator = plan.operator()
        assert_adjoint(
            lambda y: operator.mv(y), plan.adjoint, 30, 40, key=jax.random.key(62)
        )

    def test_adjoint_equals_the_lineax_transpose(self) -> None:
        grid, nodes = _rectilinear((4, 5), seed=63)
        plan = Linear().plan(grid, Points(jnp.asarray(_interior(nodes, 12, seed=64))))
        operator = plan.operator()
        assert_transpose_matches(lambda y: operator.mv(y), plan.adjoint, jnp.zeros(20))

    def test_invalid_rows_ignore_their_residual(self) -> None:
        plan = Linear().plan(Axis(jnp.arange(4.0)), Points(jnp.array([[1.5], [9.0]])))
        assert plan.valid.tolist() == [True, False]
        # the NaN the forward pass wrote at the invalid row does not spread
        gradient = plan.adjoint(jnp.array([1.0, jnp.nan]))
        assert gradient.tolist() == [0.0, 0.5, 0.5, 0.0]


class TestTraces:
    def test_apply_over_a_batch_of_fields(self) -> None:
        grid, nodes = _rectilinear((4, 5), seed=70)
        plan = Linear().plan(grid, Points(jnp.asarray(_interior(nodes, 9, seed=71))))
        fields = jax.random.normal(jax.random.key(72), (3, 20))
        assert_traces(lambda y: plan(y), fields)
        assert plan(jnp.ones((2, 3, 20))).shape == (2, 3, 9)

    def test_plan_built_inside_the_trace(self) -> None:
        grid, nodes = _rectilinear((4, 5), seed=73)
        field = jax.random.normal(jax.random.key(74), (20,))
        targets = jnp.asarray(_interior(nodes, 3 * 6, seed=75).reshape(3, 6, 2))

        def read(xy: jax.Array) -> jax.Array:
            return Linear().plan(grid, Points(xy))(field)

        assert_traces(read, targets)

    def test_nearest_has_zero_gradient(self) -> None:
        grid, nodes = _rectilinear((4, 5), seed=79)
        field = jax.random.normal(jax.random.key(80), (20,))
        xy = jnp.asarray(_interior(nodes, 4, seed=81))
        gradient = jax.grad(lambda p: jnp.sum(Nearest().plan(grid, Points(p))(field)))(
            xy
        )
        assert bool(jnp.all(gradient == 0))

    def test_grad_in_the_target_positions(self) -> None:
        grid, nodes = _rectilinear((4, 5), seed=76)
        field = jax.random.normal(jax.random.key(77), (20,))
        xy = jnp.asarray(_interior(nodes, 6, seed=78))

        def read(positions: jax.Array) -> jax.Array:
            return Linear().plan(grid, Points(positions))(field)

        assert_grad_matches_fd(read, xy)


class TestSchemes:
    def test_tensor_is_nearest_in_time_then_bilinear_in_space(self) -> None:
        time = Axis(jnp.arange(4.0))
        grid, nodes = _rectilinear((5, 6), seed=90)
        cube = RectilinearGrid((time, *grid.axes))
        field = jax.random.normal(jax.random.key(91), (4, 5, 6))
        rng = np.random.default_rng(92)
        space = _interior(nodes, 30, seed=93)
        when = rng.uniform(0.0, 3.0, size=30)
        targets = jnp.asarray(np.column_stack([when, space]))
        mixed = Tensor((Nearest(), Linear(), Linear())).plan(cube, Points(targets))
        values = mixed(einx.id("t y x -> (t y x)", field))
        # nearest frame (ties down), then bilinear in that frame
        frame = np.where(
            when - np.floor(when) > 0.5, np.ceil(when), np.floor(when)
        ).astype(int)
        bilinear = Linear().plan(grid, Points(jnp.asarray(space)))
        expected = [
            bilinear(einx.id("y x -> (y x)", field[f]))[k] for k, f in enumerate(frame)
        ]
        assert_matches_oracle(values, jnp.stack(expected), rtol=1e-12, atol=1e-14)

    def test_tensor_gradient_and_traces_in_the_target_positions(self) -> None:
        # differentiates the target positions through a linear × cubic read-out
        grid, nodes = _rectilinear((5, 6), seed=97)
        field = jax.random.normal(jax.random.key(98), (30,))
        scheme = Tensor((Linear(), Cubic()))
        policies = Policies(spacing="index")
        rng = np.random.default_rng(99)
        # offsets in (0.2, 0.8) of a cell: away from the linear kinks at the nodes
        cells = [rng.integers(1, n.size - 2, 6) for n in nodes]
        offsets = rng.uniform(0.2, 0.8, size=(6, 2))
        xy = np.column_stack(
            [
                n[c] + t * (n[c + 1] - n[c])
                for n, c, t in zip(nodes, cells, offsets.T, strict=True)
            ]
        )

        def read(positions: jax.Array) -> jax.Array:
            return scheme.plan(grid, Points(positions), policies=policies)(field)

        assert_grad_matches_fd(read, jnp.asarray(xy))
        assert_traces(read, einx.id("(b m) d -> b m d", jnp.asarray(xy), b=2))

    def test_periodic_longitude_reads_across_the_dateline(self) -> None:
        longitude = Axis(jnp.arange(0.0, 360.0, 10.0), period=360.0)
        field = jnp.arange(36.0)
        plan = Linear().plan(longitude, Points(jnp.array([[355.0], [-5.0], [715.0]])))
        # halfway between node 35 (350°) and node 0 (360° ≡ 0°)
        assert plan(field).tolist() == [17.5, 17.5, 17.5]

    def test_targets_on_grids_and_axes(self) -> None:
        grid, nodes = _rectilinear((3, 4), seed=95)
        field = jax.random.normal(jax.random.key(96), (12,))
        # a grid read at its own nodes is the field itself
        assert_matches_oracle(
            Linear().plan(grid, grid)(field), field, rtol=1e-14, atol=1e-15
        )
        axis = Axis(jnp.asarray(nodes[0]))
        assert_matches_oracle(
            Linear().plan(axis, axis)(field[:3]), field[:3], rtol=1e-14, atol=1e-15
        )
        affine = AffineGrid([2.0, 0.0, 10.0, 0.0, -2.0, 30.0], (3, 4))
        assert_matches_oracle(
            Linear().plan(affine, affine)(field), field, rtol=1e-14, atol=1e-15
        )


class TestOpenAxis:
    """Reads of a region whose axis has a period (functax#170)."""

    longitude = jnp.arange(170.0, 190.5)
    targets = jnp.array([[-175.0], [185.0], [195.0], [0.0], [160.0]])

    @pytest.mark.parametrize("descending", [False, True])
    @pytest.mark.parametrize("extent", ["nodes", "cells"])
    @pytest.mark.parametrize("scheme", [Linear(), Nearest(), Cubic(), BSpline(3)])
    def test_outside_applies_past_the_ends(
        self, scheme: object, extent: str, descending: bool
    ) -> None:
        # a field whose value is its own longitude
        nodes = self.longitude[::-1] if descending else self.longitude
        grid = RectilinearGrid((Axis(nodes, period=360.0),))
        policies = Policies(outside="nan", extent=extent)
        field = scheme.fit(grid, nodes, policies=policies)
        expected = jnp.array([185.0, 185.0, jnp.nan, jnp.nan, jnp.nan])
        for read in (field, eqx.filter_jit(field)):
            assert_matches_oracle(read(self.targets), expected, rtol=1e-12)
        plan = scheme.plan(grid, Points(self.targets), policies=policies)
        assert_matches_oracle(plan(nodes), expected, rtol=1e-12)
        assert plan.valid.tolist() == [True, True, False, False, False]

    def test_clamp_reads_the_nearest_end(self) -> None:
        axis = Axis(self.longitude, period=360.0)
        targets = Points(jnp.array([[195.0], [-165.0], [160.0], [-200.0]]))
        plan = Linear().plan(axis, targets, policies=Policies(outside="clamp"))
        assert plan(self.longitude).tolist() == [190.0, 190.0, 170.0, 170.0]

    def test_extrapolate_continues_the_end_cells(self) -> None:
        axis = Axis(self.longitude, period=360.0)
        targets = Points(jnp.array([[195.0], [-165.0], [160.0]]))
        plan = Linear().plan(axis, targets, policies=Policies(outside="extrapolate"))
        assert_matches_oracle(
            plan(self.longitude), jnp.array([195.0, 195.0, 160.0]), rtol=1e-13
        )

    def test_outside_raise(self) -> None:
        axis = Axis(self.longitude, period=360.0)
        raises = Policies(outside="raise")
        Linear().plan(axis, Points(self.targets[:2]), policies=raises)
        with pytest.raises(OutsideDomainError, match="3 of 5 targets"):
            Linear().plan(axis, Points(self.targets), policies=raises)

    @pytest.mark.parametrize("boundary", ["mirror", "wrap", "edge", "constant"])
    def test_boundary_applies_at_the_ends(self, boundary: str) -> None:
        policies = Policies(boundary=boundary)
        targets = Points(jnp.array([[170.25], [189.75]]))
        field = jax.random.normal(jax.random.key(3), self.longitude.shape)
        open_axis = Axis(self.longitude, period=360.0)
        plan = Cubic().plan(open_axis, targets, policies=policies)
        without = Cubic().plan(Axis(self.longitude), targets, policies=policies)
        np.testing.assert_array_equal(plan(field), without(field))

    def test_gradients_are_finite_on_both_sides_of_the_fold(self) -> None:
        axis = Axis(self.longitude, period=360.0)
        values = jnp.sin(self.longitude)
        # the fold is at 0° and 360°; −175° and 185° are one point inside
        targets = jnp.array([-1e-9, 0.0, 1e-9, 360.0, 360.0 - 1e-9, -175.4, 184.6])
        for outside in ("nan", "clamp", "extrapolate"):
            field = Linear().fit(axis, values, policies=Policies(outside=outside))

            def read(x: jax.Array, field: object = field) -> jax.Array:
                return field(jnp.reshape(x, (1, 1)))[0]

            slopes = jax.vmap(jax.grad(read))(targets)
            assert jnp.isfinite(slopes).all()
            assert_matches_oracle(slopes[5], slopes[6], rtol=1e-9)
            if outside != "extrapolate":
                assert slopes[:5].tolist() == [0.0] * 5

    def test_a_grid_with_a_regional_longitude(self) -> None:
        latitude = jnp.arange(-10.0, 10.5, 2.0)
        grid = RectilinearGrid((Axis(latitude), Axis(self.longitude, period=360.0)))
        phi, lam = jnp.meshgrid(latitude, self.longitude, indexing="ij")
        targets = Points(jnp.array([[1.0, -175.5], [1.0, 184.5], [1.0, 0.0]]))
        plan = Linear().plan(grid, targets)
        values = plan(einx.id("row col -> (row col)", 1000.0 * phi + lam))
        expected = jnp.array([1184.5, 1184.5, jnp.nan])
        assert_matches_oracle(values, expected, rtol=1e-13)
        size = latitude.size * self.longitude.size
        assert_adjoint(plan, plan.adjoint, size, 3, key=jax.random.key(0), rtol=1e-12)


class TestMissing:
    axis = Axis(jnp.arange(4.0))
    field = jnp.array([1.0, jnp.nan, 4.0, 8.0])
    targets = Points(jnp.array([[0.25], [2.5], [1.0]]))

    def test_renormalise(self) -> None:
        plan = Linear().plan(
            self.axis, self.targets, policies=Policies(missing="renormalise")
        )
        values = plan(self.field)
        # 0.25: the NaN tap is dropped and the row divided by the weight left
        assert values[:2].tolist() == [1.0, 6.0]
        # 1.0 sits on the missing node, so no weight is left: the fill value
        assert bool(jnp.isnan(values[2]))

    def test_renormalise_with_every_tap_missing_is_invalid(self) -> None:
        field = jnp.array([jnp.nan, jnp.nan, 4.0, 8.0])
        plan = Linear().plan(
            self.axis,
            Points(jnp.array([[0.5], [2.5]])),
            policies=Policies(missing="renormalise", fill_value=-1.0),
        )
        assert plan(field).tolist() == [-1.0, 6.0]

    def test_renormalise_over_a_batch(self) -> None:
        plan = Linear().plan(
            self.axis, self.targets, policies=Policies(missing="renormalise")
        )
        batch = jnp.stack([self.field, jnp.array([1.0, 2.0, 4.0, 8.0])])
        values = plan(batch)
        assert values.shape == (2, 3)
        assert values[1].tolist() == [1.25, 6.0, 2.0]


class TestOutside:
    axis = Axis(jnp.arange(4.0))
    field = jnp.array([1.0, 2.0, 4.0, 8.0])
    targets = Points(jnp.array([[-1.0], [1.5], [5.0]]))

    def test_non_finite_targets_are_invalid_under_every_policy(self) -> None:
        targets = Points(jnp.array([[jnp.nan], [1.0]]))
        for outside in ("nan", "clamp", "extrapolate"):
            plan = Linear().plan(self.axis, targets, policies=Policies(outside=outside))
            assert plan.valid.tolist() == [False, True]


class TestOneNodeAxis:
    """A grid one node thick reads as the grid without that axis (#118)."""

    @staticmethod
    def _grids() -> tuple[RectilinearGrid, RectilinearGrid, np.ndarray, np.ndarray]:
        grid, nodes = _rectilinear((5, 6), seed=80)
        thick = RectilinearGrid((Axis(jnp.array([3.0])), *grid.axes))
        rng = np.random.default_rng(81)
        # targets inside, in the half-cell border and outside
        flat = np.column_stack(
            [rng.uniform(n[0] - 1.0, n[-1] + 1.0, size=30) for n in nodes]
        )
        return grid, thick, flat, np.column_stack([np.full(30, 3.0), flat])

    @pytest.mark.parametrize(
        "scheme",
        [Nearest(), Linear(), Cubic(), BSpline(3)],
        ids=["nearest", "linear", "cubic", "bspline3"],
    )
    @pytest.mark.parametrize("outside", ["nan", "clamp", "extrapolate"])
    def test_equals_the_plan_without_the_axis(self, scheme, outside: str) -> None:  # type: ignore[no-untyped-def]
        grid, thick, flat, targets = self._grids()
        policies = Policies(outside=outside, spacing="index")
        field = jax.random.normal(jax.random.key(82), (30,))
        expected = scheme.plan(grid, Points(jnp.asarray(flat)), policies=policies)
        actual = scheme.plan(thick, Points(jnp.asarray(targets)), policies=policies)
        assert_matches_oracle(actual(field), expected(field), rtol=1e-14, atol=1e-14)

    @pytest.mark.parametrize("scheme", [Nearest(), Linear(), Cubic()])
    def test_dot_product_and_to_gaussx(self, scheme) -> None:  # type: ignore[no-untyped-def]
        grid, thick, flat, targets = self._grids()
        policies = Policies(spacing="index")
        plan = scheme.plan(thick, Points(jnp.asarray(targets)), policies=policies)
        operator = plan.operator()
        assert_adjoint(
            lambda y: operator.mv(y), plan.adjoint, 30, 30, key=jax.random.key(83)
        )
        # the same sparse matrix as the plan without the axis
        indices, weights = plan.to_gaussx()
        dense = jnp.zeros((30, 30)).at[jnp.arange(30)[:, None], indices].add(weights)
        flat_plan = scheme.plan(grid, Points(jnp.asarray(flat)), policies=policies)
        expected = flat_plan.operator().as_matrix()
        assert_matches_oracle(dense, expected, rtol=1e-14, atol=1e-14)

    def test_cells_extent_with_edges(self) -> None:
        grid, nodes = _rectilinear((5, 6), seed=84)
        thick = RectilinearGrid(
            (Axis(jnp.array([3.0]), edges=jnp.array([2.0, 5.0])), *grid.axes)
        )
        middle = [0.5 * (n[0] + n[-1]) for n in nodes]
        targets = jnp.array([[2.0, *middle], [4.9, *middle], [5.1, *middle]])
        plan = Linear().plan(thick, Points(targets), policies=Policies(extent="cells"))
        assert plan.valid.tolist() == [True, True, False]


class TestNearestTies:
    """A nearest tie goes to the lower coordinate on either direction of axis (#129)."""

    @pytest.mark.parametrize(
        "flips", [(False, False), (True, False), (False, True), (True, True)]
    )
    def test_equals_scipy_at_midpoints(self, flips: tuple[bool, bool]) -> None:
        # spacings of ½ and ¼, so every midpoint is an exact tie in floating point
        nodes = [0.5 * np.arange(5.0), 1.0 + 0.25 * np.arange(6.0)]
        field = np.random.default_rng(91).normal(size=(5, 6))
        # every midpoint between neighbouring nodes, on both axes
        midpoints = [0.5 * (n[:-1] + n[1:]) for n in nodes]
        rows, cols = np.meshgrid(*midpoints, indexing="ij")
        targets = np.column_stack([rows.ravel(), cols.ravel()])
        expected = RegularGridInterpolator(nodes, field, method="nearest")(targets)
        axes, values = [], field
        for d, (axis_nodes, flip) in enumerate(zip(nodes, flips, strict=True)):
            axes.append(Axis(jnp.asarray(axis_nodes[::-1] if flip else axis_nodes)))
            if flip:
                values = np.flip(values, axis=d)
        plan = Nearest().plan(
            RectilinearGrid(tuple(axes)), Points(jnp.asarray(targets))
        )
        flat = einx.id("... -> (...)", jnp.asarray(values))
        assert_matches_oracle(plan(flat), expected, rtol=0, atol=0)

    def test_traced_decreasing_axis(self) -> None:
        def read(values: jax.Array) -> jax.Array:
            field = Nearest().fit(Axis(values), jnp.array([12.0, 11.0, 10.0]))
            return field(jnp.array([[0.5], [1.5]]))

        decreasing = jnp.array([2.0, 1.0, 0.0])
        assert jax.jit(read)(decreasing).tolist() == [10.0, 11.0]
