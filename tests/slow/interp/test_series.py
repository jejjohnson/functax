"""Tests for the 1-D series schemes and `NonlinearPlan`. The slow tier: oracle sweeps,
dot-product tests across policies, gradient and trace checks, each a second or more
(mostly einx compiling new shapes).
"""

from __future__ import annotations

import functools

import einx
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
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

from functax.geometry import Axis, Points
from functax.interp import (
    Akima,
    CubicSpline,
    Linear,
    NonlinearPlan,
    Pchip,
    Plan,
    Policies,
    SeriesInterpolant,
    Steffen,
)


def _axis_and_data(seed: int, n: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Random uneven increasing knots and random values."""
    rng = np.random.default_rng(seed)
    knots = np.cumsum(rng.uniform(0.2, 1.5, n))
    return knots, rng.normal(size=n)


def _steffen_reference(
    knots: np.ndarray, values: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """A direct, loop-based port of Steffen (1990), eqs. 11, 13, 26 and 27."""
    n = knots.size
    widths = np.diff(knots)
    secants = np.diff(values) / widths
    slopes = np.zeros(n)
    for k in range(1, n - 1):
        parabola = (secants[k - 1] * widths[k] + secants[k] * widths[k - 1]) / (
            widths[k - 1] + widths[k]
        )
        slopes[k] = (np.sign(secants[k - 1]) + np.sign(secants[k])) * min(
            abs(secants[k - 1]), abs(secants[k]), 0.5 * abs(parabola)
        )
    for end, (h0, h1, d0, d1) in (
        (0, (widths[0], widths[1], secants[0], secants[1])),
        (n - 1, (widths[-1], widths[-2], secants[-1], secants[-2])),
    ):
        parabola = d0 * (1 + h0 / (h0 + h1)) - d1 * h0 / (h0 + h1)
        if parabola * d0 <= 0:
            slopes[end] = 0.0
        elif abs(parabola) > 2 * abs(d0):
            slopes[end] = 2 * d0
        else:
            slopes[end] = parabola
    return scipy.interpolate.CubicHermiteSpline(knots, values, slopes)(targets)


def _scipy(scheme: object, knots: np.ndarray, values: np.ndarray):  # type: ignore[no-untyped-def]
    """The SciPy interpolator matching ``scheme`` (increasing knots)."""
    if isinstance(scheme, CubicSpline):
        return scipy.interpolate.CubicSpline(knots, values, bc_type=scheme.bc)
    if isinstance(scheme, Pchip):
        return scipy.interpolate.PchipInterpolator(knots, values)
    return scipy.interpolate.Akima1DInterpolator(knots, values, extrapolate=True)


ORACLE_SCHEMES = [
    CubicSpline("not-a-knot"),
    CubicSpline("natural"),
    CubicSpline("clamped"),
    CubicSpline("periodic"),
    Pchip(),
    Akima(),
]


ORACLE_IDS = ["not-a-knot", "natural", "clamped", "periodic", "pchip", "akima"]


class TestOracles:
    @pytest.mark.parametrize("scheme", ORACLE_SCHEMES, ids=ORACLE_IDS)
    @pytest.mark.parametrize(
        "descending", [False, True], ids=["ascending", "descending"]
    )
    def test_equals_scipy(self, scheme, descending: bool) -> None:  # type: ignore[no-untyped-def]
        knots, values = _axis_and_data(
            seed=len(scheme.__class__.__name__) + 7 * descending
        )
        if isinstance(scheme, CubicSpline) and scheme.bc == "periodic":
            values[-1] = values[0]
        rng = np.random.default_rng(1)
        targets = rng.uniform(knots[0] - 0.5, knots[-1] + 0.5, size=60)
        expected = _scipy(scheme, knots, values)(targets)
        source_knots, source_values = (
            (knots[::-1], values[::-1]) if descending else (knots, values)
        )
        plan = scheme.plan(
            Axis(jnp.asarray(source_knots)),
            Points(jnp.asarray(targets)[:, None]),
            policies=Policies(outside="extrapolate"),
        )
        assert_matches_oracle(
            plan(jnp.asarray(source_values)), expected, rtol=1e-12, atol=1e-12
        )

    @pytest.mark.slow
    def test_batched_data(self) -> None:
        knots, _ = _axis_and_data(seed=5)
        data = jax.random.normal(jax.random.key(6), (3, 4, 11))
        targets = Points(jnp.linspace(knots[0], knots[-1], 7)[:, None])
        for scheme in (CubicSpline(), Pchip()):
            values = scheme.plan(Axis(jnp.asarray(knots)), targets)(data)
            assert values.shape == (3, 4, 7)
            single = scheme.plan(Axis(jnp.asarray(knots)), targets)(data[1, 2])
            assert_matches_oracle(values[1, 2], single, rtol=1e-14)

    @pytest.mark.parametrize(
        "descending", [False, True], ids=["ascending", "descending"]
    )
    def test_steffen_equals_the_paper(self, descending: bool) -> None:
        knots, values = _axis_and_data(seed=3)
        targets = np.random.default_rng(4).uniform(knots[0], knots[-1], size=60)
        expected = _steffen_reference(knots, values, targets)
        source_knots, source_values = (
            (knots[::-1], values[::-1]) if descending else (knots, values)
        )
        plan = Steffen().plan(
            Axis(jnp.asarray(source_knots)), Points(jnp.asarray(targets)[:, None])
        )
        assert_matches_oracle(
            plan(jnp.asarray(source_values)), expected, rtol=1e-12, atol=1e-12
        )

    def test_two_knots_are_linear(self) -> None:
        for scheme in (CubicSpline("natural"), Pchip(), Akima(), Steffen()):
            plan = scheme.plan(Axis(jnp.array([0.0, 2.0])), Points(jnp.array([[0.5]])))
            assert_matches_oracle(
                plan(jnp.array([1.0, 3.0])), jnp.array([1.5]), rtol=1e-15
            )


class TestReproduction:
    def test_clamped_reproduces_cubics_with_flat_ends(self) -> None:
        # f = 2x³ − 3x² has f′(0) = f′(1) = 0
        knots = np.sort(
            np.concatenate(
                [[0.0, 1.0], np.random.default_rng(9).uniform(0.05, 0.95, 8)]
            )
        )
        values = 2.0 * knots**3 - 3.0 * knots**2
        targets = np.linspace(0.0, 1.0, 31)
        plan = CubicSpline("clamped").plan(
            Axis(jnp.asarray(knots)), Points(jnp.asarray(targets)[:, None])
        )
        assert_matches_oracle(
            plan(jnp.asarray(values)),
            2.0 * targets**3 - 3.0 * targets**2,
            rtol=1e-11,
            atol=1e-12,
        )

    def test_not_a_knot_reproduces_cubics(self) -> None:
        knots, _ = _axis_and_data(seed=7)
        values = 0.3 * knots**3 - knots**2 + 2.0 * knots - 4.0
        targets = np.random.default_rng(8).uniform(knots[0], knots[-1], size=40)
        plan = CubicSpline().plan(
            Axis(jnp.asarray(knots)), Points(jnp.asarray(targets)[:, None])
        )
        expected = 0.3 * targets**3 - targets**2 + 2.0 * targets - 4.0
        assert_matches_oracle(
            plan(jnp.asarray(values)), expected, rtol=1e-11, atol=1e-11
        )


class TestMonotone:
    @pytest.mark.parametrize("scheme", [Pchip(), Steffen()], ids=["pchip", "steffen"])
    def test_monotone_data_gives_monotone_curves_in_10000_cases(self, scheme) -> None:  # type: ignore[no-untyped-def]
        # 5 uneven axes × 2,000 random non-decreasing data sets, plateaus included
        rng = np.random.default_rng(10)
        for seed in range(5):
            knots, _ = _axis_and_data(seed=100 + seed, n=9)
            steps = rng.exponential(size=(2_000, 8)) * (rng.random((2_000, 8)) < 0.7)
            data = np.concatenate(
                [np.zeros((2_000, 1)), np.cumsum(steps, axis=1)], axis=1
            )
            targets = np.linspace(knots[0], knots[-1], 400)
            values = scheme.plan(
                Axis(jnp.asarray(knots)), Points(jnp.asarray(targets)[:, None])
            )(jnp.asarray(data))
            assert float(jnp.min(jnp.diff(values, axis=-1))) >= -1e-12

    @pytest.mark.slow
    def test_gradients_are_finite_at_flat_segments(self) -> None:
        knots = jnp.arange(6.0)
        flat = jnp.array([0.0, 1.0, 1.0, 1.0, 2.0, 2.0])
        targets = Points(jnp.linspace(0.0, 5.0, 23)[:, None])
        for scheme in (Pchip(), Akima(), Steffen()):
            plan = scheme.plan(Axis(knots), targets)
            gradient = jax.grad(lambda y, plan=plan: jnp.sum(plan(y)))(flat)
            assert bool(jnp.all(jnp.isfinite(gradient))), type(scheme).__name__


class TestLinearize:
    @pytest.mark.parametrize(
        ("scheme", "descending"),
        [(Pchip(), False), (Akima(), False), (Steffen(), False), (Pchip(), True)],
        ids=[
            "pchip-ascending",
            "akima-ascending",
            "steffen-ascending",
            "pchip-descending",
        ],
    )
    def test_equals_the_dense_jacobian(self, scheme, descending: bool) -> None:  # type: ignore[no-untyped-def]
        knots, values = _axis_and_data(seed=11)
        if descending:
            knots, values = knots[::-1], values[::-1]
        targets = Points(
            jnp.asarray(
                np.random.default_rng(12).uniform(knots.min(), knots.max(), 25)
            )[:, None]
        )
        plan = scheme.plan(Axis(jnp.asarray(knots)), targets)
        assert isinstance(plan, NonlinearPlan)
        tangent = plan.linearize(jnp.asarray(values))
        dense = jax.jacfwd(lambda y: plan(y))(jnp.asarray(values))
        assert tangent.n_taps == sum(scheme.window) + 1
        assert_matches_oracle(tangent.to_dense(), dense, rtol=1e-12, atol=1e-14)


class TestCubicSplineIsLinear:
    @pytest.mark.parametrize(
        ("bc", "descending"),
        [
            ("not-a-knot", False),
            ("natural", False),
            ("clamped", False),
            ("periodic", False),
            ("not-a-knot", True),
        ],
        ids=[
            "not-a-knot-ascending",
            "natural-ascending",
            "clamped-ascending",
            "periodic-ascending",
            "not-a-knot-descending",
        ],
    )
    def test_dot_product(self, bc: str, descending: bool) -> None:
        knots, _ = _axis_and_data(seed=13)
        if descending:
            knots = knots[::-1]
        targets = Points(
            jnp.asarray(
                np.random.default_rng(14).uniform(knots.min(), knots.max(), 17)
            )[:, None]
        )
        plan = CubicSpline(bc).plan(Axis(jnp.asarray(knots)), targets)
        assert type(plan) is Plan
        operator = plan.operator()
        assert operator.in_size() == 11
        assert_adjoint(
            lambda y: operator.mv(y), plan.adjoint, 11, 17, key=jax.random.key(15)
        )
        assert_transpose_matches(lambda y: operator.mv(y), plan.adjoint, jnp.zeros(11))


class TestFitInTheTrace:
    @pytest.mark.parametrize(
        "scheme",
        [CubicSpline(), Pchip(), Akima(), Steffen()],
        ids=["spline", "pchip", "akima", "steffen"],
    )
    def test_gradients_in_the_data_and_the_knots(self, scheme) -> None:  # type: ignore[no-untyped-def]
        knots, values = _axis_and_data(seed=18, n=8)
        # targets away from the knots, where the curve is smooth in both
        targets = jnp.asarray(0.5 * (knots[1:] + knots[:-1]))[:, None]

        def in_data(y: jax.Array) -> jax.Array:
            return scheme.fit(Axis(jnp.asarray(knots)), y)(targets)

        def in_knots(x: jax.Array) -> jax.Array:
            return scheme.fit(Axis(x), jnp.asarray(values))(targets)

        assert_grad_matches_fd(in_data, jnp.asarray(values))
        assert_grad_matches_fd(in_knots, jnp.asarray(knots))

    def test_equals_the_plan(self) -> None:
        knots, values = _axis_and_data(seed=16)
        targets = jnp.asarray(
            np.random.default_rng(17).uniform(knots[0], knots[-1], 9)
        )[:, None]
        for scheme in (CubicSpline(), Pchip(), Akima(), Steffen()):
            field = scheme.fit(Axis(jnp.asarray(knots)), jnp.asarray(values))
            assert isinstance(field, SeriesInterpolant)
            expected = scheme.plan(Axis(jnp.asarray(knots)), Points(targets))(
                jnp.asarray(values)
            )
            assert_matches_oracle(field(targets), expected, rtol=0.0)
            assert_matches_oracle(
                field.plan(Points(targets))(jnp.asarray(values)), expected, rtol=0.0
            )


FIELD_SCHEMES = [
    *(CubicSpline(bc) for bc in ("not-a-knot", "natural", "clamped", "periodic")),
    Pchip(),
    Akima(),
    Steffen(),
]


FIELD_IDS = [
    "not-a-knot",
    "natural",
    "clamped",
    "periodic",
    "pchip",
    "akima",
    "steffen",
]


class TestCachedCoefficients:
    """A field reads what the plan reads, from slopes computed at the fit (#162)."""

    @pytest.mark.parametrize("kind", ["increasing", "decreasing", "repeats"])
    @pytest.mark.parametrize("scheme", FIELD_SCHEMES, ids=FIELD_IDS)
    def test_equals_the_plan_and_its_derivatives(self, scheme, kind: str) -> None:  # type: ignore[no-untyped-def]
        periodic = isinstance(scheme, CubicSpline) and scheme.bc == "periodic"
        if periodic and kind == "repeats":
            pytest.skip("a periodic spline has no repeats")
        knots, _ = _axis_and_data(seed=21)
        data = np.random.default_rng(22).normal(size=(2, 3, knots.size))
        if kind == "repeats":
            knots[5] = knots[4]
        if periodic:
            data[..., -1] = data[..., 0]
        targets = np.random.default_rng(23).uniform(
            knots[0] - 0.3, knots[-1] + 0.3, size=15
        )
        if kind == "decreasing":
            knots, data = knots[::-1], data[..., ::-1]
        axis = Axis(
            jnp.asarray(knots), repeats="allow" if kind == "repeats" else "forbid"
        )
        points = Points(jnp.asarray(targets)[:, None])
        policies = Policies(outside="extrapolate")
        field = scheme.fit(axis, jnp.asarray(data), policies=policies)
        plan = scheme.plan(axis, points, policies=policies)
        assert_matches_oracle(
            field(points), plan(jnp.asarray(data)), rtol=1e-12, atol=1e-12
        )
        for order in (1, 2, 3):
            assert_matches_oracle(
                field.derivative(order=order)(points),
                plan.derivative(0, order)(jnp.asarray(data)),
                rtol=1e-12,
                atol=1e-12,
            )

    @pytest.mark.parametrize("scheme", FIELD_SCHEMES, ids=FIELD_IDS)
    def test_a_fitted_field_in_scan_under_jit_vmap_and_grad(self, scheme) -> None:  # type: ignore[no-untyped-def]
        knots, values = _axis_and_data(seed=24)
        if isinstance(scheme, CubicSpline) and scheme.bc == "periodic":
            values[-1] = values[0]
        axis = Axis(jnp.asarray(knots))
        times = jnp.linspace(knots[0], knots[-1], 9)

        def total(data: jax.Array) -> jax.Array:
            field = scheme.fit(axis, data)

            def step(carry: jax.Array, time: jax.Array) -> tuple[jax.Array, None]:
                return carry + field(time[None, None])[0], None

            return jax.lax.scan(step, jnp.zeros(()), times)[0]

        def total_of_plan(data: jax.Array) -> jax.Array:
            return jnp.sum(scheme.plan(axis, Points(times[:, None]))(data))

        data = jnp.asarray(values)
        value, gradient = jax.jit(jax.value_and_grad(total))(data)
        expected, expected_gradient = jax.value_and_grad(total_of_plan)(data)
        assert_matches_oracle(value, expected, rtol=1e-12)
        assert_matches_oracle(gradient, expected_gradient, rtol=1e-10, atol=1e-10)

        field = scheme.fit(axis, data)
        one_by_one = jax.vmap(lambda time: field(time[None, None])[0])(times)
        assert_matches_oracle(one_by_one, field(times[:, None]), rtol=1e-14)


SERIES_SCHEMES = [CubicSpline(), Pchip(), Akima(), Steffen()]


SERIES_IDS = ["not-a-knot", "pchip", "akima", "steffen"]


@functools.cache
def _compiled_fit_and_read(scheme):  # type: ignore[no-untyped-def]
    """``(knots, data, targets) ↦ scheme.fit(Axis(knots), data)(targets)``, once."""

    def read(knots: jax.Array, data: jax.Array, targets: jax.Array) -> jax.Array:
        return scheme.fit(Axis(knots), data)(targets[:, None])

    return jax.jit(read)


class TestProperties:
    @pytest.mark.parametrize("scheme", SERIES_SCHEMES, ids=SERIES_IDS)
    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(0, 2**31 - 1), descending=st.booleans())
    def test_interpolates_the_data_at_the_knots(
        self, scheme, seed: int, descending: bool
    ) -> None:  # type: ignore[no-untyped-def]
        # f̂(xᵢ) = yᵢ on random uneven knots, either direction
        knots, values = _axis_and_data(seed)
        if descending:
            knots, values = knots[::-1], values[::-1]
        read = _compiled_fit_and_read(scheme)(
            jnp.asarray(knots), jnp.asarray(values), jnp.asarray(knots)
        )
        assert_matches_oracle(read, values, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("scheme", [Pchip(), Steffen()], ids=["pchip", "steffen"])
    @settings(max_examples=20, deadline=None)
    @given(seed=st.integers(0, 2**31 - 1))
    def test_monotone_data_give_a_monotone_curve(self, scheme, seed: int) -> None:  # type: ignore[no-untyped-def]
        # yᵢ₊₁ ≥ yᵢ ⇒ f̂ non-decreasing between every pair of knots, plateaus too
        knots, _ = _axis_and_data(seed)
        rng = np.random.default_rng(seed + 1)
        steps = rng.exponential(size=10) * (rng.random(10) < 0.7)
        data = np.concatenate([[0.0], np.cumsum(steps)])
        targets = np.linspace(knots[0], knots[-1], 200)
        read = _compiled_fit_and_read(scheme)(
            jnp.asarray(knots), jnp.asarray(data), jnp.asarray(targets)
        )
        assert float(jnp.min(jnp.diff(read))) >= -1e-12 * max(float(data[-1]), 1.0)

    @pytest.mark.parametrize("scheme", SERIES_SCHEMES, ids=SERIES_IDS)
    def test_the_read_out_under_jit_and_vmap(self, scheme) -> None:  # type: ignore[no-untyped-def]
        # the plain read-out f̂ = H(y) y of a fixed plan, over a batch of data
        knots, _ = _axis_and_data(seed=19)
        targets = Points(jnp.asarray(np.linspace(knots[0], knots[-1], 13))[:, None])
        plan = scheme.plan(Axis(jnp.asarray(knots)), targets)
        batch = jax.random.normal(jax.random.key(20), (3, knots.size))
        assert_traces(lambda y: plan(y), batch)


class TestPolicies:
    knots = Axis(jnp.arange(6.0))

    def test_outside_policies(self) -> None:
        targets = Points(jnp.array([[-1.0], [2.5], [7.0]]))
        values = jnp.arange(6.0) ** 2
        nan = Pchip().plan(self.knots, targets)(values)
        assert bool(jnp.isnan(nan[0])) and bool(jnp.isnan(nan[2]))
        clamp = Pchip().plan(self.knots, targets, policies=Policies(outside="clamp"))(
            values
        )
        assert clamp[0] == 0.0 and clamp[2] == 25.0

    def test_missing_policies(self) -> None:
        values = jnp.arange(6.0).at[2].set(jnp.nan)
        targets = Points(jnp.array([[4.5]]))
        filled = CubicSpline().plan(
            self.knots, targets, policies=Policies(missing="fill", fill_value=0.0)
        )(values)
        assert bool(jnp.isfinite(filled[0]))


def _pieces(
    lengths: tuple[int, ...], seed: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Knots and values of pieces of the given lengths, end to end.

    Each piece starts where the last ends, so the joined knots repeat there.
    """
    rng = np.random.default_rng(seed)
    knots, values = [], []
    start = 0.0
    for length in lengths:
        steps = rng.uniform(0.3, 1.0, length - 1)
        piece = start + np.concatenate([[0.0], np.cumsum(steps)])
        knots.append(piece)
        values.append(rng.normal(size=length))
        start = piece[-1]
    return knots, values


def _piece_reference(scheme, knots: np.ndarray, values: np.ndarray, targets):  # type: ignore[no-untyped-def]
    """The scheme on one piece alone; SciPy's line and parabola for short not-a-knot."""
    if isinstance(scheme, CubicSpline) and scheme.bc == "not-a-knot":
        if knots.size == 2:
            return np.interp(targets, knots, values)
        if knots.size == 3:
            return scipy.interpolate.CubicSpline(knots, values)(targets)
    plan = scheme.plan(Axis(jnp.asarray(knots)), Points(jnp.asarray(targets)[:, None]))
    return np.asarray(plan(jnp.asarray(values)))


SPLIT_SCHEMES = [
    Pchip(),
    Steffen(),
    Akima(),
    CubicSpline(),
    CubicSpline(bc="natural"),
    CubicSpline(bc="clamped"),
]
SPLIT_IDS = ["pchip", "steffen", "akima", "not-a-knot", "natural", "clamped"]


class TestRepeatedKnots:
    """A repeat splits the axis, and each piece is read as an axis of its own (#117)."""

    @pytest.mark.slow
    @pytest.mark.parametrize("scheme", SPLIT_SCHEMES, ids=SPLIT_IDS)
    @pytest.mark.parametrize("descending", [False, True])
    def test_each_piece_equals_the_scheme_on_it_alone(
        self, scheme, descending: bool
    ) -> None:  # type: ignore[no-untyped-def]
        # pieces of 7, 1, 2, 3, 4 and 6 knots, so every short-piece rule runs
        knots, values = _pieces((7, 1, 2, 3, 4, 6), seed=100)
        nodes = np.concatenate(knots)
        data = np.concatenate(values)
        targets, expected = [], []
        for piece_knots, piece_values in zip(knots, values, strict=True):
            if piece_knots.size < 2:
                continue
            # right-open: the right end of a piece is read by the next piece
            inside = np.linspace(piece_knots[0], piece_knots[-1], 17)[:-1]
            targets.append(inside)
            expected.append(_piece_reference(scheme, piece_knots, piece_values, inside))
        targets = np.concatenate(targets)
        if descending:
            nodes, data = nodes[::-1], data[::-1]
        axis = Axis(jnp.asarray(nodes), repeats="allow")
        plan = scheme.plan(axis, Points(jnp.asarray(targets)[:, None]))
        assert_matches_oracle(
            plan(jnp.asarray(data)), np.concatenate(expected), rtol=1e-12, atol=1e-13
        )

    @pytest.mark.parametrize("scheme", SPLIT_SCHEMES, ids=SPLIT_IDS)
    def test_a_repeat_reads_its_last_knot(self, scheme) -> None:  # type: ignore[no-untyped-def]
        axis = Axis(jnp.array([0.0, 0.5, 1.0, 1.0, 1.7, 2.5, 3.0]), repeats="allow")
        data = jnp.array([0.0, 1.0, 2.0, 5.0, 6.0, 4.0, 7.0])
        plan = scheme.plan(axis, Points(jnp.array([[1.0], [3.0]])))
        assert_matches_oracle(plan(data), np.array([5.0, 7.0]), rtol=1e-14)

    @pytest.mark.parametrize("scheme", SPLIT_SCHEMES, ids=SPLIT_IDS)
    def test_without_repeats_it_equals_a_strict_axis(self, scheme) -> None:  # type: ignore[no-untyped-def]
        knots, data = _axis_and_data(seed=101)
        targets = Points(jnp.asarray(np.linspace(knots[0], knots[-1], 31))[:, None])
        strict = scheme.plan(Axis(jnp.asarray(knots)), targets)
        allowing = scheme.plan(Axis(jnp.asarray(knots), repeats="allow"), targets)
        assert_matches_oracle(
            allowing(jnp.asarray(data)), strict(jnp.asarray(data)), rtol=1e-12
        )

    def test_extrapolation_holds_a_repeated_end(self) -> None:
        axis = Axis(jnp.array([0.0, 0.0, 1.0, 2.0, 3.0, 3.0]), repeats="allow")
        data = jnp.array([9.0, 0.0, 1.0, 4.0, 9.0, -2.0])
        plan = Pchip().plan(
            axis,
            Points(jnp.array([[-1.0], [3.0], [4.0]])),
            policies=Policies(outside="extrapolate"),
        )
        assert plan(data).tolist() == [9.0, -2.0, -2.0]

    @pytest.mark.slow
    @pytest.mark.parametrize("scheme", SPLIT_SCHEMES, ids=SPLIT_IDS)
    def test_knots_traced_under_vmap_and_finite_gradients(self, scheme) -> None:  # type: ignore[no-untyped-def]
        knots, values = _pieces((5, 4), seed=102)
        nodes = jnp.asarray(np.concatenate(knots))
        data = jnp.asarray(np.concatenate(values))
        targets = jnp.linspace(nodes[0], nodes[-1], 13)[:, None]

        def read(knots: jax.Array, data: jax.Array) -> jax.Array:
            return scheme.fit(Axis(knots, repeats="allow"), data)(targets)

        eager = read(nodes, data)
        batched = jax.vmap(read)(jnp.stack([nodes, nodes]), jnp.stack([data, data]))
        assert_matches_oracle(batched[1], eager, rtol=1e-14)
        gradient = jax.grad(lambda k, y: read(k, y).sum(), argnums=(0, 1))
        knots_gradient, data_gradient = gradient(nodes, data)
        assert bool(jnp.all(jnp.isfinite(knots_gradient)))
        assert bool(jnp.all(jnp.isfinite(data_gradient)))

    @pytest.mark.slow
    def test_cubic_spline_is_still_linear(self) -> None:
        knots, _ = _pieces((5, 2, 4), seed=103)
        axis = Axis(jnp.asarray(np.concatenate(knots)), repeats="allow")
        targets = Points(jnp.asarray(np.linspace(0.0, 4.0, 21))[:, None])
        plan = CubicSpline().plan(axis, targets)
        operator = plan.operator()
        assert_adjoint(
            lambda y: operator.mv(y), plan.adjoint, 11, 21, key=jax.random.key(104)
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("scheme", [Linear(), Pchip()], ids=["linear", "pchip"])
    def test_a_float32_cdf_inverse_with_repeats_matches_float64(self, scheme) -> None:  # type: ignore[no-untyped-def]
        # gauss_flows's HistogramCDF: 1000 samples in 128 bins, counts + 1e-6,
        # whose float32 CDF repeats in the empty tail bins near 1
        samples = np.random.default_rng(105).normal(size=1000)
        edges = np.linspace(samples.min(), samples.max(), 129)
        counts = np.histogram(samples, edges)[0] + 1e-6
        cdf64 = np.concatenate([[0.0], np.cumsum(counts)])
        cdf64 = cdf64 / cdf64[-1]
        cdf32 = cdf64.astype(np.float32)
        assert np.any(np.diff(cdf32) == 0)
        # the inverse at the samples' own CDF values, as the round trip reads it
        levels = np.interp(samples, edges, cdf64).astype(np.float32)
        inverse32 = scheme.fit(
            Axis(jnp.asarray(cdf32), repeats="allow"), jnp.asarray(edges, jnp.float32)
        )(jnp.asarray(levels)[:, None])
        inverse64 = scheme.fit(Axis(jnp.asarray(cdf64)), jnp.asarray(edges))(
            jnp.asarray(levels.astype(np.float64))[:, None]
        )
        assert inverse32.dtype == jnp.float32
        if isinstance(scheme, Linear):
            assert_matches_oracle(inverse32, inverse64, rtol=0.0, atol=1e-5)
            return
        # PCHIP's slopes within two cells of a repeat are a piece's end slopes,
        # where float64 still sees cells 1e-6 wide; elsewhere they agree
        cell = np.searchsorted(cdf32, levels, side="right") - 1
        repeat = np.diff(cdf32) == 0
        near = np.array([repeat[max(k - 2, 0) : k + 3].any() for k in cell])
        assert_matches_oracle(inverse32, inverse64, rtol=0.0, atol=1e-5, where=~near)
        # and the round trip to the samples is no worse than float64's
        error32 = np.abs(np.asarray(inverse32) - samples).max()
        error64 = np.abs(np.asarray(inverse64) - samples).max()
        assert error32 <= error64 + 1e-5


DERIVATIVE_ORACLES = [
    (Pchip(), scipy.interpolate.PchipInterpolator),
    (Akima(), scipy.interpolate.Akima1DInterpolator),
    (CubicSpline(), scipy.interpolate.CubicSpline),
    (
        CubicSpline(bc="natural"),
        lambda x, y: scipy.interpolate.CubicSpline(x, y, bc_type="natural"),
    ),
]


class TestDerivatives:
    """f̂⁽ᵐ⁾ of the series read-outs in closed form (#116)."""

    @pytest.mark.parametrize(
        ("scheme", "oracle"),
        DERIVATIVE_ORACLES,
        ids=["pchip", "akima", "not-a-knot", "natural"],
    )
    @pytest.mark.parametrize("order", [1, 2, 3])
    @pytest.mark.parametrize("descending", [False, True])
    def test_equals_scipy(self, scheme, oracle, order: int, descending: bool) -> None:  # type: ignore[no-untyped-def]
        knots, data = _axis_and_data(seed=110)
        targets = np.linspace(knots[0], knots[-1], 37)
        reference = oracle(knots, data)(targets, order)
        if descending:
            knots, data = knots[::-1], data[::-1]
        field = scheme.fit(Axis(jnp.asarray(knots)), jnp.asarray(data))
        derivative = field.derivative(order=order)(jnp.asarray(targets)[:, None])
        # the m-th derivative scales as h⁻ᵐ, so compare relative to its size
        scale = np.abs(reference).max()
        assert_matches_oracle(derivative, reference, rtol=0.0, atol=1e-12 * scale)

    def test_the_derivative_at_a_knot_is_its_slope(self) -> None:
        axis = Axis(jnp.array([0.0, 1.0, 2.0, 4.0]))
        data = jnp.array([0.0, 1.0, 1.0, 3.0])
        field = Pchip().fit(axis, data)
        slopes = field.plan(Points(jnp.zeros((1, 1)))).fit.apply(data)[4:]
        knots = einx.id("node -> node 1", axis.values)
        assert field.derivative()(knots).tolist() == slopes.tolist()

    def test_a_cubic_has_constant_third_and_zero_fourth_derivative(self) -> None:
        axis = Axis(jnp.linspace(0.0, 3.0, 7))
        field = CubicSpline().fit(axis, axis.values**3)
        targets = jnp.array([[0.4], [1.7], [2.9]])
        assert_matches_oracle(
            field.derivative(order=3)(targets), jnp.full(3, 6.0), rtol=1e-12
        )
        assert field.derivative(order=4)(targets).tolist() == [0.0, 0.0, 0.0]

    @pytest.mark.slow
    def test_a_held_repeated_end_has_zero_slope(self) -> None:
        axis = Axis(jnp.array([0.0, 1.0, 2.0, 3.0, 3.0]), repeats="allow")
        field = Pchip().fit(
            axis,
            jnp.array([0.0, 1.0, 3.0, 4.0, 9.0]),
            policies=Policies(outside="extrapolate"),
        )
        slopes = field.derivative()(jnp.array([[3.0], [3.5]]))
        assert slopes.tolist() == [0.0, 0.0]

    def test_steffen_is_its_own_slope_at_the_knots(self) -> None:
        knots, data = _axis_and_data(seed=111)
        axis = Axis(jnp.asarray(knots))
        field = Steffen().fit(axis, jnp.asarray(data))
        slopes = field.plan(Points(jnp.zeros((1, 1)))).fit.apply(jnp.asarray(data))
        derivative = field.derivative()(jnp.asarray(knots)[:, None])
        assert_matches_oracle(derivative, slopes[knots.size :], rtol=1e-13)

    @pytest.mark.parametrize("scheme", [Pchip(), Steffen()], ids=["pchip", "steffen"])
    def test_monotone_data_give_a_non_negative_derivative(self, scheme) -> None:  # type: ignore[no-untyped-def]
        rng = np.random.default_rng(112)
        knots = np.cumsum(rng.uniform(0.2, 1.5, 15))
        # increasing, with flat steps
        data = np.cumsum(np.where(rng.random(15) < 0.3, 0.0, rng.uniform(0, 2, 15)))
        field = scheme.fit(Axis(jnp.asarray(knots)), jnp.asarray(data))
        targets = jnp.linspace(knots[0], knots[-1], 401)[:, None]
        slopes = field.derivative()(targets)
        # flat steps give zero up to rounding, ±1e-17 here
        assert bool(jnp.all(slopes >= -1e-12 * jnp.max(slopes)))

    @pytest.mark.parametrize(
        "scheme", [Pchip(), CubicSpline()], ids=["pchip", "not-a-knot"]
    )
    def test_equals_autodiff_of_the_read_out(self, scheme) -> None:  # type: ignore[no-untyped-def]
        # what gauss_flows took as the density: jax.grad of the CDF read-out
        knots, data = _axis_and_data(seed=113)
        field = scheme.fit(
            Axis(jnp.asarray(knots)),
            jnp.asarray(data),
            policies=Policies(outside="extrapolate"),
        )
        targets = jnp.asarray(np.linspace(knots[0] - 0.5, knots[-1] + 0.5, 23))

        def read(target: jax.Array) -> jax.Array:
            return field(target[None, None])[0]

        autodiff = jax.vmap(jax.grad(read))(targets)
        assert_matches_oracle(
            field.derivative()(targets[:, None]), autodiff, rtol=1e-12, atol=1e-12
        )

    @pytest.mark.slow
    def test_jit_and_vmap_agree(self) -> None:
        knots, _ = _axis_and_data(seed=114)
        axis = Axis(jnp.asarray(knots))
        targets = jnp.asarray(np.linspace(knots[0], knots[-1], 9))[:, None]

        def density(values: jax.Array) -> jax.Array:
            return Pchip().fit(axis, values).derivative()(targets)

        batch = jax.random.normal(jax.random.key(115), (3, knots.size))
        assert_traces(density, batch, rtol=1e-12)

    @pytest.mark.parametrize("bc", ["not-a-knot"])
    def test_spline_derivative_dot_product(self, bc: str) -> None:
        knots, _ = _axis_and_data(seed=116)
        targets = Points(jnp.asarray(np.linspace(knots[0], knots[-1], 15))[:, None])
        plan = CubicSpline(bc=bc).plan(Axis(jnp.asarray(knots)), targets).derivative(0)
        operator = plan.operator()
        assert_adjoint(
            lambda y: operator.mv(y), plan.adjoint, 11, 15, key=jax.random.key(117)
        )
