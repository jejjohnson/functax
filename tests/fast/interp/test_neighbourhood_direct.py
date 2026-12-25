"""Tests for `inverse_distance_direct`: agreement with `InverseDistance`, targets with
no neighbour or on a source, and its input checks.
"""

from __future__ import annotations

import inspect

import jax.numpy as jnp
import numpy as np
import pytest

from functax import ValidationError
from functax.geometry import Points
from functax.interp import InverseDistance, inverse_distance_direct
from tests._harness import assert_matches_oracle


SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


def _scattered(
    seed: int, n_dim: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sources in a unit box, two fields, targets (some outside) and a mask."""
    rng = np.random.default_rng(seed)
    sources = rng.uniform(size=(60, n_dim))
    fields = rng.normal(size=(2, 60))
    targets = rng.uniform(-0.3, 1.3, size=(40, n_dim))
    # one target on a source, one that is missing
    targets[0] = sources[3]
    targets[1, 0] = np.nan
    valid = rng.uniform(size=60) > 0.3
    valid[3] = True
    return sources, fields, targets, valid


@pytest.mark.parametrize(
    ("k", "power", "radius"),
    [(1, 2.0, None), (8, 2.0, None), (8, 0.0, 0.2), (5, 3.5, 0.15), (99, 1.0, None)],
)
def test_it_agrees_with_the_plan(k: int, power: float, radius: float | None) -> None:
    sources, fields, targets, valid = _scattered(0)
    values, nearest = inverse_distance_direct(
        sources, fields, targets, k=k, power=power, radius=radius, valid=valid
    )
    scheme = InverseDistance(k=k, power=power, radius=radius)
    plan = scheme.plan(
        Points(jnp.asarray(sources), valid=jnp.asarray(valid)),
        Points(jnp.asarray(targets)),
    )
    expected = np.asarray(plan(jnp.asarray(fields)))
    assert values.shape == (2, 40)
    assert_matches_oracle(values, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(np.isfinite(nearest), np.asarray(plan.valid))


def test_it_agrees_in_three_dimensions() -> None:
    sources, fields, targets, _ = _scattered(1, n_dim=3)
    values, _ = inverse_distance_direct(sources, fields[0], targets, k=4)
    plan = InverseDistance(k=4).plan(
        Points(jnp.asarray(sources)), Points(jnp.asarray(targets))
    )
    expected = np.asarray(plan(jnp.asarray(fields[0])))
    assert_matches_oracle(values, expected, rtol=1e-12, atol=1e-12)


def test_the_nearest_distance_skips_masked_sources() -> None:
    sources, fields, targets, valid = _scattered(2)
    _, nearest = inverse_distance_direct(sources, fields, targets, valid=valid)
    offsets = sources[valid][None] - targets[:, None]
    # the missing target has no neighbour
    brute_force = np.nan_to_num(
        np.linalg.norm(offsets, axis=-1).min(axis=1), nan=np.inf
    )
    np.testing.assert_allclose(nearest, brute_force, rtol=1e-12, atol=1e-15)


def test_a_target_on_a_source_takes_its_value() -> None:
    values, nearest = inverse_distance_direct(SQUARE, np.arange(4.0), SQUARE)
    assert_matches_oracle(values, np.arange(4.0), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(nearest, np.zeros(4))


def test_a_target_without_a_neighbour_is_nan() -> None:
    targets = np.array([[0.1, 0.0], [9.0, 9.0]])
    values, nearest = inverse_distance_direct(
        SQUARE, np.arange(4.0), targets, radius=0.5
    )
    np.testing.assert_array_equal(np.isnan(values), [False, True])
    assert nearest[1] == np.inf
    # the radius is exclusive, as in `InverseDistance`
    at_the_radius, _ = inverse_distance_direct(
        SQUARE[:1], np.ones(1), np.array([[0.5, 0.0]]), radius=0.5
    )
    assert np.isnan(at_the_radius).all()
    # no real source at all
    values, nearest = inverse_distance_direct(
        SQUARE, np.arange(4.0), targets, valid=np.zeros(4, dtype=bool)
    )
    assert np.isnan(values).all()
    assert np.isinf(nearest).all()


@pytest.mark.parametrize("power", [30.0, 400.0])
def test_a_large_power_takes_the_nearest_source(power: float) -> None:
    targets = np.array([[0.1, 0.05], [1e-9, 0.0]])
    values, _ = inverse_distance_direct(
        SQUARE, np.arange(4.0) + 1, targets, power=power
    )
    assert_matches_oracle(values, np.ones(2), rtol=1e-12)


def test_a_nan_sample_reaches_only_the_targets_that_read_it() -> None:
    y = np.array([np.nan, 1.0, 2.0, 3.0])
    targets = np.array([[0.1, 0.0], [0.9, 1.0]])
    values, _ = inverse_distance_direct(SQUARE, y, targets, k=1)
    np.testing.assert_array_equal(values, [np.nan, 3.0])


def test_empty_targets_and_integer_input() -> None:
    values, nearest = inverse_distance_direct(SQUARE, np.ones((3, 4)), np.empty((0, 2)))
    assert values.shape == (3, 0)
    assert nearest.shape == (0,)
    values, _ = inverse_distance_direct(
        SQUARE.astype(int), np.array([1, 2, 3, 4], dtype=np.int16), [[1, 0]], k=1
    )
    assert values.dtype == np.float64
    assert values.tolist() == [2.0]


def test_more_threads_give_the_same_values() -> None:
    sources, fields, targets, _ = _scattered(3)
    one, _ = inverse_distance_direct(sources, fields, targets)
    two, _ = inverse_distance_direct(sources, fields, targets, workers=2)
    np.testing.assert_array_equal(one, two)


@pytest.mark.parametrize(
    ("sources", "y", "targets", "options", "match"),
    [
        (np.ones(4), np.ones(4), SQUARE, {}, "'sources'"),
        (SQUARE, np.ones(4), np.ones((2, 3)), {}, "'targets'"),
        (SQUARE, np.ones(5), SQUARE, {}, "'y'"),
        (SQUARE, np.ones(4, dtype=complex), SQUARE, {}, "'y'"),
        (np.full((4, 2), np.nan), np.ones(4), SQUARE, {}, "finite"),
        (SQUARE, np.ones(4), SQUARE, {"valid": np.ones(4)}, "'valid'"),
        (SQUARE, np.ones(4), SQUARE, {"k": 0}, "'k'"),
        (SQUARE, np.ones(4), SQUARE, {"power": -1.0}, "'power'"),
        (SQUARE, np.ones(4), SQUARE, {"radius": 0.0}, "'radius'"),
        (SQUARE, np.ones(4), SQUARE, {"floor": 0.0}, "'floor'"),
    ],
)
def test_it_validates(sources, y, targets, options, match) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError, match=match):
        inspect.unwrap(inverse_distance_direct)(sources, y, targets, **options)
