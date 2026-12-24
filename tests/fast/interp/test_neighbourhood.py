"""Tests for `InverseDistance`: the JSON round trip and validation of the fields,
geometries, policies and units, and the reuse of the source tree. The fast tier:
each well under a second.
"""

from __future__ import annotations

import gc
import json

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.spatial

from functax import GeometryError, PolicyError, ValidationError
from functax._src.interp import _neighbourhood
from functax._src.interp._neighbourhood import nearest_sources
from functax.geometry import Axis, Points
from functax.interp import InverseDistance, Policies, Scheme


RNG = np.random.default_rng(35)


SOURCE_XY = RNG.uniform(0.0, 10.0, (60, 2))


TARGET_XY = RNG.uniform(-1.0, 11.0, (25, 2))


def test_round_trips_through_json() -> None:
    scheme = InverseDistance(k=4, power=1, radius=2.5, floor=1e-9)
    text = json.dumps(scheme.get_config(), allow_nan=False)
    assert Scheme.from_config(json.loads(text)) == scheme


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"k": 0}, "k"),
        ({"k": True}, "k"),
        ({"power": -1.0}, "power"),
        ({"power": float("inf")}, "power"),
        ({"radius": 0.0}, "radius"),
        ({"floor": 0.0}, "floor"),
        ({"floor": float("nan")}, "floor"),
    ],
)
def test_rejects_a_bad_field(kwargs: dict, field: str) -> None:
    with pytest.raises(ValidationError, match=f"'{field}'"):
        InverseDistance(**kwargs)


def test_rejects_bad_geometry_and_policies() -> None:
    scheme = InverseDistance()
    with pytest.raises(GeometryError, match="'source' must be Points"):
        scheme.plan(Axis(jnp.arange(3.0)), Points(TARGET_XY))
    with pytest.raises(GeometryError, match="'geodesic'"):
        scheme.plan(Points(SOURCE_XY, metric="geodesic"), Points(TARGET_XY))
    with pytest.raises(GeometryError, match="share a metric"):
        scheme.plan(Points(SOURCE_XY), Points(TARGET_XY, metric="chord"))
    with pytest.raises(GeometryError, match="coordinates per point"):
        scheme.plan(Points(SOURCE_XY), Points(TARGET_XY[:, :1]))
    with pytest.raises(GeometryError, match="'target' must be"):
        scheme.plan(Points(SOURCE_XY), TARGET_XY)
    with pytest.raises(ValidationError, match="'unit'"):
        scheme.plan(
            Points(SOURCE_XY, metric="chord"), Points(TARGET_XY, metric="chord")
        )
    with pytest.raises(PolicyError, match="outside='nan' or 'raise'"):
        scheme.plan(
            Points(SOURCE_XY), Points(TARGET_XY), policies=Policies(outside="clamp")
        )


def test_geodesic_needs_a_unit() -> None:
    points = Points(jnp.zeros((2, 2)), metric="geodesic")
    with pytest.raises(ValidationError, match="for the 'geodesic' metric"):
        InverseDistance(k=1).plan(points, points)


class TestSourceTree:
    """Plans on one set of sources share the last k-d tree (#241)."""

    @staticmethod
    def _count_trees(monkeypatch: pytest.MonkeyPatch) -> list[int]:
        built: list[int] = []
        tree_type = scipy.spatial.cKDTree

        def counted(points: np.ndarray) -> scipy.spatial.cKDTree:
            built.append(len(points))
            return tree_type(points)

        monkeypatch.setattr(scipy.spatial, "cKDTree", counted)
        return built

    def test_blocks_of_targets_build_one_tree(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built = self._count_trees(monkeypatch)
        rng = np.random.default_rng(0)
        sources = jnp.asarray(rng.uniform(size=(12, 2)))
        targets = jnp.asarray(rng.uniform(size=(6, 2)))
        whole, _ = nearest_sources(sources, targets, None, 3, None)
        halves = [
            nearest_sources(sources, block, None, 3, None)[0]
            for block in (targets[:3], targets[3:])
        ]
        assert built == [12]
        np.testing.assert_array_equal(whole, np.concatenate(halves))

    def test_other_sources_or_another_mask_build_their_own(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built = self._count_trees(monkeypatch)
        sources = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0]])
        target = jnp.asarray([[0.1, 0.0]])
        mask = jnp.asarray([False, True, True])
        everything, _ = nearest_sources(sources, target, None, 1, None)
        masked, _ = nearest_sources(sources, target, mask, 1, None)
        moved, _ = nearest_sources(sources[::-1], target, None, 1, None)
        assert built == [3, 2, 3]
        assert [int(i[0, 0]) for i in (everything, masked, moved)] == [0, 1, 2]

    def test_the_tree_goes_with_its_sources(self) -> None:
        sources = jnp.asarray(np.random.default_rng(1).uniform(size=(5, 2)))
        nearest_sources(sources, sources, None, 1, None)
        assert _neighbourhood._last_tree is not None
        del sources
        gc.collect()
        assert _neighbourhood._last_tree is None
