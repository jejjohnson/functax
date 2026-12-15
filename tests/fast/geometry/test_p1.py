"""Tests for the P1 element matrices and interpolation of `functax.geometry`. The
fast tier: closed forms on one triangle, exactness on linear functions, the
identities on an icosphere and the namespace contract, each well under a second.
"""

from __future__ import annotations

import inspect
import math

import einx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _harness import assert_matches_oracle

from functax import GeometryError
from functax.geometry import (
    icosphere,
    mesh_vertex_areas,
    p1_interpolation,
    p1_matrices,
)


def _dense(rows: np.ndarray, cols: np.ndarray, values: np.ndarray, size: int):
    matrix = np.zeros((size, size))
    np.add.at(matrix, (rows, cols), np.asarray(values, dtype=np.float64))
    return matrix


def _square_mesh(cells: int) -> tuple[np.ndarray, np.ndarray]:
    """The unit square cut into 2 · cells² triangles."""
    axis = np.linspace(0.0, 1.0, cells + 1)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    vertices = einx.id("dim row col -> (row col) dim", np.stack([x, y]))
    node = einx.id("(row col) -> row col", np.arange((cells + 1) ** 2), row=cells + 1)
    lower = np.stack([node[:-1, :-1], node[1:, :-1], node[1:, 1:]])
    upper = np.stack([node[:-1, :-1], node[1:, 1:], node[:-1, 1:]])
    triangles = np.concatenate(
        [
            einx.id("corner row col -> (row col) corner", lower),
            einx.id("corner row col -> (row col) corner", upper),
        ]
    )
    return vertices, triangles


class TestP1Matrices:
    def test_the_unit_right_triangle(self) -> None:
        vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        mass, rows, cols, values = p1_matrices(vertices, np.array([[0, 1, 2]]))
        assert_matches_oracle(mass, np.full(3, 1 / 6), rtol=0, atol=1e-15)
        expected = np.array([[1.0, -0.5, -0.5], [-0.5, 0.5, 0.0], [-0.5, 0.0, 0.5]])
        assert_matches_oracle(
            _dense(rows, cols, values, 3), expected, rtol=0, atol=1e-15
        )

    def test_numpy_in_gives_numpy_out_and_keeps_float32(self) -> None:
        vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        mass, rows, cols, values = p1_matrices(vertices, np.array([[0, 1, 2]]))
        assert isinstance(mass, np.ndarray) and isinstance(values, np.ndarray)
        assert mass.dtype == values.dtype == np.float32
        assert isinstance(rows, np.ndarray) and isinstance(cols, np.ndarray)
        assert rows.shape == cols.shape == values.shape == (9,)

    @pytest.mark.slow
    def test_the_icosphere_identities(self) -> None:
        vertices, triangles = icosphere(3)
        mass, rows, cols, values = p1_matrices(vertices, triangles)
        assert isinstance(mass, jax.Array) and isinstance(values, jax.Array)
        size = vertices.shape[0]
        stiffness = _dense(rows, cols, values, size)
        scale = np.abs(stiffness).max()
        # symmetric, with the constants in the null space
        transpose = einx.id("row col -> col row", stiffness)
        assert_matches_oracle(stiffness, transpose, rtol=0, atol=1e-5 * scale)
        row_sums = einx.sum("row [col]", stiffness)
        assert_matches_oracle(row_sums, np.zeros(size), rtol=0, atol=1e-4 * scale)
        # positive semidefinite
        assert np.linalg.eigvalsh(0.5 * (stiffness + transpose)).min() > -1e-4 * scale
        # the mass is the lumped vertex areas
        assert_matches_oracle(
            mass, mesh_vertex_areas(vertices, triangles), rtol=1e-5, atol=0
        )

    def test_the_off_diagonal_is_the_cotangent_weight(self) -> None:
        # two triangles sharing the edge (0, 2) of the unit square: the angles
        # opposite it are both π/2, so G_02 = −½ (cot + cot) = 0, and the edge
        # (0, 1) sees one angle of π/4, so G_01 = −½
        vertices, triangles = _square_mesh(1)
        _, rows, cols, values = p1_matrices(vertices, triangles)
        stiffness = _dense(rows, cols, values, 4)
        corner, across = 0, 3
        assert math.isclose(stiffness[corner, across], 0.0, abs_tol=1e-15)
        assert math.isclose(stiffness[0, 1], -0.5, abs_tol=1e-15)

    def test_it_traces_through_the_vertices(self) -> None:
        vertices, triangles = icosphere(1)
        host_triangles = np.asarray(triangles)

        def total(points):
            _, _, _, values = p1_matrices(points, host_triangles)
            return jnp.sum(values**2)

        gradient = jax.grad(total)(vertices)
        assert gradient.shape == vertices.shape
        assert bool(jnp.all(jnp.isfinite(gradient)))
        jitted = jax.jit(lambda points: p1_matrices(points, host_triangles)[3])
        eager = p1_matrices(vertices, host_triangles)[3]
        assert_matches_oracle(jitted(vertices), eager, rtol=1e-6, atol=1e-6)

    def test_validation(self) -> None:
        vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        with pytest.raises(GeometryError, match="'vertices' must have shape"):
            p1_matrices(np.zeros((3, 4)), np.array([[0, 1, 2]]))
        with pytest.raises(GeometryError, match="'triangles' indices must lie"):
            p1_matrices(vertices, np.array([[0, 1, 3]]))
        # unwrapped: the type hook would reject the float indices first
        with pytest.raises(GeometryError, match="'triangles' must hold integer"):
            inspect.unwrap(p1_matrices)(vertices, np.array([[0.0, 1.0, 2.0]]))
        with pytest.raises(GeometryError, match="zero area"):
            p1_matrices(
                np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), np.array([[0, 1, 2]])
            )
        with pytest.raises(GeometryError, match="concrete host integers"):
            jax.jit(lambda corners: p1_matrices(jnp.asarray(vertices), corners)[0])(
                jnp.array([[0, 1, 2]])
            )


class TestP1Interpolation:
    def test_a_linear_function_is_reproduced_on_a_planar_mesh(self) -> None:
        vertices, triangles = _square_mesh(4)
        points = np.random.default_rng(0).uniform(size=(100, 2))
        vertex, weight = p1_interpolation(vertices, triangles, points)
        assert isinstance(vertex, np.ndarray) and isinstance(weight, np.ndarray)
        assert vertex.shape == weight.shape == (100, 3)
        assert weight.min() >= -1e-8
        total = einx.sum("point [corner]", weight)
        assert_matches_oracle(total, np.ones(100), rtol=0, atol=1e-12)

        def linear(xy):
            return 2.0 * xy[:, 0] - 3.0 * xy[:, 1] + 0.5

        interpolated = einx.sum("point [corner]", weight * linear(vertices)[vertex])
        assert_matches_oracle(interpolated, linear(points), rtol=0, atol=1e-12)

    def test_a_point_on_a_sphere_mesh_is_projected_along_its_ray(self) -> None:
        vertices, triangles = icosphere(2)
        rng = np.random.default_rng(1)
        directions = rng.normal(size=(50, 3))
        length = np.sqrt(einx.sum("point [dim]", directions**2))
        directions = einx.divide("point dim, point -> point dim", directions, length)
        radii = rng.uniform(0.5, 2.0, size=(50, 1))
        vertex, weight = p1_interpolation(
            vertices, triangles, jnp.asarray(radii * directions)
        )
        assert isinstance(weight, jax.Array)
        weight = np.asarray(weight, dtype=np.float64)
        assert weight.min() >= -1e-5
        # the interpolated position lies on the ray through the point
        position = einx.dot(
            "point corner, point corner dim -> point dim",
            weight,
            np.asarray(vertices)[vertex],
        )
        length = np.sqrt(einx.sum("point [dim]", position**2))
        unit = einx.divide("point dim, point -> point dim", position, length)
        assert_matches_oracle(unit, directions, rtol=0, atol=1e-5)

    def test_a_vertex_gets_weight_one(self) -> None:
        vertices, triangles = _square_mesh(2)
        vertex, weight = p1_interpolation(vertices, triangles, vertices[[4]])
        assert vertex[0, int(np.argmax(weight[0]))] == 4
        assert math.isclose(float(weight.max()), 1.0, abs_tol=1e-12)

    def test_a_given_triangle_index_allows_traced_points(self) -> None:
        vertices, triangles = _square_mesh(2)
        points = np.random.default_rng(2).uniform(size=(10, 2))
        vertex, weight = p1_interpolation(vertices, triangles, points)
        index = np.array(
            [
                int(
                    np.flatnonzero(
                        einx.all(
                            "triangle [corner]", np.sort(triangles) == np.sort(row)
                        )
                    )[0]
                )
                for row in vertex
            ]
        )

        def weights(traced_points):
            return p1_interpolation(
                jnp.asarray(vertices), triangles, traced_points, triangle_index=index
            )[1]

        assert_matches_oracle(
            jax.jit(weights)(jnp.asarray(points)), weight, rtol=1e-5, atol=1e-6
        )

    def test_no_points_give_empty_outputs(self) -> None:
        vertices, triangles = _square_mesh(1)
        vertex, weight = p1_interpolation(vertices, triangles, np.zeros((0, 2)))
        assert vertex.shape == weight.shape == (0, 3)

    def test_validation(self) -> None:
        vertices, triangles = _square_mesh(1)
        with pytest.raises(GeometryError, match="does not lie on the mesh"):
            p1_interpolation(vertices, triangles, np.array([[2.0, 2.0]]))
        # unwrapped: the type hook would reject the mismatched dimension first
        with pytest.raises(GeometryError, match="'points' must have shape"):
            inspect.unwrap(p1_interpolation)(vertices, triangles, np.zeros((2, 3)))
        with pytest.raises(GeometryError, match="'triangle_index' must lie"):
            p1_interpolation(
                vertices, triangles, np.zeros((1, 2)), triangle_index=np.array([5])
            )
        # an open sheet in 3-D is not star-shaped about its centroid
        sheet = np.zeros((4, 3))
        sheet[:, :2] = vertices
        with pytest.raises(GeometryError, match="not star-shaped"):
            p1_interpolation(sheet, triangles, np.array([[0.2, 0.2, 0.0]]))
        with pytest.raises(GeometryError, match="needs concrete"):
            jax.jit(
                lambda points: p1_interpolation(
                    jnp.asarray(vertices), triangles, points
                )[1]
            )(jnp.zeros((1, 2)))
