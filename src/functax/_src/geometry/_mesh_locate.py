"""P1 interpolation on a triangle mesh: point location and barycentric weights.

A point s in a triangle with corners x₀, x₁, x₂ is s = ∑_i w_i x_i with
barycentric weights w_i ≥ 0 that sum to one, and the piecewise-linear (P1)
interpolant of vertex values is ∑_i w_i f(x_i). Finding the triangle of each
point runs on the host with NumPy; the weights are computed in the namespace
of the vertices and trace through them.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

from collections.abc import Iterator
from typing import Any

import einx
import numpy as np
from jaxtyping import ArrayLike, Float, Int

from functax._src._backend import is_tracer, namespace
from functax._src.geometry._mesh import _host_triangles, _mesh_coordinates
from functax.exceptions import GeometryError


__all__ = ["p1_interpolation"]


# Points located per block: block size × triangles stays below this.
_LOCATE_BLOCK_ENTRIES = 1 << 22
# Barycentric slack for points on edges and vertices.
_INSIDE_TOLERANCE = 1e-8


def p1_interpolation(
    vertices: Float[ArrayLike, "vertex dim"],
    triangles: Int[ArrayLike, "triangle 3"],
    points: Float[ArrayLike, "point dim"],
    *,
    triangle_index: Int[ArrayLike, " point"] | None = None,
) -> tuple[Int[np.ndarray, "point 3"], Float[Any, "point 3"]]:
    """The three vertices and barycentric weights of each point on a mesh.

    Point k lies in a triangle with corners ``vertex[k]``, and its weights
    ``weight[k]`` are its barycentric coordinates there, so the P1 interpolant
    of vertex values f is

        (A f)_k = ∑_i ψ_i(s_k) f_i = ∑_{c=0}^{2} weight[k, c] · f[vertex[k, c]]

    with ψ_i the hat function of vertex i. A is the matrix with three entries
    per row, ``weight[k, c]`` at (k, ``vertex[k, c]``).

    How the triangle of each point is found, on the host:

    - **A planar mesh** (D = 2): the triangle that contains the point, by the
      barycentric test. A point outside every triangle is an error.
    - **A surface mesh** (D = 3) that is star-shaped about the centroid of its
      vertices (a sphere, an icosphere), with consistently oriented triangles:
      the triangle hit by the ray from the centroid through the point. The
      weights are taken where the ray meets the triangle, so the point is
      projected radially onto the mesh.
    - **Any other surface mesh** needs ``triangle_index``.

    With ``triangle_index`` nothing is located, and the weights are those of
    the orthogonal projection of each point onto the plane of its triangle;
    ``vertices`` and ``points`` may then be traced.

    Algorithm:
        1. Find the triangle of each point, unless ``triangle_index`` gives it.
        2. On a located surface mesh, move each point along its ray onto the
           plane of its triangle.
        3. Solve the 2 × 2 system of the triangle's two edges for the weights.

    Args:
        vertices: The vertex positions, (V, 2) or (V, 3), NumPy or JAX.
        triangles: Vertex indices, three per triangle, concrete host integers.
        points: The points s_k, (n, D); concrete unless ``triangle_index`` is
            given.
        triangle_index: The triangle of each point, (n,), concrete host
            integers.

    Returns:
        ``(vertex, weight)``: the corners of each point's triangle as host
        integers, (n, 3), and the weights, (n, 3), in the namespace and dtype
        of ``vertices``.

    Raises:
        GeometryError: If a shape or index is wrong, ``triangles`` is traced,
            ``vertices`` or ``points`` are traced without ``triangle_index``, a
            point is not on the mesh, or a surface mesh is not star-shaped
            about its centroid and ``triangle_index`` is missing.

    Examples:
        A point in the lower triangle of the unit square; a linear function
        is reproduced exactly:

        >>> import numpy as np
        >>> from functax.geometry import p1_interpolation
        >>> vertices = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        >>> triangles = np.array([[0, 1, 2], [0, 2, 3]])
        >>> points = np.array([[0.5, 0.25]])
        >>> vertex, weight = p1_interpolation(vertices, triangles, points)
        >>> vertex.tolist(), weight.tolist()
        ([[0, 1, 2]], [[0.5, 0.25, 0.25]])
        >>> linear = 2.0 * vertices[:, 0] - vertices[:, 1] + 1.0
        >>> float(np.sum(weight * linear[vertex]))
        1.75

        On an icosphere a point off the surface is projected along its ray:

        >>> import jax.numpy as jnp
        >>> from functax.geometry import icosphere
        >>> vertices, triangles = icosphere(2)
        >>> vertex, weight = p1_interpolation(
        ...     vertices, triangles, jnp.array([[0.0, 0.0, 3.0]])
        ... )
        >>> vertex.shape, round(float(weight.sum()), 6)
        ((1, 3), 1.0)

        A point off a planar mesh is rejected:

        >>> outside = np.array([[2.0, 2.0]])
        >>> p1_interpolation(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        ...     np.array([[0, 1, 2]]),
        ...     outside,
        ... )
        Traceback (most recent call last):
        ...
        GeometryError: point 0 does not lie on the mesh (1 such points in this block)
    """
    coordinates = _mesh_coordinates(vertices)
    xp = namespace(coordinates, points)
    coordinates = xp.asarray(coordinates)
    n_vertices, n_dim = coordinates.shape
    corners = _host_triangles(triangles, n_vertices)
    locations = xp.asarray(points, dtype=coordinates.dtype)
    if locations.ndim != 2 or locations.shape[1] != n_dim:
        msg = (
            f"'points' must have shape (n, {n_dim}) like 'vertices', "
            f"got {locations.shape}"
        )
        raise GeometryError(msg)
    n_points = locations.shape[0]
    if n_points == 0:
        return np.zeros((0, 3), dtype=np.int64), xp.zeros((0, 3), coordinates.dtype)
    centre = None
    if triangle_index is None:
        if is_tracer(coordinates) or is_tracer(locations):
            msg = (
                "finding the triangle of each point needs concrete 'vertices' and "
                "'points'; pass 'triangle_index' to use traced values"
            )
            raise GeometryError(msg)
        host_vertices = np.asarray(coordinates, dtype=np.float64)
        host_points = np.asarray(locations, dtype=np.float64)
        if n_dim == 2:
            index = _locate_planar(host_vertices, corners, host_points)
        else:
            index = _locate_radial(host_vertices, corners, host_points)
            # c = (1/V) ∑_v x_v, the vertex centroid
            centre = einx.mean("[vertex] dim", coordinates)
    else:
        if is_tracer(triangle_index):
            msg = "'triangle_index' must be concrete host integers, got a traced array"
            raise GeometryError(msg)
        index = np.asarray(triangle_index)
        if index.shape != (n_points,) or not np.issubdtype(index.dtype, np.integer):
            msg = (
                f"'triangle_index' must be {n_points} integers, got shape "
                f"{index.shape} and dtype {index.dtype}"
            )
            raise GeometryError(msg)
        if index.min() < 0 or index.max() >= corners.shape[0]:
            msg = (
                f"'triangle_index' must lie in [0, {corners.shape[0] - 1}], "
                f"got [{index.min()}, {index.max()}]"
            )
            raise GeometryError(msg)
    vertex = corners[index]
    corner_points = coordinates[vertex]
    if centre is not None:
        locations = _radial_projection(corner_points, locations, centre)
    weight = _barycentric(corner_points, locations)
    return vertex, weight


# --- geometry, in the namespace of the vertices -------------------------------


def _barycentric(
    corner_points: Float[Any, "point 3 dim"], points: Float[Any, "point dim"]
) -> Float[Any, "point 3"]:
    """Barycentric weights of each point's projection onto its triangle's plane.

    With s = x₀ + u (x₁ − x₀) + v (x₂ − x₀) the weights are (1 − u − v, u, v),
    and (u, v) solves the 2 × 2 normal equations of the two edges.
    """
    xp = namespace(corner_points, points)
    origin = corner_points[:, 0]
    # x₁ − x₀ and x₂ − x₀
    first = corner_points[:, 1] - origin
    second = corner_points[:, 2] - origin
    # s − x₀
    offset = points - origin
    # g = [x₁ − x₀, x₂ − x₀]ᵀ [x₁ − x₀, x₂ − x₀]
    gram_ff = einx.dot("point dim, point dim -> point", first, first)
    gram_fs = einx.dot("point dim, point dim -> point", first, second)
    gram_ss = einx.dot("point dim, point dim -> point", second, second)
    # r = [x₁ − x₀, x₂ − x₀]ᵀ (s − x₀)
    rhs_f = einx.dot("point dim, point dim -> point", first, offset)
    rhs_s = einx.dot("point dim, point dim -> point", second, offset)
    # det g = g₀₀ g₁₁ − g₀₁²
    determinant = gram_ff * gram_ss - gram_fs**2
    # u = (g₁₁ r₀ − g₀₁ r₁) / det g
    bary_u = (gram_ss * rhs_f - gram_fs * rhs_s) / determinant
    # v = (g₀₀ r₁ − g₀₁ r₀) / det g
    bary_v = (gram_ff * rhs_s - gram_fs * rhs_f) / determinant
    # 1 − u − v
    bary_first = 1.0 - bary_u - bary_v
    stacked = xp.stack([bary_first, bary_u, bary_v])
    return einx.id("corner point -> point corner", stacked)


def _radial_projection(
    corner_points: Float[Any, "point 3 dim"],
    points: Float[Any, "point dim"],
    centre: Float[Any, " dim"],
) -> Float[Any, "point dim"]:
    """Where the ray from the centre through each point meets its triangle's plane.

    c + τ (s − c), with τ = nᵀ (x₀ − c) / (nᵀ (s − c)) and n the normal.
    """
    xp = namespace(corner_points, points)
    # x₁ − x₀ and x₂ − x₀
    first = corner_points[:, 1] - corner_points[:, 0]
    second = corner_points[:, 2] - corner_points[:, 0]
    # n = (x₁ − x₀) × (x₂ − x₀)
    normal = xp.cross(first, second)
    # s − c
    direction = points - centre
    # x₀ − c
    origin_offset = corner_points[:, 0] - centre
    # nᵀ (x₀ − c) and nᵀ (s − c)
    numerator = einx.dot("point dim, point dim -> point", normal, origin_offset)
    denominator = einx.dot("point dim, point dim -> point", normal, direction)
    # τ = nᵀ (x₀ − c) / (nᵀ (s − c))
    ray_parameter = numerator / denominator
    # c + τ (s − c)
    step = einx.multiply("point, point dim -> point dim", ray_parameter, direction)
    return centre + step


# --- point location, on the host ----------------------------------------------


def _blocks(n_points: int, n_triangles: int) -> Iterator[slice]:
    """Slices of the points, small enough that block × triangles fits the budget."""
    size = max(1, _LOCATE_BLOCK_ENTRIES // max(n_triangles, 1))
    for start in range(0, n_points, size):
        yield slice(start, min(start + size, n_points))


def _pick(
    score: Float[np.ndarray, "block triangle"], offset: int
) -> Int[np.ndarray, " block"]:
    """The triangle of each point: the largest minimum barycentric coordinate.

    Raises:
        GeometryError: If a point is outside every triangle.
    """
    best = einx.argmax("block [triangle] -> block", score)
    best_score = einx.get_at("block [triangle], block -> block", score, best)
    outside = np.flatnonzero(~(best_score >= -_INSIDE_TOLERANCE))
    if outside.size:
        msg = (
            f"point {offset + int(outside[0])} does not lie on the mesh "
            f"({outside.size} such points in this block)"
        )
        raise GeometryError(msg)
    return best


def _locate_planar(
    vertices: Float[np.ndarray, "vertex 2"],
    corners: Int[np.ndarray, "triangle 3"],
    points: Float[np.ndarray, "point 2"],
) -> Int[np.ndarray, " point"]:
    """The triangle of each point of a planar mesh, by the barycentric test.

    With s = x₀ + u (x₁ − x₀) + v (x₂ − x₀), the score of a triangle is
    min(u, v, 1 − u − v), non-negative inside it.
    """
    origin = vertices[corners[:, 0]]
    # x₁ − x₀ and x₂ − x₀
    first = vertices[corners[:, 1]] - origin
    second = vertices[corners[:, 2]] - origin
    # det = (x₁ − x₀) × (x₂ − x₀)
    determinant = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    # a triangle of no area never matches
    determinant = np.where(determinant == 0.0, np.nan, determinant)
    index = np.empty(points.shape[0], dtype=np.int64)
    for block in _blocks(points.shape[0], corners.shape[0]):
        # s − x₀
        offset = einx.subtract(
            "block dim, triangle dim -> block triangle dim", points[block], origin
        )
        # u = ((s − x₀) × (x₂ − x₀)) / det
        u_first = einx.multiply(
            "triangle, block triangle -> block triangle", second[:, 1], offset[..., 0]
        )
        u_second = einx.multiply(
            "triangle, block triangle -> block triangle", second[:, 0], offset[..., 1]
        )
        bary_u = (u_first - u_second) / determinant
        # v = ((x₁ − x₀) × (s − x₀)) / det
        v_first = einx.multiply(
            "triangle, block triangle -> block triangle", first[:, 0], offset[..., 1]
        )
        v_second = einx.multiply(
            "triangle, block triangle -> block triangle", first[:, 1], offset[..., 0]
        )
        bary_v = (v_first - v_second) / determinant
        # min(u, v, 1 − u − v)
        score = np.minimum(np.minimum(bary_u, bary_v), 1.0 - bary_u - bary_v)
        index[block] = _pick(np.nan_to_num(score, nan=-np.inf), block.start)
    return index


def _locate_radial(
    vertices: Float[np.ndarray, "vertex 3"],
    corners: Int[np.ndarray, "triangle 3"],
    points: Float[np.ndarray, "point 3"],
) -> Int[np.ndarray, " point"]:
    """The triangle hit by the ray from the vertex centroid through each point.

    Möller and Trumbore's ray-triangle test, for a mesh that is star-shaped
    about the centroid.

    Raises:
        GeometryError: If the mesh is not star-shaped about its centroid, or a
            ray hits no triangle.
    """
    # c = (1/V) ∑_v x_v
    centre = einx.mean("[vertex] dim", vertices)
    origin = vertices[corners[:, 0]]
    # x₁ − x₀ and x₂ − x₀
    first = vertices[corners[:, 1]] - origin
    second = vertices[corners[:, 2]] - origin
    # n = (x₁ − x₀) × (x₂ − x₀)
    normal = np.cross(first, second)
    # c − x₀
    offset = centre - origin
    # nᵀ (x₀ − c), positive when the triangle faces away from the centroid
    facing = -einx.dot("triangle dim, triangle dim -> triangle", normal, offset)
    # ‖n‖₂ ‖c − x₀‖₂
    normal_norm = np.sqrt(einx.sum("triangle [dim]", normal**2))
    offset_norm = np.sqrt(einx.sum("triangle [dim]", offset**2))
    scale = normal_norm * offset_norm
    if not (np.all(facing > 1e-12 * scale) or np.all(facing < -1e-12 * scale)):
        msg = (
            "the surface mesh is not star-shaped about the centroid of its "
            "vertices (or its triangles are not consistently oriented), so points "
            "cannot be located by rays from the centroid; pass 'triangle_index' "
            "with the triangle of each point"
        )
        raise GeometryError(msg)
    # (x₂ − x₀) × (c − x₀) and (c − x₀) × (x₁ − x₀)
    u_normal = np.cross(second, offset)
    v_normal = np.cross(offset, first)
    # (x₂ − x₀)ᵀ ((c − x₀) × (x₁ − x₀))
    ray_numerator = einx.dot("triangle dim, triangle dim -> triangle", second, v_normal)
    index = np.empty(points.shape[0], dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for block in _blocks(points.shape[0], corners.shape[0]):
            # s − c
            direction = points[block] - centre
            # det = −(s − c)ᵀ n
            determinant = -einx.dot(
                "block dim, triangle dim -> block triangle", direction, normal
            )
            bary_u = (
                einx.dot(
                    "block dim, triangle dim -> block triangle", direction, u_normal
                )
                / determinant
            )
            bary_v = (
                einx.dot(
                    "block dim, triangle dim -> block triangle", direction, v_normal
                )
                / determinant
            )
            ray_parameter = einx.divide(
                "triangle, block triangle -> block triangle", ray_numerator, determinant
            )
            # min(u, v, 1 − u − v)
            score = np.minimum(np.minimum(bary_u, bary_v), 1.0 - bary_u - bary_v)
            # a ray pointing away from a triangle never matches it
            hit = (ray_parameter > 0.0) & np.isfinite(score)
            score = np.where(hit, score, -np.inf)
            index[block] = _pick(score, block.start)
    return index
