"""Triangle meshes: the icosphere, vertex areas and the P1 element matrices.

The icosphere and the vertex areas are static geometry, built and measured on
the host with NumPy in float64 and returned as JAX arrays, as in geonnax
``be5537d``. `p1_matrices` returns the entries of the lumped mass and the
stiffness matrix of piecewise-linear (P1) elements in the namespace of the
vertices, so it traces through them. The checks here are shared with the
cotangent Laplacian eigenbasis in `functax.basis.eigen`, which is built on
`p1_matrices`.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

import math
import operator
from typing import Any

import einx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Float, Int

from functax._src._backend import is_tracer, namespace
from functax.exceptions import GeometryError


__all__ = [
    "icosphere",
    "mesh_vertex_areas",
    "p1_matrices",
]


def _icosahedron() -> tuple[
    Float[np.ndarray, "vertex 3"], Int[np.ndarray, "triangle 3"]
]:
    """The 12 unit vertices and 20 outward-facing triangles of the icosahedron."""
    # ϕ = (1 + √5)/2
    golden = (1.0 + math.sqrt(5.0)) / 2.0
    vertices = np.array(
        [
            [-1, golden, 0], [1, golden, 0], [-1, -golden, 0], [1, -golden, 0],
            [0, -1, golden], [0, 1, golden], [0, -1, -golden], [0, 1, -golden],
            [golden, 0, -1], [golden, 0, 1], [-golden, 0, -1], [-golden, 0, 1],
        ],
        dtype=float,
    )  # fmt: skip
    triangles = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int64,
    )  # fmt: skip
    # ‖v‖₂ of each vertex
    norms = np.linalg.norm(vertices, axis=1, keepdims=True)
    # v / ‖v‖₂
    unit_vertices = vertices / norms
    return unit_vertices, triangles


def _subdivide(
    vertices: Float[np.ndarray, "vertex 3"], triangles: Int[np.ndarray, "triangle 3"]
) -> tuple[Float[np.ndarray, "child_vertex 3"], Int[np.ndarray, "child_triangle 3"]]:
    """Split every triangle into four through its shared edge midpoints."""
    points = list(vertices)
    midpoint: dict[tuple[int, int], int] = {}

    def middle(first: Any, second: Any) -> int:
        key = (first, second) if first < second else (second, first)
        if key not in midpoint:
            # p + q, then projected back onto the sphere: (p + q) / ‖p + q‖₂
            point = points[first] + points[second]
            norm = np.linalg.norm(point)
            points.append(point / norm)
            midpoint[key] = len(points) - 1
        return midpoint[key]

    children = []
    for a, b, c in triangles:
        ab, bc, ca = middle(a, b), middle(b, c), middle(c, a)
        children += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
    return np.asarray(points), np.asarray(children, dtype=np.int64)


def icosphere(
    level: int, *, radius: float = 1.0
) -> tuple[Float[Array, "vertex 3"], Int[Array, "triangle 3"]]:
    """The subdivided icosahedron, a quasi-uniform triangle mesh of the sphere.

    From the 12-vertex icosahedron, each level splits every triangle into four
    through its edge midpoints (shared with the neighbours) and projects the
    new vertices onto the sphere. Level ℓ has V = 10 · 4^ℓ + 2 vertices,
    E = 30 · 4^ℓ edges and T = 20 · 4^ℓ triangles, ordered counter-clockwise
    seen from outside so their normals point outward.

    Args:
        level: ℓ, the number of subdivisions.
        radius: R, the sphere radius.

    Returns:
        ``(vertices, triangles)``: V points and T triples of vertex indices.

    Raises:
        GeometryError: If ``level`` is not an integer of at least 0.

    Examples:
        >>> from functax.geometry import icosphere
        >>> vertices, triangles = icosphere(2)
        >>> vertices.shape, triangles.shape
        ((162, 3), (320, 3))
        >>> icosphere(0)[0].shape
        (12, 3)

        Every vertex lies on the sphere of the given radius:

        >>> import jax.numpy as jnp
        >>> vertices, _ = icosphere(1, radius=2.0)
        >>> norms = jnp.linalg.norm(vertices, axis=-1)
        >>> bool(jnp.allclose(norms, 2.0))
        True
    """
    try:
        count = operator.index(level)
    except TypeError as err:
        msg = f"'level' must be an integer of at least 0, got {level!r}"
        raise GeometryError(msg) from err
    if isinstance(level, bool) or count < 0:
        msg = f"'level' must be an integer of at least 0, got {level!r}"
        raise GeometryError(msg)
    vertices, triangles = _icosahedron()
    for _ in range(count):
        vertices, triangles = _subdivide(vertices, triangles)
    # R v, the unit vertices scaled to the radius R
    scaled = radius * vertices
    return jnp.asarray(scaled), jnp.asarray(triangles)


def _validate_mesh(
    vertices: Any, triangles: Any
) -> tuple[Float[np.ndarray, "vertex 3"], Int[np.ndarray, "triangle 3"]]:
    """Host copies of a mesh, checked for shape, index range and finiteness."""
    points = np.asarray(vertices, dtype=np.float64)
    corners = np.asarray(triangles)
    if points.ndim != 2 or points.shape[1] != 3:
        msg = f"'vertices' must have shape (V, 3), got {points.shape}"
        raise GeometryError(msg)
    if not np.all(np.isfinite(points)):
        msg = "'vertices' must be finite"
        raise GeometryError(msg)
    if corners.ndim != 2 or corners.shape[1] != 3 or corners.shape[0] == 0:
        msg = f"'triangles' must have shape (T, 3) with T ≥ 1, got {corners.shape}"
        raise GeometryError(msg)
    if not np.issubdtype(corners.dtype, np.integer):
        msg = f"'triangles' must hold integer indices, got {corners.dtype}"
        raise GeometryError(msg)
    n_vertices = points.shape[0]
    if corners.min() < 0 or corners.max() >= n_vertices:
        msg = (
            f"'triangles' indices must lie in [0, {n_vertices - 1}], "
            f"got [{corners.min()}, {corners.max()}]"
        )
        raise GeometryError(msg)
    return points, corners.astype(np.int64)


def _corner_geometry(
    points: Float[np.ndarray, "vertex 3"], corners: Int[np.ndarray, "triangle 3"]
) -> tuple[Float[np.ndarray, " triangle"], Float[np.ndarray, "triangle 3"]]:
    """Twice each triangle's area, and the cotangent at each of its corners.

    ``cot[:, k]`` is the cotangent of the angle at corner k, which is opposite
    the edge (k + 1, k + 2) mod 3.

    Raises:
        GeometryError: If a triangle has zero area.
    """
    corner_points = points[corners]
    # --- edges ---
    # the corners k + 1 and k + 2 of each corner k
    next_points = einx.roll("triangle [corner] dim", corner_points, shift=-1)
    prev_points = einx.roll("triangle [corner] dim", corner_points, shift=-2)
    # e₁ = x_{k+1} − x_k and e₂ = x_{k+2} − x_k
    edge_next = next_points - corner_points
    edge_prev = prev_points - corner_points

    # --- areas ---
    # e₁ × e₂
    normal = np.cross(edge_next, edge_prev)
    # 2|t| = ‖e₁ × e₂‖₂, the same at every corner of a triangle
    double_area = np.linalg.norm(normal, axis=-1)
    # ‖e₁‖₂ and ‖e₂‖₂
    next_length = np.linalg.norm(edge_next, axis=-1)
    prev_length = np.linalg.norm(edge_prev, axis=-1)
    # ‖e₁‖₂ ‖e₂‖₂, the scale a zero area is measured against
    scale = einx.multiply(
        "triangle corner, triangle corner -> triangle corner", next_length, prev_length
    )
    # ‖e₁ × e₂‖₂ ≤ 10⁻¹² ‖e₁‖₂ ‖e₂‖₂ at any corner
    tolerance = 1e-12 * scale
    flat_corner = double_area <= tolerance
    degenerate = einx.any("triangle [corner]", flat_corner)
    if np.any(degenerate):
        bad = np.flatnonzero(degenerate)
        msg = f"{bad.size} triangle(s) have zero area, e.g. index {bad[0]}"
        raise GeometryError(msg)
    # cot α = (e₁ · e₂) / ‖e₁ × e₂‖₂, α the angle at the corner
    dot = einx.dot(
        "triangle corner dim, triangle corner dim -> triangle corner",
        edge_next,
        edge_prev,
    )
    cot = einx.divide("triangle corner, triangle corner", dot, double_area)
    return double_area[:, 0], cot


def _lumped_areas(
    n_vertices: int,
    corners: Int[np.ndarray, "triangle 3"],
    double_area: Float[np.ndarray, " triangle"],
) -> Float[np.ndarray, " vertex"]:
    """a_v = ∑_{t ∋ v} |t| / 3, from twice the triangle areas."""
    areas = np.zeros(n_vertices)
    # |t| / 3 = 2|t| / 6
    third_area = double_area / 6.0
    third = einx.id("triangle -> triangle corner", third_area, corner=3)
    flat_corners = einx.id("triangle corner -> (triangle corner)", corners)
    flat_third = einx.id("triangle corner -> (triangle corner)", third)
    # a_v = ∑_{t ∋ v} |t| / 3, a scatter-add over every corner
    np.add.at(areas, flat_corners, flat_third)
    return areas


def mesh_vertex_areas(
    vertices: Float[ArrayLike, "vertex 3"], triangles: Int[ArrayLike, "triangle 3"]
) -> Float[Array, " vertex"]:
    """The lumped (barycentric) vertex areas of a triangle mesh.

    Each triangle gives a third of its area to each corner: for a vertex v at
    x_v and a triangle t with corners p, q and r, a_v = ∑_{t ∋ v} |t| / 3 with
    |t| = ½ ‖(x_q − x_p) × (x_r − x_p)‖₂, so ∑_v a_v is the surface area and
    diag(a) the lumped finite-element mass matrix.
    The areas are quadrature weights too: ∫_S f dA ≈ ∑_v a_v f(x_v) on the
    surface S. Meyer et
    al. (2003) also describe a mixed Voronoi lumping, which differs at obtuse
    triangles and converges at the same rate.

    The mesh is static geometry, so this runs on the host in float64 and does
    not trace under ``jit``.

    Args:
        vertices: The vertex positions.
        triangles: Vertex indices, three per triangle, in either orientation.

    Returns:
        a, the area of each vertex (zero for a vertex in no triangle).

    Raises:
        GeometryError: If a shape is wrong, an index is out of range, a vertex
            is not finite, or a triangle has zero area.

    Examples:
        >>> import math
        >>> from functax.geometry import icosphere, mesh_vertex_areas
        >>> vertices, triangles = icosphere(3)
        >>> areas = mesh_vertex_areas(vertices, triangles)
        >>> areas.shape, round(float(areas.sum()) / (4 * math.pi), 2)
        ((642,), 1.0)

        One right triangle; the unused fourth vertex gets no area:

        >>> import jax.numpy as jnp
        >>> square_corner = jnp.array(
        ...     [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [5.0, 5.0, 0.0]]
        ... )
        >>> areas = mesh_vertex_areas(square_corner, jnp.array([[0, 1, 2]]))
        >>> bool(jnp.allclose(areas, jnp.array([1 / 6, 1 / 6, 1 / 6, 0.0])))
        True

        As quadrature weights, ∫_{S²} z² dA = 4π/3:

        >>> z = vertices[:, 2]
        >>> integral = jnp.dot(mesh_vertex_areas(vertices, triangles), z**2)
        >>> bool(jnp.isclose(integral, 4 * jnp.pi / 3, rtol=1e-2))
        True

    References:
        Meyer, M., Desbrun, M., Schröder, P., Barr, A. H. (2003). Discrete
        differential-geometry operators for triangulated 2-manifolds.
        Visualization and Mathematics III, 35–57.
    """
    points, corners = _validate_mesh(vertices, triangles)
    double_area, _ = _corner_geometry(points, corners)
    areas = _lumped_areas(points.shape[0], corners, double_area)
    return jnp.asarray(areas)


def _host_triangles(triangles: Any, n_vertices: int) -> Int[np.ndarray, "triangle 3"]:
    """The triangles as concrete host integers, checked for shape and range.

    Raises:
        GeometryError: If they are traced, not integers of shape (T, 3) with
            T ≥ 1, or hold an index outside [0, V − 1].
    """
    if is_tracer(triangles):
        msg = "'triangles' must be concrete host integers, got a traced array"
        raise GeometryError(msg)
    corners = np.asarray(triangles)
    if corners.ndim != 2 or corners.shape[1] != 3 or corners.shape[0] == 0:
        msg = f"'triangles' must have shape (T, 3) with T ≥ 1, got {corners.shape}"
        raise GeometryError(msg)
    if not np.issubdtype(corners.dtype, np.integer):
        msg = f"'triangles' must hold integer indices, got {corners.dtype}"
        raise GeometryError(msg)
    if corners.min() < 0 or corners.max() >= n_vertices:
        msg = (
            f"'triangles' indices must lie in [0, {n_vertices - 1}], "
            f"got [{corners.min()}, {corners.max()}]"
        )
        raise GeometryError(msg)
    return corners.astype(np.int64)


def _mesh_coordinates(vertices: Any) -> Any:
    """The vertices as a floating (V, 2) or (V, 3) array of their namespace.

    Raises:
        GeometryError: If the shape or the dtype is wrong.
    """
    xp = namespace(vertices)
    coordinates = xp.asarray(vertices)
    if coordinates.ndim != 2 or coordinates.shape[1] not in (2, 3):
        msg = f"'vertices' must have shape (V, 2) or (V, 3), got {coordinates.shape}"
        raise GeometryError(msg)
    if not np.issubdtype(coordinates.dtype, np.floating):
        msg = f"'vertices' must be a floating array, got dtype {coordinates.dtype}"
        raise GeometryError(msg)
    return coordinates


def p1_matrices(
    vertices: Float[ArrayLike, "vertex dim"],
    triangles: Int[ArrayLike, "triangle 3"],
) -> tuple[
    Float[Any, " vertex"],
    Int[np.ndarray, " entry"],
    Int[np.ndarray, " entry"],
    Float[Any, " entry"],
]:
    """The lumped mass and the stiffness entries of P1 elements on a mesh.

    On a triangle t with corners x₀, x₁, x₂, area |t| and e_i the edge opposite
    corner i (e₀ = x₂ − x₁, e₁ = x₀ − x₂, e₂ = x₁ − x₀), the hat functions ψ_i
    are linear with ψ_i(x_j) = δ_ij. Their local stiffness is
    [G^t]_ij = ∫_t ∇ψ_i · ∇ψ_j = e_iᵀ e_j / (4 |t|), and the lumped mass puts
    |t| / 3 on each corner:

        C̃_vv = ∑_{t ∋ v} |t| / 3,   G = ∑_t G^t

    G is symmetric positive semidefinite with the constants in its null space
    on each connected component, and off the diagonal it is the cotangent
    Laplacian, G_vw = −½ (cot α_vw + cot β_vw) for the two angles opposite the
    edge (v, w). Only edge lengths and angles enter, so the same code serves a
    planar mesh (D = 2) and a surface mesh (D = 3).

    The stiffness is returned as its entries, nine per triangle: entry k adds
    ``values[k]`` at (``rows[k]``, ``cols[k]``), and entries with the same
    (row, col) are summed by whoever builds the matrix. ``rows`` and ``cols``
    are host integers; ``mass`` and ``values`` have the namespace and dtype of
    ``vertices`` and trace through it, so only ``triangles`` must be concrete.

    Algorithm:
        1. Compute the edge Gram matrix e_iᵀ e_j of each triangle.
        2. Compute the area from it, 4 |t|² = |e₀|² |e₁|² − (e₀ᵀ e₁)².
        3. Divide the Gram matrix by 4 |t| for the nine local entries.
        4. Add a third of each area to its three corners for the mass.

    Args:
        vertices: The vertex positions, (V, 2) or (V, 3), NumPy or JAX.
        triangles: Vertex indices, three per triangle, concrete host integers.

    Returns:
        ``(mass, rows, cols, values)``: the diagonal of C̃, (V,), and the K = 9 T
        entries of G.

    Raises:
        GeometryError: If a shape or dtype is wrong, ``triangles`` is traced, an
            index is out of range, or (for concrete vertices) a triangle has
            zero area.

    References:
        Pinkall, U., Polthier, K. (1993). Computing discrete minimal surfaces
        and their conjugates. Experimental Mathematics 2(1), 15–36.

    Examples:
        The unit right triangle has area 1/2:

        >>> import numpy as np
        >>> from functax.geometry import p1_matrices
        >>> vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        >>> mass, rows, cols, values = p1_matrices(vertices, np.array([[0, 1, 2]]))
        >>> bool(np.allclose(mass, 1 / 6))
        True
        >>> stiffness = np.zeros((3, 3))
        >>> np.add.at(stiffness, (rows, cols), values)
        >>> stiffness.tolist()
        [[1.0, -0.5, -0.5], [-0.5, 0.5, 0.0], [-0.5, 0.0, 0.5]]

        On a closed mesh the mass sums to the surface area and G annihilates
        the constants:

        >>> import math
        >>> import jax.numpy as jnp
        >>> from functax.geometry import icosphere
        >>> vertices, triangles = icosphere(3)
        >>> mass, rows, cols, values = p1_matrices(vertices, triangles)
        >>> mass.shape, values.shape, round(float(mass.sum()) / (4 * math.pi), 2)
        ((642,), (11520,), 1.0)
        >>> row_sums = jnp.zeros(642).at[rows].add(values)
        >>> bool(jnp.allclose(row_sums, 0.0, atol=1e-5))
        True

        A triangle of no area is rejected:

        >>> flat = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        >>> p1_matrices(
        ...     flat, np.array([[0, 1, 2]])
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        GeometryError: 1 triangle(s) have zero area, e.g. index 0
    """
    coordinates = _mesh_coordinates(vertices)
    xp = namespace(coordinates)
    n_vertices = coordinates.shape[0]
    corners = _host_triangles(triangles, n_vertices)
    corner_points = coordinates[corners]

    # --- local geometry ---
    # e₀ = x₂ − x₁, e₁ = x₀ − x₂, e₂ = x₁ − x₀
    edges = corner_points[:, [2, 0, 1]] - corner_points[:, [1, 2, 0]]
    # e_iᵀ e_j
    gram = einx.dot(
        "triangle row dim, triangle col dim -> triangle row col", edges, edges
    )
    # 4 |t|² = |e₀|² |e₁|² − (e₀ᵀ e₁)²
    squared = gram[:, 0, 0] * gram[:, 1, 1] - gram[:, 0, 1] ** 2
    scale = gram[:, 0, 0] * gram[:, 1, 1]
    if not is_tracer(squared):
        # sin² of the angle at corner 2 is at most 10⁻²⁴, as in the vertex areas
        degenerate = np.asarray(squared <= 1e-24 * scale)
        if np.any(degenerate):
            bad = np.flatnonzero(degenerate)
            msg = f"{bad.size} triangle(s) have zero area, e.g. index {bad[0]}"
            raise GeometryError(msg)
    # |t|
    area = 0.5 * xp.sqrt(squared)

    # --- stiffness entries ---
    # 4 |t|
    four_area = 4.0 * area
    # [G^t]_ij = e_iᵀ e_j / (4 |t|)
    local = einx.divide(
        "triangle row col, triangle -> triangle row col", gram, four_area
    )
    values = einx.id("triangle row col -> (triangle row col)", local)
    # the row is corner i and the column corner j of each triangle
    row_index = einx.id("triangle row -> triangle row col", corners, col=3)
    col_index = einx.id("triangle col -> triangle row col", corners, row=3)
    rows = einx.id("triangle row col -> (triangle row col)", row_index)
    cols = einx.id("triangle row col -> (triangle row col)", col_index)

    # --- lumped mass ---
    # |t| / 3, once per corner
    third_area = area / 3.0
    corner_area = einx.id("triangle -> (triangle corner)", third_area, corner=3)
    flat_corners = einx.id("triangle corner -> (triangle corner)", corners)
    # C̃_vv = ∑_{t ∋ v} |t| / 3, a scatter-add over every corner
    if xp is np:
        mass = np.zeros(n_vertices, dtype=coordinates.dtype)
        np.add.at(mass, flat_corners, corner_area)
    else:
        mass = xp.zeros(n_vertices, dtype=coordinates.dtype)
        mass = mass.at[flat_corners].add(corner_area)
    return mass, rows, cols, values
