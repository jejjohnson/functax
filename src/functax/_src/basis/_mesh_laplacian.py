"""The eigenbasis of the cotangent Laplace–Beltrami operator on a triangle mesh.

Unlike a combinatorial graph Laplacian, the cotangent Laplacian with a mass
matrix is a consistent discretisation of the Laplace–Beltrami operator, so its
eigenpairs converge to the surface's eigenfunctions as the mesh is refined.
Moved from geonnax ``_basis/_mesh`` at ``be5537d``.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

import operator

import einx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Float, Int

from functax._src.geometry._mesh import _validate_mesh, p1_matrices
from functax.exceptions import GeometryError, ValidationError


__all__ = ["cotangent_laplacian_eigpairs"]


def cotangent_laplacian_eigpairs(
    vertices: Float[ArrayLike, "vertex 3"],
    triangles: Int[ArrayLike, "triangle 3"],
    num_basis: int,
) -> tuple[
    Float[Array, " feature"], Float[Array, "vertex feature"], Float[Array, " vertex"]
]:
    """The smallest eigenpairs of the cotangent Laplace–Beltrami operator.

    On a mesh of V vertices, the cotangent Laplacian L ∈ ℝ^{V×V} (Pinkall and
    Polthier 1993) weights each edge (i, j) by the cotangents of the two angles
    α_ij, β_ij opposite it (one for a boundary edge): L_ij = −½ (cot α_ij + cot
    β_ij) on an edge and L_ii = −∑_{j ≠ i} L_ij, a symmetric positive
    semidefinite stiffness matrix with the constants in its null space. With
    the lumped mass M = diag(a) of `mesh_vertex_areas`, a ∈ ℝ^V the vertex
    areas, the eigenproblem is L φ = λ M φ, solved as (M^{−½} L M^{−½}) ψ = λ ψ
    with φ = M^{−½} ψ, so the eigenvectors are M-orthonormal: Φᵀ M Φ = I for Φ
    ∈ ℝ^{V×N_basis} holding the N_basis eigenvectors φ_m, m = 0, …, N_basis −
    1, as columns. On a closed mesh λ₀ = 0 with φ₀ = 1/√(∑_v a_v), summed over
    the vertices v; on the unit sphere λ → ℓ(ℓ + 1) with multiplicity 2ℓ + 1
    under refinement, for the spherical-harmonic degree ℓ. A mesh with a
    boundary gets natural (Neumann) conditions. This is the eigenbasis behind
    NORM (Chen et al. 2024).

    Algorithm:
        1. Check the mesh; take the lumped mass and the P1 stiffness entries
           from `functax.geometry.p1_matrices`.
        2. Assemble L by summing the entries, which puts −½ of the cotangent
           of each corner's angle on the edge opposite it.
        3. Diagonalise M^{−½} L M^{−½} densely on the host in float64, which
           is O(V³) time and O(V²) memory, practical up to a few thousand
           vertices.
        4. Keep the N_basis smallest pairs, clip round-off negatives to 0, and
           map ψ back to φ = M^{−½} ψ.

    Args:
        vertices: The vertex positions.
        triangles: Vertex indices, three per triangle, in either orientation.
            Every vertex must belong to a triangle.
        num_basis: N_basis, the number of eigenpairs, from 1 to V.

    Returns:
        ``(eigvals, eigvecs, areas)``: the N_basis eigenvalues ascending, the
        M-orthonormal eigenvectors (column m is φ_m at the vertices), and the
        vertex areas a, the mass diagonal and quadrature weights. The analysis
        of a vertex field f is ``eigvecs.T @ (areas * f)`` and the synthesis
        ``eigvecs @ coefficients``.

    Raises:
        GeometryError: If a shape is wrong, an index is out of range, a vertex
            is not finite or in no triangle, or a triangle has zero area.
        ValidationError: If ``num_basis`` is not an integer in [1, V].

    References:
        Pinkall, U., Polthier, K. (1993). Computing discrete minimal surfaces
        and their conjugates. Experimental Mathematics 2(1), 15–36.
        Meyer, M., Desbrun, M., Schröder, P., Barr, A. H. (2003). Discrete
        differential-geometry operators for triangulated 2-manifolds.
        Visualization and Mathematics III, 35–57.
        Chen, G., et al. (2024). Learning neural operators on Riemannian
        manifolds. National Science Open; arXiv:2302.08166.

    Examples:
        >>> from functax.basis.eigen import cotangent_laplacian_eigpairs
        >>> from functax.geometry import icosphere
        >>> vertices, triangles = icosphere(3)
        >>> eigvals, eigvecs, areas = cotangent_laplacian_eigpairs(
        ...     vertices, triangles, num_basis=9
        ... )
        >>> eigvals.shape, eigvecs.shape, areas.shape
        ((9,), (642, 9), (642,))
        >>> # ℓ(ℓ + 1) = 0, 2, 6 on the unit sphere, with multiplicity 2ℓ + 1
        >>> import jax.numpy as jnp
        >>> exact = jnp.array([0.0, 2.0, 2.0, 2.0, 6.0, 6.0, 6.0, 6.0, 6.0])
        >>> bool(jnp.allclose(eigvals, exact, atol=0.05))
        True

        On a closed mesh the first eigenvector is the constant 1/√(∑_v a_v):

        >>> vertices, triangles = icosphere(0)
        >>> _, eigvecs, areas = cotangent_laplacian_eigpairs(vertices, triangles, 1)
        >>> constant = 1.0 / jnp.sqrt(areas.sum())
        >>> bool(jnp.allclose(jnp.abs(eigvecs[:, 0]), constant))
        True
    """
    points, corners = _validate_mesh(vertices, triangles)
    n_vertices = points.shape[0]
    try:
        count = operator.index(num_basis)
    except TypeError as err:
        msg = f"'num_basis' must be an integer in [1, {n_vertices}], got {num_basis!r}"
        raise ValidationError(msg) from err
    if isinstance(num_basis, bool) or not 1 <= count <= n_vertices:
        msg = f"'num_basis' must be an integer in [1, {n_vertices}], got {num_basis!r}"
        raise ValidationError(msg)
    # the P1 lumped mass a and the entries of the stiffness matrix, which is L
    areas, rows, cols, values = p1_matrices(points, corners)
    if np.any(areas <= 0):
        msg = (
            f"{int(np.sum(areas <= 0))} vertex(es) belong to no triangle; "
            "remove unreferenced vertices first"
        )
        raise GeometryError(msg)

    # --- assemble L = ∑_t G^t, entries on the same (row, col) summed ---
    laplacian = np.zeros((n_vertices, n_vertices))
    np.add.at(laplacian, (rows, cols), values)
    transposed = einx.id("row col -> col row", laplacian)
    # L ← (L + Lᵀ)/2
    laplacian = 0.5 * (laplacian + transposed)

    # --- solve the symmetric problem M^{−½} L M^{−½} ψ = λ ψ ---
    sqrt_mass = np.sqrt(areas)
    # M^{−½}
    inverse_sqrt_mass = 1.0 / sqrt_mass
    # M^{−½} L M^{−½}, the two-sided diagonal scaling written out
    symmetric = einx.multiply(
        "row, row col, col -> row col", inverse_sqrt_mass, laplacian, inverse_sqrt_mass
    )
    transposed = einx.id("row col -> col row", symmetric)
    symmetric = 0.5 * (symmetric + transposed)
    eigvals, psi = np.linalg.eigh(symmetric)
    eigvals = np.maximum(eigvals[:count], 0.0)
    # φ = M^{−½} ψ
    eigvecs = einx.multiply(
        "vertex, vertex feature -> vertex feature", inverse_sqrt_mass, psi[:, :count]
    )
    return jnp.asarray(eigvals), jnp.asarray(eigvecs), jnp.asarray(areas)
