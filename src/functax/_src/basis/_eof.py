"""Empirical orthogonal functions (EOF, PCA): the data-driven basis of a field.

EOFs are the dominant spatial patterns of a dataset, the right singular vectors
of a (sample, grid) matrix, so the eigenvectors of its spatial covariance.
Unlike the closed-form eigenbases, they adapt to the covariance in the data
(the DINEOF construction for ocean gap filling). With cell weights w (areas,
say) they are orthonormal in the weighted inner product ∑ w φₘ φₙ, so each mode
explains variance per area rather than per cell. With T samples, mode a carries
variance σ_a²/(T − 1); the singular values are returned and the variance
convention stays with the caller. It runs on NumPy or JAX through the namespace
of the data. Moved from geonnax ``_eof`` at ``be5537d``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from functax._src._backend import is_tracer, namespace
from functax.exceptions import ValidationError


__all__ = ["eof_basis"]


def eof_basis(
    data: Any,
    n_modes: int,
    *,
    center: bool = True,
    weights: Any = None,
    svd: Callable[[Any, int], tuple[Any, Any, Any]] | None = None,
) -> tuple[Any, Any]:
    """The leading ``n_modes`` empirical orthogonal functions of a data matrix.

    The economy SVD X W^½ = U S Vᵀ of the data X ∈ ℝ^{T×N} (centred on the
    sample mean of each grid point by default), with W = diag(w) the cell
    weights, gives the spatial patterns Φ = W^{−½} V, orthonormal in the
    weighted inner product (Φᵀ W Φ = I), with their singular values σ_a,
    a = 1, …, min(T, N). Without weights W = I and Φ = V. The prior variance
    per mode is σ_a²/(T − 1); the share of the weighted variance that mode a
    explains is σ_a² / ‖X W^½‖²_F, whose denominator ∑ₜ ∑ᵢ wᵢ xₜᵢ² is the sum
    of all the squared singular values.

    The economy SVD costs O(T N min(T, N)) whatever M is. ``svd`` replaces it
    with the caller's routine, a truncated or randomized SVD of rank M, say.
    Only the leading M right singular vectors are used, so such a routine gives
    the same patterns when it resolves them; a randomized one needs power
    iterations on a slowly decaying spectrum.

    Algorithm:
        1. Optionally centre each grid point on its sample mean, X − x̄ with
           x̄ ∈ ℝ^N.
        2. Scale each column by √wᵢ (zero where wᵢ = 0).
        3. Take the economy SVD X W^½ = U S Vᵀ, or call ``svd`` for it.
        4. Keep the first M rows of Vᵀ, divided by √w, as the columns of
           Φ ∈ ℝ^{N×M}, with their singular values; a cell of no weight gets 0.

    Args:
        data: X, T samples (time snapshots, say) over N grid points, NumPy or
            JAX; the outputs have its namespace and dtype.
        n_modes: M, the number of leading EOFs.
        center: Subtract the per-grid-point sample mean first, so the EOFs
            describe anomalies about the mean.
        weights: w ≥ 0, one per grid point (cell areas, say), so that
            ∑ᵢ wᵢ Φᵢₘ Φᵢₙ = δₘₙ; ``None`` weighs every point by 1. Scaling w by c
            scales Φ by 1/√c and S by √c.
        svd: The SVD routine, called as ``svd(matrix, n_modes)`` on the centred
            and weighted matrix X W^½, (T, N). It returns (U, S, Vᵀ) with the
            singular values descending and at least M rows in Vᵀ; the first M
            are kept, and the outputs have the namespace of what it returns.
            ``None`` is the economy SVD of the data's namespace.

    Returns:
        ``(Phi, singular_values)``: the M patterns over the grid, (N, M),
        orthonormal under the weights, and their singular values, descending.
        The sign of each pattern is the SVD's.

    Raises:
        ValidationError: If ``data`` is not a floating 2-D array, ``n_modes``
            is outside [1, min(T, N)], ``weights`` is not N values (or, when
            concrete, has a negative one), or ``svd`` returns fewer than M
            singular values or rows of Vᵀ, or rows that are not of length N.

    References:
        Beckers, J.-M., Rixen, M. (2003). EOF calculations and data filling
        from incomplete oceanographic datasets. Journal of Atmospheric and
        Oceanic Technology 20(12), 1839–1856.

    Examples:
        >>> import numpy as np
        >>> from functax.basis.eigen import eof_basis
        >>> data = np.arange(24.0).reshape(4, 6)
        >>> Phi, singular_values = eof_basis(data, n_modes=2)
        >>> Phi.shape, singular_values.shape
        ((6, 2), (2,))
        >>> bool(np.allclose(Phi.T @ Phi, np.eye(2), atol=1e-12))
        True

        With area weights the patterns are orthonormal under them, and the
        squared singular values over ‖X W^½‖²_F are the explained shares:

        >>> rng = np.random.default_rng(0)
        >>> anomaly = rng.normal(size=(20, 5))
        >>> area = np.array([0.5, 1.0, 1.0, 2.0, 0.5])
        >>> Phi, s = eof_basis(anomaly, 5, center=False, weights=area)
        >>> bool(np.allclose(Phi.T @ (area[:, None] * Phi), np.eye(5)))
        True
        >>> share = s**2 / np.sum(area * anomaly**2)
        >>> bool(np.isclose(share.sum(), 1.0))
        True

        On JAX, rank-one data has one non-zero singular value when it is not
        centred:

        >>> import jax.numpy as jnp
        >>> rank_one = jnp.outer(jnp.arange(1.0, 5.0), jnp.ones(6))
        >>> _, values = eof_basis(rank_one, n_modes=2, center=False)
        >>> bool(jnp.allclose(values[1], 0.0, atol=1e-5))
        True

        A routine passed as ``svd`` replaces the economy SVD; this one is
        NumPy's own, so the patterns are the same:

        >>> def numpy_svd(matrix, n_modes):
        ...     return np.linalg.svd(matrix, full_matrices=False)
        >>> Phi_given, s_given = eof_basis(anomaly, 3, svd=numpy_svd)
        >>> Phi_default, s_default = eof_basis(anomaly, 3)
        >>> bool(np.array_equal(Phi_given, Phi_default))
        True
        >>> bool(np.array_equal(s_given, s_default))
        True

        Asking for more modes than min(T, N) is rejected:

        >>> eof_basis(data, n_modes=5)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ValidationError: 'n_modes' must lie in [1, 4], got 5
    """
    xp = namespace(data, weights)
    data = xp.asarray(data)
    if not np.issubdtype(data.dtype, np.floating):
        msg = f"'data' must be a floating array, got dtype {data.dtype}"
        raise ValidationError(msg)
    if data.ndim != 2:
        msg = f"'data' must be 2-D (T, N), got shape {data.shape}"
        raise ValidationError(msg)
    n_samples, n_grid = data.shape
    max_modes = min(n_samples, n_grid)
    if not 1 <= n_modes <= max_modes:
        msg = f"'n_modes' must lie in [1, {max_modes}], got {n_modes!r}"
        raise ValidationError(msg)
    if center:
        # X − x̄, with x̄ = (1/T) ∑ₜ xₜ over the rows xₜ ∈ ℝ^N of X
        data = data - xp.mean(data, axis=0, keepdims=True)
    root = None
    if weights is not None:
        w = xp.asarray(weights, dtype=data.dtype)
        if w.shape != (n_grid,):
            msg = (
                f"'weights' must hold one value per grid point ({n_grid},), "
                f"got {w.shape}"
            )
            raise ValidationError(msg)
        if not is_tracer(w) and bool(xp.any(w < 0)):
            msg = "'weights' must be non-negative"
            raise ValidationError(msg)
        positive = w > 0
        # √w, with 1 where w = 0 so its inverse and gradient stay finite
        root = xp.sqrt(xp.where(positive, w, xp.ones_like(w)))
        # X W^½, with the columns of no weight at 0
        data = xp.where(positive, data * root, xp.zeros_like(data))
    # X W^½ = U S Vᵀ, the economy SVD: the rows of Vᵀ are the spatial EOFs
    if svd is None:
        _, singular_values, right_vectors = xp.linalg.svd(data, full_matrices=False)
    else:
        _, singular_values, right_vectors = svd(data, n_modes)
        if (
            singular_values.shape[0] < n_modes
            or right_vectors.shape[0] < n_modes
            or right_vectors.shape[1:] != (n_grid,)
        ):
            msg = (
                f"'svd' must return at least {n_modes} singular values and a Vᵀ "
                f"of at least {n_modes} rows of length {n_grid}, got shapes "
                f"{singular_values.shape} and {right_vectors.shape}"
            )
            raise ValidationError(msg)
        xp = namespace(right_vectors)
    leading = right_vectors[:n_modes]
    if root is not None:
        # Φ = W^{−½} V, 0 at the cells of no weight
        leading = xp.where(positive, leading / root, xp.zeros_like(leading))
    # Φ, the first M columns of V (of W^{−½} V)
    patterns = xp.transpose(leading)
    return patterns, singular_values[:n_modes]
