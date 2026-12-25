"""Inverse-distance weighting on SciPy, for NumPy data read once.

The estimate is the one of `InverseDistance`. For target i, with distances dᵢⱼ to
its nearest sources nᵢⱼ, power p and floor d_min,

    f̂ᵢ = ∑ⱼ wᵢⱼ y_{nᵢⱼ}  and  wᵢⱼ ∝ max(dᵢⱼ, d_min)⁻ᵖ.

The neighbour search is irregular, so it runs on a SciPy k-d tree either way. Here
the weights stay in NumPy too, so nothing imports JAX or compiles for a new number
of sources or targets.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from functax._src._backend import import_scipy
from functax.exceptions import ValidationError


__all__ = ["check_inverse_distance_options", "inverse_distance_direct"]


def check_inverse_distance_options(k: Any, power: Any, radius: Any, floor: Any) -> None:
    """Raise unless the four options of inverse-distance weighting are valid.

    Raises:
        ValidationError: If ``k`` is not a positive integer, ``power`` is
            negative or not finite, or ``radius`` (unless ``None``) or ``floor``
            is not positive and finite.

    Examples:
        >>> from functax._src.interp._neighbourhood_direct import (
        ...     check_inverse_distance_options,
        ... )
        >>> check_inverse_distance_options(8, 2.0, None, 1e-12)
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        msg = f"'k' must be a positive integer, got {k!r}"
        raise ValidationError(msg)
    if not _is_finite_number(power) or power < 0:
        msg = f"'power' must be a finite number of at least 0, got {power!r}"
        raise ValidationError(msg)
    for name, value in (("radius", radius), ("floor", floor)):
        if name == "radius" and value is None:
            continue
        if not _is_finite_number(value) or value <= 0:
            msg = f"'{name}' must be a positive, finite number, got {value!r}"
            raise ValidationError(msg)


def _is_finite_number(value: Any) -> bool:
    """Whether ``value`` is a finite int or float, and not a bool."""
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    return is_number and math.isfinite(value)


def inverse_distance_direct(
    sources: Any,
    y: Any,
    targets: Any,
    *,
    k: int = 8,
    power: float = 2.0,
    radius: float | None = None,
    floor: float = 1e-12,
    valid: Any = None,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Scattered samples read at the targets by inverse-distance weighting, on SciPy.

    f̂ᵢ = ∑ⱼ wᵢⱼ y_{nᵢⱼ}, with wᵢⱼ = max(dᵢⱼ, d_min)⁻ᵖ / ∑ⱼ′ max(dᵢⱼ′, d_min)⁻ᵖ over the
    ``k`` nearest sources nᵢⱼ of target i. The values are those of
    `InverseDistance` with a Euclidean metric. Use this function for data gridded
    or filled once: it needs the ``functax[scipy]`` extra and not JAX. Use
    `InverseDistance` inside a compiled function, for its adjoint, or where a
    gradient must pass through.

    Algorithm:
        1. Find the nearest real sources of each target with a k-d tree. A
           neighbour counts when dᵢⱼ < r.
        2. Weigh them by (d_near,i / max(dᵢⱼ, d_min))ᵖ, with d_near,i the smallest
           floored distance of the row. The scale cancels when the row is
           normalised, and it keeps a large p from overflowing.
        3. Apply the weights as one sparse matrix to every leading index of ``y``.

    Args:
        sources: The source coordinates, ``(N, D)``.
        y: The samples, ``(..., N)``. A NaN reaches every target that reads it.
        targets: x_*, the target coordinates, ``(M, D)``, in the sources' units.
        k: The number of neighbours, at least 1. With fewer sources, all are read.
        power: p ≥ 0; 0 gives the unweighted mean of the neighbours.
        radius: r, the search radius; ``None`` for no limit.
        floor: d_min > 0, the distance below which a neighbour counts as
            coincident.
        valid: True at the real sources, ``(N,)``; the others are never a
            neighbour. All are real by default.
        workers: Threads of the neighbour search, as in ``cKDTree.query``; -1 for
            all cores. The default is one, since a caller that already runs in
            parallel (dask, a data loader) would otherwise start too many.

    Returns:
        f̂, ``(..., M)``, and the distance of each target to its nearest
        neighbour, ``(M,)``, both float64. A target with no neighbour (all beyond
        the radius, or a non-finite coordinate) is NaN, at distance inf.

    Raises:
        ValidationError: If a shape, a dtype or an option is wrong, or a real
            source has a non-finite coordinate.
        MissingExtraError: If SciPy (the ``functax[scipy]`` extra) is missing.

    Examples:
        >>> import numpy as np
        >>> from functax.interp import inverse_distance_direct
        >>> stations = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        >>> sst = np.array([10.0, 20.0, 30.0])
        >>> # weights 1/0.25² and 1/0.75², normalised: 0.9 and 0.1
        >>> values, nearest = inverse_distance_direct(
        ...     stations, sst, np.array([[0.25, 0.0]]), k=2
        ... )
        >>> bool(np.allclose(values, [11.0])), nearest.tolist()
        (True, [0.25])

        A target on a station takes its value, and one beyond the radius is NaN:

        >>> targets = np.array([[1.0, 0.0], [5.0, 5.0]])
        >>> values, nearest = inverse_distance_direct(
        ...     stations, sst, targets, radius=2.0
        ... )
        >>> bool(np.isclose(values[0], 20.0)), values[1:].tolist()
        (True, [nan])
        >>> nearest.tolist()
        [0.0, inf]
    """
    check_inverse_distance_options(k, power, radius, floor)
    sources = _coordinates(sources, "sources")
    targets = _coordinates(targets, "targets")
    n_source, n_dim = sources.shape
    n_target = targets.shape[0]
    if targets.shape[1] != n_dim:
        msg = (
            f"'targets' has {targets.shape[1]} coordinates per point, but 'sources' "
            f"has {n_dim}"
        )
        raise ValidationError(msg)
    y = np.asarray(y)
    if y.dtype.kind not in "biuf" or y.ndim == 0 or y.shape[-1] != n_source:
        msg = f"'y' must hold real numbers, (..., {n_source}), got {y.dtype} {y.shape}"
        raise ValidationError(msg)
    y = y.astype(np.float64, copy=False)
    real = _real_sources(sources, valid)
    values = np.full((*y.shape[:-1], n_target), np.nan)
    nearest = np.full(n_target, np.inf)
    # a non-finite target has no neighbour, and the tree refuses to search for it
    searched = np.flatnonzero(np.isfinite(targets).all(axis=1))
    if real.size == 0 or searched.size == 0:
        return values, nearest

    # --- the k nearest real sources ---
    spatial = import_scipy("spatial", needed_by="inverse_distance_direct")
    sparse = import_scipy("sparse", needed_by="inverse_distance_direct")
    tree = spatial.cKDTree(sources[real])
    # k as the list 1, …, Q keeps the result 2-D when Q = 1
    ranks = list(range(1, min(k, real.size) + 1))
    bound = np.inf if radius is None else radius
    distances, neighbours = tree.query(
        targets[searched], k=ranks, distance_upper_bound=bound, workers=workers
    )
    # a missing neighbour comes back at an infinite distance
    found = np.isfinite(distances)
    has_neighbour = found[:, 0]
    nearest[searched] = distances[:, 0]

    # --- the weights ---
    # max(dᵢⱼ, d_min)
    floored = np.maximum(distances, floor)
    # d_near,i / max(dᵢⱼ, d_min), at the found neighbours, row by row
    n_found = found.sum(axis=1)
    ratio = np.repeat(floored[:, 0], n_found) / floored[found]
    # H, one row per searched target; an unfound neighbour has no entry
    row_starts = np.concatenate([[0], np.cumsum(n_found)])
    read = sparse.csr_matrix(
        (ratio**power, real[neighbours[found]], row_starts),
        shape=(searched.size, n_source),
    )
    # ∑ⱼ′ w̃ᵢⱼ′, at least 1 on a row that has a neighbour
    total = np.asarray(read.sum(axis=1)).ravel()

    # --- f̂ = H y ---
    # one row per leading index
    fields = y.reshape(-1, n_source)
    estimates = values.reshape(-1, n_target)
    reached = searched[has_neighbour]
    for field, estimate in zip(fields, estimates, strict=True):
        weighted = read @ field
        estimate[reached] = weighted[has_neighbour] / total[has_neighbour]
    return values, nearest


def _coordinates(points: Any, name: str) -> np.ndarray:
    """``points`` as an ``(N, D)`` float64 array, or a `ValidationError`."""
    array = np.asarray(points)
    if array.ndim != 2 or array.shape[1] == 0 or array.dtype.kind not in "biuf":
        msg = (
            f"'{name}' must hold real coordinates, one row per point, got "
            f"{array.dtype} {array.shape}"
        )
        raise ValidationError(msg)
    return array.astype(np.float64, copy=False)


def _real_sources(sources: np.ndarray, valid: Any) -> np.ndarray:
    """The indices of the sources that may be a neighbour."""
    n_source = sources.shape[0]
    if valid is None:
        real = np.arange(n_source)
    else:
        valid = np.asarray(valid)
        if valid.shape != (n_source,) or valid.dtype != np.bool_:
            msg = (
                f"'valid' must be boolean with shape ({n_source},), got "
                f"{valid.dtype} {valid.shape}"
            )
            raise ValidationError(msg)
        real = np.flatnonzero(valid)
    if not np.isfinite(sources[real]).all():
        msg = "'sources' must be finite; mark missing ones False in 'valid'"
        raise ValidationError(msg)
    return real
