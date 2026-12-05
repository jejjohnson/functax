"""Linear filters frozen against a grid: the filter B, its transpose Bᵀ, a lineax view.

A filter with kernel k extends the field past the edge with E, correlates and
keeps the grid, Bf = R_Ω(k ⋆ Ef). On a grid E is an index map per axis (the
gather), so its adjoint E* scatters back through the same map with addition,
and B* g = E*(k̃ ⋆ R_Ω* g) is exact for every boundary mode. With a validity
mask m the filter is the normalised convolution B_m = D⁻¹ K M, with
D = diag(k ⋆ m) and M = diag(m), whose transpose is B_mᵀ = M Kᵀ D⁻¹. Reflect,
wrap and constant filters with a symmetric kernel and no mask are symmetric
matrices, and their plans say so (``self_adjoint``).

Needs the ``functax[jax]`` extra; `functax.filter` loads it lazily, so the
NumPy-only filters still import without JAX.
"""

from __future__ import annotations

from functax._src._backend import is_tracer, require_jax


require_jax(__name__)

import abc
import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import einx
import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.core
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, Complex, Float, Int, Shaped

from functax._src.filter._boundary import check_boundary, per_axis
from functax._src.filter._separable import box_kernel, gaussian_kernel
from functax._src.geometry._types import AffineGrid, RectilinearGrid
from functax.exceptions import GeometryError, ValidationError


__all__ = [
    "SELF_ADJOINT_BOUNDARIES",
    "BoxFilter",
    "Correlation",
    "FFTFilter",
    "FilterPlan",
    "FourierFilterPlan",
    "GaussianFilter",
    "SeparableFilterPlan",
]


SELF_ADJOINT_BOUNDARIES: tuple[str, ...] = ("reflect", "wrap", "constant")
"""The boundary modes whose filter with a symmetric kernel is a symmetric matrix."""


# --- the boundary extension E as an index map -----------------------------------


def gather_index(n: int, radius: int, boundary: str) -> Int[np.ndarray, "cell tap"]:
    """The index E(p + j) of tap j = −r … r at cell p, on one axis of n cells.

    SciPy's extensions of ``a b c d``: reflect ``d c b a | a b c d | d c b a``
    (period 2n), mirror ``d c b | a b c d | c b a`` (period 2n − 2), nearest
    ``a a a | a b c d | d d d``, wrap ``a b c d | a b c d`` (period n), and
    constant, whose taps past the edge point at index n, a zero cell appended
    to the field.

    Examples:
        >>> from functax._src.filter._plans import gather_index
        >>> gather_index(4, 2, "reflect")[0].tolist()
        [1, 0, 0, 1, 2]
        >>> gather_index(4, 2, "constant")[0].tolist()
        [4, 4, 0, 1, 2]
    """
    cells = np.arange(n)
    offsets = np.arange(-radius, radius + 1)
    # p + j
    raw = einx.add("cell, tap -> cell tap", cells, offsets)
    if boundary == "reflect":
        period = 2 * n
        folded = np.mod(raw, period)
        return np.where(folded < n, folded, period - 1 - folded)
    if boundary == "mirror":
        if n == 1:
            return np.zeros_like(raw)
        period = 2 * n - 2
        folded = np.mod(raw, period)
        return np.where(folded < n, folded, period - folded)
    if boundary == "nearest":
        return np.clip(raw, 0, n - 1)
    if boundary == "wrap":
        return np.mod(raw, n)
    # constant: taps off the grid read the appended zero cell
    inside = (raw >= 0) & (raw < n)
    return np.where(inside, raw, n)


def _grid_shape(grid: Any) -> tuple[int, ...]:
    """The shape of an `AffineGrid` or a `RectilinearGrid`."""
    if not isinstance(grid, AffineGrid | RectilinearGrid):
        msg = (
            "'grid' must be an AffineGrid or a RectilinearGrid, got "
            f"{type(grid).__name__}"
        )
        raise GeometryError(msg)
    return tuple(grid.shape)


def _host_mask(mask: Any, shape: tuple[int, ...]) -> np.ndarray | None:
    """``mask`` as a boolean NumPy array of the grid's shape, or ``None``."""
    if mask is None:
        return None
    if is_tracer(mask):
        msg = (
            "'mask' is traced; a plan freezes its mask on the host, so build it "
            "outside jit"
        )
        raise ValidationError(msg)
    host = np.asarray(mask)
    if host.shape != shape or host.dtype != np.bool_:
        msg = (
            f"'mask' must be a boolean array of the grid's shape {shape}, got "
            f"{host.dtype} of shape {host.shape}"
        )
        raise ValidationError(msg)
    return host


def _check_min_weight(min_weight: float) -> None:
    if not (math.isfinite(min_weight) and min_weight >= 0):
        msg = f"'min_weight' must be finite and non-negative, got {min_weight!r}"
        raise ValidationError(msg)


# --- the plans ----------------------------------------------------------------


def _apply_impl(plan: FilterPlan, field: Any) -> Any:
    """B_m f, the primal rule of the filter primitive."""
    return plan._linear(field)


@eqxi.filter_primitive_def
def _apply_abstract(plan: FilterPlan, field: Any) -> Any:
    """B_m f has the shape and dtype of f."""
    del plan
    return jax.core.ShapedArray(field.shape, field.dtype)


@eqxi.filter_primitive_jvp
def _apply_jvp(primals: Any, tangents: Any) -> Any:
    """B_m is linear in f, so its tangent map is B_m itself; the plan is constant."""
    plan, field = primals
    _, field_tangent = tangents
    out = eqxi.filter_primitive_bind(_apply_p, plan, field)
    if field_tangent is None:
        return out, None
    tangent = eqxi.filter_primitive_bind(_apply_p, plan, field_tangent)
    return out, tangent


@eqxi.filter_primitive_transpose(materialise_zeros=True)
def _apply_transpose(inputs: Any, cotangent: Any) -> Any:
    """The transpose of B_m is the hand-written `FilterPlan.adjoint`."""
    plan, _ = inputs
    no_plan_cotangent = jax.tree_util.tree_map(lambda _: None, plan)
    return no_plan_cotangent, plan.adjoint(cotangent)


# B_m as one linear primitive: jvp, jacfwd and linear_transpose see a linear
# map, and reverse mode transposes it with `adjoint`, never the gather
_apply_p = eqxi.create_vprim(
    "functax_filter_plan",
    eqxi.filter_primitive_def(_apply_impl),
    _apply_abstract,
    _apply_jvp,
    _apply_transpose,
)


def _apply_linear(field: Any, plan: FilterPlan) -> Any:
    """B_m f through the filter primitive."""
    return eqxi.filter_primitive_bind(_apply_p, plan, field)


class FilterPlan(eqx.Module):
    """A frozen linear filter B_m on a grid and its transpose B_mᵀ.

    Without a mask B = K, the correlation with the boundary extension. With a
    mask m, B_m f = K(m f) / (K m), the normalised convolution, and
    B_mᵀ g = m Kᵀ(g / (K m)); cells where K m < ``min_weight`` are invalid,
    read NaN in `__call__` and 0 in `operator`. A field has the grid's axes
    last and any leading batch axes. `__call__` is one linear primitive in
    the field: forward mode (``jax.jvp``, ``jax.jacfwd``) applies B_m to the
    tangent, and reverse mode and ``jax.linear_transpose`` call `adjoint`, so
    they never transpose the gather. The plan's own arrays are constants and
    get no derivative.

    The NaN of a field is not a gap here: the mask is frozen with the plan,
    so pass the cells to skip as ``mask`` when the plan is built.

    Attributes:
        mask: m, true where a cell is valid, or ``None`` for every cell.
        denominator: K m, or ``None`` without a mask.
        self_adjoint: Whether B is a symmetric matrix (every boundary in
            reflect, wrap or constant, a symmetric kernel, no mask); its
            `adjoint` then reuses the forward pass.
    """

    mask: Bool[Array, "*grid"] | None
    denominator: Float[Array, "*grid"] | None
    self_adjoint: bool = eqx.field(static=True)

    @property
    @abc.abstractmethod
    def grid_shape(self) -> tuple[int, ...]:
        """The shape of the grid."""

    @abc.abstractmethod
    def _correlate(self, field: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        """K f, the plain filter on the grid's trailing axes."""

    @abc.abstractmethod
    def _correlate_adjoint(
        self, field: Float[Array, "*shape"]
    ) -> Float[Array, "*shape"]:
        """Kᵀ g, scattering back through the boundary extension."""

    def _weight(self, mask: Float[Array, "*grid"]) -> Float[Array, "*grid"]:
        """K m, the denominator; cells beyond a constant boundary count as valid."""
        return self._correlate(mask)

    @property
    def valid(self) -> Bool[Array, "*grid"] | None:
        """Whether each cell has K m ≥ ``min_weight``; ``None`` without a mask."""
        if self.denominator is None:
            return None
        return self.denominator > 0

    def _linear(self, field: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        """B_m f with 0 at invalid cells, the linear map of the plan."""
        field = jnp.asarray(field)
        if self.mask is None or self.denominator is None:
            return self._correlate(field)
        zero = jnp.zeros((), field.dtype)
        # m f
        masked = jnp.where(self.mask, field, zero)
        # K (m f)
        numerator = self._correlate(masked)
        valid = self.denominator > 0
        one = jnp.ones((), field.dtype)
        safe = jnp.where(valid, self.denominator, one).astype(field.dtype)
        # K (m f) / (K m), 0 where K m is below the floor
        return jnp.where(valid, numerator / safe, zero)

    def __call__(self, field: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        """B_m f = K(m f) / (K m), NaN where K m < ``min_weight``.

        Args:
            field: f, with the grid's axes last.

        Returns:
            B_m f, the shape and dtype of ``field``.
        """
        field = jnp.asarray(field)
        filtered = _apply_linear(field, self)
        if self.denominator is None:
            return filtered
        nan = jnp.asarray(jnp.nan, dtype=filtered.dtype)
        valid = self.denominator > 0
        return jnp.where(valid, filtered, nan)

    def adjoint(self, residual: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        """B_mᵀ g = m Kᵀ(g / (K m)), invalid cells contributing nothing.

        A ``self_adjoint`` plan reuses the forward pass, Bᵀ = B.

        Args:
            residual: g, with the grid's axes last.

        Returns:
            B_mᵀ g, the shape and dtype of ``residual``.
        """
        residual = jnp.asarray(residual)
        if self.self_adjoint:
            return self._correlate(residual)
        if self.mask is None or self.denominator is None:
            return self._correlate_adjoint(residual)
        zero = jnp.zeros((), residual.dtype)
        valid = self.denominator > 0
        one = jnp.ones((), residual.dtype)
        safe = jnp.where(valid, self.denominator, one).astype(residual.dtype)
        # g / (K m), 0 at invalid cells
        scaled = jnp.where(valid, residual / safe, zero)
        # Kᵀ (g / (K m))
        scattered = self._correlate_adjoint(scaled)
        # m Kᵀ (g / (K m))
        return jnp.where(self.mask, scattered, zero)

    def operator(self, dtype: Any = None) -> lx.FunctionLinearOperator:
        """B_m on the flattened grid, tagged symmetric when ``self_adjoint``.

        Invalid cells are 0. The transpose of the lineax operator is the
        linear transpose of the forward pass, which equals `adjoint`.

        Args:
            dtype: The dtype of the flat field; the denominator's (or float64
                in 64-bit mode, else float32) by default.

        Returns:
            A ``lineax.FunctionLinearOperator`` from ℝᴺ to ℝᴺ, N the number
            of grid cells.
        """
        shape = self.grid_shape
        if dtype is None:
            dtype = (
                self.denominator.dtype
                if self.denominator is not None
                else jnp.zeros(()).dtype
            )
        size = math.prod(shape)
        structure = jax.ShapeDtypeStruct((size,), dtype)
        names = " ".join(f"axis{index}" for index in range(len(shape)))
        sizes: dict[str, Any] = {f"axis{index}": n for index, n in enumerate(shape)}

        def apply(flat: Float[Array, " cell"]) -> Float[Array, " cell"]:
            field = einx.id(f"({names}) -> {names}", flat, **sizes)
            filtered = self._linear(field)
            return einx.id(f"{names} -> ({names})", filtered)

        tags = (lx.symmetric_tag,) if self.self_adjoint else ()
        return lx.FunctionLinearOperator(apply, structure, tags=tags)


class SeparableFilterPlan(FilterPlan):
    """A filter that correlates with 1-D taps along each grid axis in turn.

    K = K₁ ⋯ K_D, one pass per axis: along axis d, (K_d f)(p) = ∑ⱼ kⱼ f(E(p + j)),
    with the boundary extension E as the index map ``gather[d]``; its adjoint
    scatters k-weighted values back through the same map with addition.

    Attributes:
        taps: The 2r + 1 taps k of each axis.
        gather: E(p + j) of each axis, (N_d, 2r_d + 1); index N_d is the zero
            cell of a constant boundary.
    """

    taps: tuple[Float[Array, " _tap"], ...]
    gather: tuple[Int[Array, "_cell _tap"], ...]

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return tuple(index.shape[0] for index in self.gather)

    def _correlate(self, field: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        return self._correlate_filled(field, 0.0)

    def _weight(self, mask: Float[Array, "*grid"]) -> Float[Array, "*grid"]:
        # beyond a constant boundary the cells are valid, as in `gaussian_filter`
        return self._correlate_filled(mask, 1.0)

    def _correlate_filled(
        self, field: Float[Array, "*shape"], fill: float
    ) -> Float[Array, "*shape"]:
        """K f with ``fill`` in the cells beyond a constant boundary."""
        n_axes = len(self.gather)
        for d, (taps, gather) in enumerate(zip(self.taps, self.gather, strict=True)):
            axis = field.ndim - n_axes + d
            moved = jnp.moveaxis(field, axis, -1)
            beyond = jnp.full((*moved.shape[:-1], 1), fill, moved.dtype)
            # the field with one cell appended, read by a constant boundary
            extended = jnp.concatenate([moved, beyond], axis=-1)
            # f(E(p + j))
            gathered = extended[..., gather]
            weights = taps.astype(field.dtype)
            # ∑ⱼ kⱼ f(E(p + j))
            summed = einx.dot("... cell tap, tap -> ... cell", gathered, weights)
            field = jnp.moveaxis(summed, -1, axis)
        return field

    def _correlate_adjoint(
        self, field: Float[Array, "*shape"]
    ) -> Float[Array, "*shape"]:
        n_axes = len(self.gather)
        passes = list(enumerate(zip(self.taps, self.gather, strict=True)))
        for d, (taps, gather) in reversed(passes):
            axis = field.ndim - n_axes + d
            n = gather.shape[0]
            moved = jnp.moveaxis(field, axis, -1)
            weights = taps.astype(field.dtype)
            # kⱼ g(p)
            spread = einx.multiply("... cell, tap -> ... cell tap", moved, weights)
            # E* scatters back with addition, into N + 1 cells
            empty = jnp.zeros((*moved.shape[:-1], n + 1), moved.dtype)
            scattered = empty.at[..., gather].add(spread)
            # drop the zero cell of a constant boundary
            field = jnp.moveaxis(scattered[..., :n], -1, axis)
        return field


class FourierFilterPlan(FilterPlan):
    """A periodic filter applied as a multiplier H in Fourier space.

    K f = Re 𝓕⁻¹[H · 𝓕[f]] over the grid's axes, and Kᵀ g = Re 𝓕⁻¹[H̄ · 𝓕[g]],
    with H̄ the complex conjugate. The boundary is periodic.

    Attributes:
        response: H on the frequencies of ``numpy.fft.fftn`` of the grid.
    """

    response: Complex[Array, "*grid"]

    @property
    def grid_shape(self) -> tuple[int, ...]:
        return tuple(self.response.shape)

    def _multiply(
        self, field: Float[Array, "*shape"], response: Any
    ) -> Float[Array, "*shape"]:
        n_axes = self.response.ndim
        axes = tuple(range(field.ndim - n_axes, field.ndim))
        spectrum = jnp.fft.fftn(field, axes=axes)
        # H · 𝓕[f], broadcast over the leading batch axes
        product = spectrum * response
        filtered = jnp.fft.ifftn(product, axes=axes)
        return jnp.real(filtered).astype(field.dtype)

    def _correlate(self, field: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
        return self._multiply(field, self.response)

    def _correlate_adjoint(
        self, field: Float[Array, "*shape"]
    ) -> Float[Array, "*shape"]:
        conjugate = jnp.conj(self.response)
        return self._multiply(field, conjugate)


# --- the schemes -----------------------------------------------------------------


def _freeze_separable(
    shape: tuple[int, ...],
    taps: Sequence[np.ndarray],
    boundaries: tuple[str, ...],
    mask: np.ndarray | None,
    min_weight: float,
) -> SeparableFilterPlan:
    """The `SeparableFilterPlan` of host taps and boundaries on one grid."""
    gathers = []
    for n, axis_taps, boundary in zip(shape, taps, boundaries, strict=True):
        radius = axis_taps.shape[0] // 2
        gathers.append(jnp.asarray(gather_index(n, radius, boundary)))
    taps_tuple = tuple(jnp.asarray(axis_taps) for axis_taps in taps)
    symmetric = all(np.allclose(t, t[::-1], rtol=0, atol=0) for t in taps)
    self_adjoint = (
        mask is None
        and symmetric
        and all(b in SELF_ADJOINT_BOUNDARIES for b in boundaries)
    )
    plain = SeparableFilterPlan(
        mask=None,
        denominator=None,
        self_adjoint=self_adjoint,
        taps=taps_tuple,
        gather=tuple(gathers),
    )
    if mask is None:
        return plain
    return _with_mask(plain, mask, min_weight)


def _with_mask(plan: FilterPlan, mask: np.ndarray, min_weight: float) -> Any:
    """``plan`` with its mask m and denominator K m, 0 where K m < min_weight.

    Beyond a constant boundary the cells count as valid with value 0, as in
    `gaussian_filter` with a mask, so K m reads 1 there.
    """
    weights = jnp.asarray(mask, dtype=jnp.zeros(()).dtype)
    # K m, cut to 0 below the floor so the cell is invalid
    denominator = plan._weight(weights)
    denominator = jnp.where(denominator >= min_weight, denominator, 0.0)
    return dataclasses.replace(
        plan, mask=jnp.asarray(mask), denominator=denominator, self_adjoint=False
    )


class _SeparableScheme(eqx.Module):
    """A separable filter's settings: taps per axis, a boundary, a floor."""

    @abc.abstractmethod
    def taps(self, n_axes: int) -> tuple[np.ndarray, ...]:
        """The 1-D taps of each of ``n_axes`` axes, odd length, float64."""

    def _plan(self, grid: Any, mask: Any, boundary: Any, min_weight: float) -> Any:
        shape = _grid_shape(grid)
        _check_min_weight(min_weight)
        host_mask = _host_mask(mask, shape)
        boundaries = tuple(
            check_boundary(b) for b in per_axis(boundary, len(shape), "boundary")
        )
        taps = self.taps(len(shape))
        return _freeze_separable(shape, taps, boundaries, host_mask, min_weight)


class GaussianFilter(_SeparableScheme):
    """A separable Gaussian blur, frozen against a grid by `plan`.

    The plan applies Bf = R_Ω(k ⋆ Ef) with the taps of `gaussian_kernel` per
    axis (SciPy's radius rule, so it equals ``scipy.ndimage.gaussian_filter``
    with ``cval=0``), or with a mask m the normalised convolution
    B_m f = k ⋆ (m f) / (k ⋆ m).

    Args:
        sigma: σ per grid axis (or one for all), in grid cells.
        truncate: The half-width of the taps in units of σ.
        boundary: The extension E per axis (or one for all), SciPy's names.
        min_weight: Cells where k ⋆ m falls below this are invalid.

    Raises:
        ValidationError: When planned, if a σ or ``truncate`` is negative or
            not finite, a boundary is unknown, or ``min_weight`` is negative.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import AffineGrid
        >>> from functax.filter import GaussianFilter
        >>> grid = AffineGrid([1.0, 0.0, 0.0, 0.0, -1.0, 0.0], (8, 8))
        >>> plan = GaussianFilter(1.5).plan(grid)
        >>> plan.self_adjoint, bool(jnp.allclose(plan(jnp.ones((8, 8))), 1.0))
        (True, True)
        >>> GaussianFilter(1.5, boundary="nearest").plan(grid).self_adjoint
        False
    """

    sigma: float | tuple[float, ...] = eqx.field(static=True)
    truncate: float = eqx.field(static=True, default=4.0)
    boundary: str | tuple[str, ...] = eqx.field(static=True, default="reflect")
    min_weight: float = eqx.field(static=True, default=1e-6)

    def taps(self, n_axes: int) -> tuple[np.ndarray, ...]:
        sigmas = per_axis(self.sigma, n_axes, "sigma")
        return tuple(
            gaussian_kernel(float(s), truncate=float(self.truncate)) for s in sigmas
        )

    def plan(
        self, grid: AffineGrid | RectilinearGrid, *, mask: ArrayLike | None = None
    ) -> SeparableFilterPlan:
        """Freeze the taps, the boundary index maps and k ⋆ m for one grid.

        Algorithm:
            1. Build the taps kₐ of each axis with `gaussian_kernel`.
            2. Build the gather index of E per axis from its boundary mode.
            3. With a mask, compute and keep the denominator k ⋆ m.
            4. Set ``self_adjoint`` when every mode is reflect, wrap or
               constant and there is no mask.

        Args:
            grid: The grid the field lives on (its shape is what matters).
            mask: m, true where a cell is valid, the grid's shape; ``None``
                means every cell.

        Returns:
            The `SeparableFilterPlan`.

        Raises:
            GeometryError: If ``grid`` is not an `AffineGrid` or a
                `RectilinearGrid`.
            ValidationError: If ``mask`` is traced or not a boolean array of
                the grid's shape, or a setting is malformed.
        """
        return self._plan(grid, mask, self.boundary, self.min_weight)


class BoxFilter(_SeparableScheme):
    """A separable moving average over an odd box, frozen against a grid by `plan`.

    Args:
        size: The box length per grid axis (or one for all), odd.
        boundary: The extension E per axis (or one for all), SciPy's names.
        min_weight: Cells where k ⋆ m falls below this are invalid.

    Raises:
        ValidationError: When planned, if a size is not odd and positive, a
            boundary is unknown, or ``min_weight`` is negative.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import AffineGrid
        >>> from functax.filter import BoxFilter
        >>> grid = AffineGrid([1.0, 0.0, 0.0, 0.0, -1.0, 0.0], (5, 6))
        >>> plan = BoxFilter(3, boundary="wrap").plan(grid)
        >>> plan(jnp.ones((2, 5, 6))).shape, plan.self_adjoint
        ((2, 5, 6), True)
    """

    size: int | tuple[int, ...] = eqx.field(static=True)
    boundary: str | tuple[str, ...] = eqx.field(static=True, default="reflect")
    min_weight: float = eqx.field(static=True, default=1e-6)

    def taps(self, n_axes: int) -> tuple[np.ndarray, ...]:
        sizes = per_axis(self.size, n_axes, "size")
        return tuple(box_kernel(int(s)) for s in sizes)

    def plan(
        self, grid: AffineGrid | RectilinearGrid, *, mask: ArrayLike | None = None
    ) -> SeparableFilterPlan:
        """Freeze the box taps, the boundary index maps and k ⋆ m for one grid.

        Args:
            grid: The grid the field lives on.
            mask: m, true where a cell is valid; ``None`` means every cell.

        Returns:
            The `SeparableFilterPlan`.

        Raises:
            GeometryError: If ``grid`` is not an `AffineGrid` or a
                `RectilinearGrid`.
            ValidationError: If ``mask`` is malformed, or a setting is.
        """
        return self._plan(grid, mask, self.boundary, self.min_weight)


class Correlation(_SeparableScheme):
    """Correlation with any 1-D taps per axis, frozen against a grid by `plan`.

    (K_d f)(p) = ∑ⱼ kⱼ f(E(p + j)), j = −r … r, along each axis in turn. The
    taps need not be symmetric or sum to 1 (a difference); a plan is
    ``self_adjoint`` only when they are symmetric. A kernel that is not
    separable goes through `FFTFilter`.

    Args:
        taps: The 2r + 1 taps, one 1-D array for every axis or one per axis.
        boundary: The extension E per axis (or one for all), SciPy's names.
        min_weight: Cells where k ⋆ m falls below this are invalid.

    Raises:
        ValidationError: When planned, if a set of taps is not 1-D, finite
            and of odd length, or another setting is malformed.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import RectilinearGrid, Axis
        >>> from functax.filter import Correlation
        >>> grid = RectilinearGrid([Axis(jnp.arange(5.0))])
        >>> difference = Correlation(
        ...     jnp.array([-0.5, 0.0, 0.5]), boundary="nearest"
        ... )
        >>> plan = difference.plan(grid)
        >>> plan(jnp.arange(5.0)).tolist(), plan.self_adjoint
        ([0.5, 1.0, 1.0, 1.0, 0.5], False)
    """

    taps_per_axis: tuple[Float[Array, " _tap"], ...] | Float[Array, " tap"]
    boundary: str | tuple[str, ...] = eqx.field(static=True, default="reflect")
    min_weight: float = eqx.field(static=True, default=1e-6)

    def __init__(
        self,
        taps: ArrayLike | Sequence[ArrayLike],
        *,
        boundary: str | Sequence[str] = "reflect",
        min_weight: float = 1e-6,
    ) -> None:
        if isinstance(taps, list | tuple):
            self.taps_per_axis = tuple(jnp.asarray(t) for t in taps)
        else:
            self.taps_per_axis = jnp.asarray(taps)
        self.boundary = boundary if isinstance(boundary, str) else tuple(boundary)
        self.min_weight = min_weight

    def taps(self, n_axes: int) -> tuple[np.ndarray, ...]:
        if isinstance(self.taps_per_axis, tuple):
            given = per_axis(self.taps_per_axis, n_axes, "taps")
        else:
            given = (self.taps_per_axis,) * n_axes
        host = []
        for axis_taps in given:
            if is_tracer(axis_taps):
                msg = "'taps' is traced; build the plan outside jit"
                raise ValidationError(msg)
            values = np.asarray(axis_taps, dtype=np.float64)
            valid = values.ndim == 1 and values.shape[0] % 2 == 1
            if not valid or not np.all(np.isfinite(values)):
                msg = (
                    "'taps' must be finite, 1-D and of odd length, got shape "
                    f"{values.shape}"
                )
                raise ValidationError(msg)
            host.append(values)
        return tuple(host)

    def plan(
        self, grid: AffineGrid | RectilinearGrid, *, mask: ArrayLike | None = None
    ) -> SeparableFilterPlan:
        """Freeze the taps, the boundary index maps and k ⋆ m for one grid.

        Args:
            grid: The grid the field lives on.
            mask: m, true where a cell is valid; ``None`` means every cell.

        Returns:
            The `SeparableFilterPlan`.

        Raises:
            GeometryError: If ``grid`` is not an `AffineGrid` or a
                `RectilinearGrid`.
            ValidationError: If ``mask`` is malformed, or a setting is.
        """
        return self._plan(grid, mask, self.boundary, self.min_weight)


class FFTFilter(eqx.Module):
    """A periodic filter given by its Fourier multiplier, frozen by `plan`.

    K f = Re 𝓕⁻¹[H · 𝓕[f]] on the frequencies of ``numpy.fft.fftn`` of the
    grid, so the boundary is periodic (``"wrap"``). The plan is
    ``self_adjoint`` when H is real and there is no mask.

    Args:
        response: H, one value per frequency of the grid's ``fftn``, the
            grid's shape; real or complex.
        min_weight: Cells where K m falls below this are invalid.

    Raises:
        ValidationError: When planned, if ``response`` does not have the
            grid's shape or is not finite.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from functax.geometry import RectilinearGrid, Axis
        >>> from functax.filter import FFTFilter
        >>> grid = RectilinearGrid([Axis(jnp.arange(8.0))])
        >>> # keep the mean and the first harmonic
        >>> frequency = np.abs(np.fft.fftfreq(8))
        >>> low_pass = FFTFilter(jnp.asarray(frequency <= 0.125, dtype=float))
        >>> plan = low_pass.plan(grid)
        >>> plan.self_adjoint, bool(jnp.allclose(plan(jnp.ones(8)), 1.0))
        (True, True)
    """

    response: Shaped[Array, "*grid"]
    min_weight: float = eqx.field(static=True, default=1e-6)

    def plan(
        self, grid: AffineGrid | RectilinearGrid, *, mask: ArrayLike | None = None
    ) -> FourierFilterPlan:
        """Freeze the multiplier and K m for one grid.

        Args:
            grid: The grid the field lives on.
            mask: m, true where a cell is valid; ``None`` means every cell.

        Returns:
            The `FourierFilterPlan`.

        Raises:
            GeometryError: If ``grid`` is not an `AffineGrid` or a
                `RectilinearGrid`.
            ValidationError: If ``response`` or ``mask`` is malformed.
        """
        shape = _grid_shape(grid)
        _check_min_weight(self.min_weight)
        host_mask = _host_mask(mask, shape)
        if is_tracer(self.response):
            msg = "'response' is traced; build the plan outside jit"
            raise ValidationError(msg)
        response = np.asarray(self.response)
        if response.shape != shape or not np.all(np.isfinite(response)):
            msg = (
                f"'response' must be finite with the grid's shape {shape}, got "
                f"shape {response.shape}"
            )
            raise ValidationError(msg)
        real = bool(np.all(np.imag(response) == 0))
        plain = FourierFilterPlan(
            mask=None,
            denominator=None,
            self_adjoint=real and host_mask is None,
            response=jnp.asarray(response, dtype=jnp.result_type(response, 1j)),
        )
        if host_mask is None:
            return plain
        return _with_mask(plain, host_mask, self.min_weight)
