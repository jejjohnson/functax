"""Radial basis function interpolation: a kernel, a polynomial tail, one solve.

The interpolant f̂(x) = ∑ⱼ cⱼ k(x, xⱼ) + ∑ₚ bₚ pₚ(x), with j = 1, …, N over the
sources and p = 1, …, N_tail over the tail monomials, is fitted once per field
by `KernelSolve` and read at the targets by a dense `KernelReadout`,
H = [K_*X P_*], so an `RBF` plan is a `Plan` like any other, with an adjoint
and a lineax operator. With ``neighbors=Q`` each target solves the same system on
its Q nearest sources instead, and the plan is a sparse `Stencil` of Q taps.
"""

from __future__ import annotations

from functax._src._backend import is_tracer, require_jax


require_jax(__name__)

import itertools
import math
from collections.abc import Callable
from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from functax._src.geometry._types import Points, RectilinearGrid
from functax._src.interp._fit import Identity, KernelSolve
from functax._src.interp._kernels import (
    Kernel,
    Polyharmonic,
    Wendland,
    kernel_matrix,
)
from functax._src.interp._neighbourhood import nearest_sources
from functax._src.interp._plan import Plan
from functax._src.interp._policies import Policies
from functax._src.interp._schemes import Scheme
from functax._src.interp._stencil import Readout, Stencil
from functax._src.interp._tensor import _target_coordinates
from functax._typing import Shape
from functax.exceptions import GeometryError, PolicyError, ValidationError


__all__ = [
    "RBF",
    "KernelReadout",
    "KernelSystem",
    "PolynomialTail",
    "kernel_system",
]


type Tail = Callable[[Float[Array, "obs dim"]], Float[Array, "obs term"]]
"""P(X), the tail or drift matrix: one row per point of X, one column per term."""


class KernelReadout(Readout):
    """The dense read-out of a kernel scheme: f̂(X_*) = K_*X c + P_* b.

    Row i holds the cross-kernel k(x_{*,i}, xⱼ) to every source j and the
    tail terms pₚ(x_{*,i}), so H = [K_*X P_*] ∈ ℝ^{M×(N+N_tail)}; its adjoint
    takes a residual r ∈ ℝ^M to Hᵀ r = [K_*Xᵀ r; P_*ᵀ r]. Invalid rows
    (padding targets) are zero.

    Args:
        matrix: H, the (M, N + N_tail) read-out.
        valid: Whether each row is a real target; all true when ``None``.

    Raises:
        ValidationError: If ``matrix`` is not 2-D and floating, or ``valid``
            is not boolean with one entry per row.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.interp import KernelReadout
        >>> read = KernelReadout(jnp.array([[1.0, 2.0, 1.0], [0.0, 1.0, 1.0]]))
        >>> read.apply(jnp.array([1.0, 1.0, 2.0])).tolist()
        [5.0, 3.0]
        >>> read.apply_adjoint(jnp.array([1.0, 1.0])).tolist()
        [1.0, 3.0, 2.0]
    """

    matrix: Float[Array, "target coefficient"]
    valid: Bool[Array, " target"]

    def __init__(
        self,
        matrix: Float[Array, "target coefficient"],
        valid: Bool[Array, " target"] | None = None,
    ) -> None:
        matrix = jnp.asarray(matrix)
        if matrix.ndim != 2:
            msg = f"'matrix' must be 2-D (target, coefficient), got {matrix.shape}"
            raise ValidationError(msg)
        if not jnp.issubdtype(matrix.dtype, jnp.floating):
            msg = f"'matrix' must have a floating dtype, got {matrix.dtype}"
            raise ValidationError(msg)
        n_target = matrix.shape[0]
        valid = jnp.ones(n_target, dtype=bool) if valid is None else valid
        valid = jnp.asarray(valid)
        if valid.shape != (n_target,) or valid.dtype != jnp.bool_:
            msg = (
                f"'valid' must be boolean with shape ({n_target},), got "
                f"{valid.dtype} {valid.shape}"
            )
            raise ValidationError(msg)
        self.matrix = matrix
        self.valid = valid

    @staticmethod
    def _check_last_axis(array: Float[Array, "*shape"], size: int, name: str) -> None:
        if array.ndim < 1 or array.shape[-1] != size:
            msg = (
                f"'{name}' must have a last axis of length {size}, "
                f"got shape {array.shape}"
            )
            raise ValidationError(msg)

    def apply(
        self, coefficients: Float[Array, "*batch coefficient"]
    ) -> Float[Array, "*batch target"]:
        """f̂(X_*) = H [c; b] = K_*X c + P_* b, over any leading batch dims.

        Raises:
            ValidationError: If the last axis of ``coefficients`` is not
                N + N_tail.
        """
        coefficients = jnp.asarray(coefficients)
        self._check_last_axis(coefficients, self.matrix.shape[1], "coefficients")
        # f̂(X_*) = H [c; b]
        return einx.dot(
            "... coefficient, target coefficient -> ... target",
            coefficients,
            self.matrix,
        )

    def apply_adjoint(
        self, residual: Float[Array, "*batch target"]
    ) -> Float[Array, "*batch coefficient"]:
        """Hᵀ r = [K_*Xᵀ r; P_*ᵀ r], over any leading batch dims.

        Raises:
            ValidationError: If the last axis of ``residual`` is not M.
        """
        residual = jnp.asarray(residual)
        self._check_last_axis(residual, self.matrix.shape[0], "residual")
        # Hᵀ r
        return einx.dot(
            "... target, target coefficient -> ... coefficient",
            residual,
            self.matrix,
        )

    def operator(self) -> lx.MatrixLinearOperator:
        """H as an (M, N + N_tail) lineax operator."""
        return lx.MatrixLinearOperator(self.matrix)


def _monomial_powers(n_dims: int, degree: int) -> tuple[tuple[int, ...], ...]:
    """The exponents of every monomial in D variables of total degree ≤ ``degree``."""
    powers = []
    for total in range(degree + 1):
        for dims in itertools.combinations_with_replacement(range(n_dims), total):
            powers.append(tuple(dims.count(dim) for dim in range(n_dims)))
    return tuple(powers)


class PolynomialTail(eqx.Module):
    """The monomials pₚ(x) = ∏_d x̃_d^{a_{p,d}} of bounded degree, in scaled coordinates.

    For d = 1, …, D over the coordinates, x̃ = (x − x_mid)/x_half maps the
    bounding box of the sources onto [−1, 1]ᴰ (an axis of zero extent keeps
    x_half = 1), as SciPy's ``RBFInterpolator`` does; the span, and so the
    interpolant, is the same as for the raw monomials, but the tail matrix is
    far better conditioned.

    Args:
        shift: x_mid, the centre of the sources' bounding box.
        scale: x_half, its half-widths.
        powers: The exponents a_p ∈ ℕᴰ of each of the N_tail monomials.

    Examples:
        The degree-1 tail of three sources, scaled onto [−1, 1]²:

        >>> import jax.numpy as jnp
        >>> from functax._src.interp._rbf import PolynomialTail
        >>> sources = jnp.array([[0.0, 0.0], [2.0, 0.0], [0.0, 4.0]])
        >>> tail = PolynomialTail.from_sources(sources, 1)
        >>> tail.powers
        ((0, 0), (1, 0), (0, 1))
        >>> tail(sources).tolist()
        [[1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0]]

        An axis of zero extent keeps x_half = 1:

        >>> flat = PolynomialTail.from_sources(
        ...     jnp.array([[0.0, 1.0], [2.0, 1.0]]), 2
        ... )
        >>> flat.scale.tolist(), flat.n_terms
        ([1.0, 1.0], 6)
    """

    shift: Float[Array, " dim"]
    scale: Float[Array, " dim"]
    powers: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    @classmethod
    def from_sources(
        cls, sources: Float[Array, "source dim"], degree: int
    ) -> PolynomialTail:
        """The tail of degree ``degree`` ≥ 0, scaled to the sources' bounding box."""
        lower = einx.min("[source] dim", sources)
        upper = einx.max("[source] dim", sources)
        # x_mid = (x_max + x_min)/2
        shift = (upper + lower) / 2
        # x_half = (x_max − x_min)/2, or 1 on an axis of zero extent
        half_width = (upper - lower) / 2
        flat = half_width == 0
        one = jnp.ones((), half_width.dtype)
        scale = jnp.where(flat, one, half_width)
        powers = _monomial_powers(sources.shape[1], degree)
        return cls(shift, scale, powers)

    @property
    def n_terms(self) -> int:
        """N_tail, the number of monomials."""
        return len(self.powers)

    def __call__(self, points: Float[Array, "obs dim"]) -> Float[Array, "obs term"]:
        """P(X) with [P(X)]ᵢₚ = pₚ(xᵢ), one row per point xᵢ of X."""
        # x̃ = (x − x_mid)/x_half
        shifted = einx.subtract("obs dim, dim -> obs dim", points, self.shift)
        scaled = einx.divide("obs dim, dim -> obs dim", shifted, self.scale)
        ones = jnp.ones(points.shape[0], points.dtype)
        columns = []
        for power in self.powers:
            column = ones
            for dim, exponent in enumerate(power):
                if exponent:
                    # pₚ(x) = ∏_d x̃_d^{a_{p,d}}; integer powers, so the gradient
                    # at x̃ = 0 is finite
                    column = column * scaled[:, dim] ** exponent
            columns.append(column)
        # one column per monomial, however many the degree gives
        return jnp.column_stack(columns)


def _scattered_source(source: Any) -> Float[Array, "source dim"]:
    """The (N, D) coordinates of a `Points` source without padding."""
    if not isinstance(source, Points):
        msg = (
            f"'source' must be Points for a kernel scheme, got {type(source).__name__}"
        )
        raise GeometryError(msg)
    if source.valid is not None:
        msg = "'source' must not carry a 'valid' mask; drop the padding sources first"
        raise GeometryError(msg)
    return source.xy


def _targets(
    target: Any,
) -> tuple[Float[Array, "target dim"], Bool[Array, " target"], Shape | None]:
    """The target coordinates (padding set to 0), their validity, and a grid shape.

    Raises:
        GeometryError: If ``target`` is not `Points`, an `Axis` or a
            `RectilinearGrid`.
    """
    coordinates = _target_coordinates(None, target)
    n_target = coordinates.shape[0]
    valid = jnp.ones(n_target, dtype=bool)
    if isinstance(target, Points) and target.valid is not None:
        valid = target.valid
    zero = jnp.zeros((), coordinates.dtype)
    # padding rows read the origin, so no NaN enters the kernel matrices
    coordinates = einx.where(
        "target, target dim, -> target dim", valid, coordinates, zero
    )
    grid_shape = target.shape if isinstance(target, RectilinearGrid) else None
    return coordinates, valid, grid_shape


class KernelSystem(eqx.Module):
    """The pieces a kernel plan is built from: the fit, the read-out and the targets.

    Args:
        fit: The `KernelSolve`.
        read: The `KernelReadout` H = [K_*X P_*].
        targets: The target coordinates, padding at the origin.
        target_shape: The shape of a grid target, or ``None``.
    """

    fit: KernelSolve
    read: KernelReadout
    targets: Float[Array, "target dim"]
    target_shape: Shape | None = eqx.field(static=True)


def kernel_system(
    kernel: Kernel,
    source: Any,
    target: Any,
    *,
    tail_for: Callable[[Float[Array, "source dim"]], Tail | None],
    diagonal: float | int,
    solver: lx.AbstractLinearSolver | None,
    positive_definite: bool = True,
) -> KernelSystem:
    """Build the saddle-point fit and the dense read-out of a kernel scheme.

    Args:
        kernel: k.
        source: The `Points` sources (no padding).
        target: `Points` (padding allowed), an `Axis` or a `RectilinearGrid`.
        tail_for: Given the source coordinates, the tail P(X) (a
            `PolynomialTail` or a kriging drift), or ``None`` for no tail.
        diagonal: β ≥ 0, added to the diagonal of K_XX: the RBF smoothing,
            or the kriging nugget σ_ε².
        solver: The lineax solver of the inner system, or ``None`` for the
            `KernelSolve` default.
        positive_definite: Whether the inner system is positive definite.

    Returns:
        The `KernelSystem`.

    Raises:
        GeometryError: If the geometries are unsupported.
        ValidationError: If the kernel returns the wrong shape, or the tail
            has no fewer terms than there are sources.
    """
    sources = _scattered_source(source)
    coordinates, valid, target_shape = _targets(target)
    # --- the fit: K̃ = K_XX + βI and P on the sources ---
    # K_XX
    gram = kernel_matrix(kernel, sources, sources)
    if diagonal:
        identity = jnp.eye(gram.shape[0], dtype=gram.dtype)
        # K̃ = K_XX + βI
        gram = gram + diagonal * identity
    tail = tail_for(sources)
    source_terms = None if tail is None else tail(sources)
    fit = KernelSolve(
        gram, source_terms, solver=solver, positive_definite=positive_definite
    )
    # --- the read-out: H = [K_*X P_*] at the targets ---
    # K_*X
    cross = kernel_matrix(kernel, coordinates, sources)
    if tail is not None:
        # P_*
        target_terms = tail(coordinates)
        # H = [K_*X P_*]
        cross = einx.id("target a, target b -> target (a + b)", cross, target_terms)
    zero = jnp.zeros((), cross.dtype)
    matrix = einx.where(
        "target, target coefficient, -> target coefficient", valid, cross, zero
    )
    read = KernelReadout(matrix, valid)
    return KernelSystem(fit, read, coordinates, target_shape)


# entries of one block's (B, Q, Q) systems: 8 MiB each in float64
_BLOCK_ENTRIES = 2**20


def _tap_weights(
    kernel: Kernel,
    solver: lx.AbstractLinearSolver | None,
    point: Float[Array, " dim"],
    neighbours: Float[Array, "tap dim"],
    smoothing: Float[Array, ""] | None,
    degree: int,
    positive_definite: bool,
) -> Float[Array, " tap"]:
    """wᵢ = 𝒮ᵢᵀ [k_{*,i}; p_{*,i}] on the neighbourhood 𝒩ᵢ of one target."""
    point_row = einx.id("dim -> 1 dim", point)
    # --- the system on 𝒩ᵢ: K̃ = K_𝒩ᵢ𝒩ᵢ + βI and P_𝒩ᵢ, scaled to its box ---
    # K_𝒩ᵢ𝒩ᵢ
    gram = kernel_matrix(kernel, neighbours, neighbours)
    if smoothing is not None:
        identity = jnp.eye(gram.shape[0], dtype=gram.dtype)
        # K̃ = K_𝒩ᵢ𝒩ᵢ + βI
        gram = gram + smoothing * identity
    # k_{*,i}ᵀ, one row
    cross = kernel_matrix(kernel, point_row, neighbours)
    terms = None
    if degree >= 0:
        tail = PolynomialTail.from_sources(neighbours, degree)
        # P_𝒩ᵢ
        terms = tail(neighbours)
        # p_{*,i}ᵀ
        point_terms = tail(point_row)
        # [k_{*,i}ᵀ p_{*,i}ᵀ]
        cross = einx.id("1 a, 1 b -> 1 (a + b)", cross, point_terms)
    fit = KernelSolve(gram, terms, solver=solver, positive_definite=positive_definite)
    read_row = einx.id("1 coefficient -> coefficient", cross)
    # f̂(x_{*,i}) = [k_{*,i}ᵀ p_{*,i}ᵀ] 𝒮ᵢ(y_𝒩ᵢ), so wᵢ = 𝒮ᵢᵀ [k_{*,i}; p_{*,i}]
    return fit.apply_adjoint(read_row)


def _block_weights(
    kernel: Kernel,
    solver: lx.AbstractLinearSolver | None,
    points: Float[Array, "target dim"],
    neighbours: Float[Array, "target tap dim"],
    smoothing: Float[Array, ""] | None,
    degree: int,
    positive_definite: bool,
) -> Float[Array, "target tap"]:
    """The weights wᵢ of a block of targets, one local system each."""

    def one_target(
        point: Float[Array, " dim"], near: Float[Array, "tap dim"]
    ) -> Float[Array, " tap"]:
        return _tap_weights(
            kernel, solver, point, near, smoothing, degree, positive_definite
        )

    return jax.vmap(one_target)(points, neighbours)


# One compiled function for every plan with a functax kernel. Its cache is keyed
# by the kernel's class, the block shape and the dtype, not by the values of the
# kernel's settings or the numbers of sources and targets.
_shared_block_weights = eqx.filter_jit(_block_weights)

# functax's own kernels: everything their value depends on is in their fields
_SHARED_KERNELS = (Polyharmonic, Wendland)


def _as_weak_array(leaf: Any) -> Any:
    """A Python float as a weakly typed scalar array, any other leaf unchanged."""
    return jnp.asarray(leaf) if type(leaf) is float else leaf


def _local_weights(
    kernel: Kernel,
    solver: lx.AbstractLinearSolver | None,
    sources: Float[Array, "source dim"],
    targets: Float[Array, "target dim"],
    indices: Int[Array, "target tap"],
    *,
    smoothing: float | int,
    degree: int,
    positive_definite: bool,
) -> Float[Array, "target tap"]:
    """The weights wᵢ of every target, solved in blocks of one shape.

    Run eagerly, the M small solves would dispatch hundreds of operations and
    compile each one, so they run in one compiled function, on blocks of B
    targets, which bounds the memory and compiles once per block shape. B is a
    power of two, no larger than M rounded up and than the size that keeps the B
    systems of Q × Q near `_BLOCK_ENTRIES` entries, and the last block is padded.

    functax's own kernels share the compiled function between plans. A caller's
    kernel (or solver) may read a variable that changes between two plans,
    which a shared function would not see, so it gets a function of its own,
    compiled when the targets fill more than one block. A plan of one block, and
    traced coordinates (inside the caller's own trace), run as they are.
    """
    n_target, n_taps = indices.shape
    # a Python float would be a constant of the compiled function: one
    # compilation per value in a sweep over β or a kernel's width
    ridge = jnp.asarray(float(smoothing)) if smoothing else None
    traced = is_tracer(sources) or is_tracer(targets)
    largest = max(1, _BLOCK_ENTRIES // n_taps**2)
    largest = 2 ** (largest.bit_length() - 1)

    if type(kernel) in _SHARED_KERNELS and solver is None:
        settings = jax.tree.map(_as_weak_array, kernel)

        def compiled(
            points: Float[Array, "target dim"], near: Float[Array, "target tap dim"]
        ) -> Float[Array, "target tap"]:
            return _shared_block_weights(
                settings, None, points, near, ridge, degree, positive_definite
            )

        if traced:
            return compiled(targets, sources[indices])
    else:

        def solve(
            points: Float[Array, "target dim"], near: Float[Array, "target tap dim"]
        ) -> Float[Array, "target tap"]:
            return _block_weights(
                kernel, solver, points, near, ridge, degree, positive_definite
            )

        if traced or n_target <= largest:
            return solve(targets, sources[indices])
        compiled = eqx.filter_jit(solve)
    # the power of two at or above M, or the largest block
    block_size = min(largest, 2 ** (n_target - 1).bit_length())
    blocks = []
    for start in range(0, n_target, block_size):
        # the last block repeats its last target, whose weights are dropped
        rows = np.minimum(np.arange(start, start + block_size), n_target - 1)
        block = compiled(targets[rows], sources[indices[rows]])
        blocks.append(block)
    padded = jnp.concatenate(blocks)
    return padded[:n_target]


def _check_policies(policies: Policies) -> None:
    """Raise for policies defined only on local read-outs."""
    if policies.missing == "renormalise":
        msg = "a kernel scheme does not support missing='renormalise'"
        raise PolicyError(msg)


class RBF(Scheme):
    """Radial basis function interpolation: f̂(x) = ∑ⱼ cⱼ k(x, xⱼ) + ∑ₚ bₚ pₚ(x).

    With the kernel matrix K_XX ∈ ℝ^{N×N} of the N sources X, the smoothing
    β ≥ 0 and the matrix P = P(X) ∈ ℝ^{N×N_tail} of the N_tail monomials up to
    ``degree``, the weights c ∈ ℝ^N and b ∈ ℝ^{N_tail} solve

        [[K_XX + βI, P], [Pᵀ, 0]] [c; b] = [y; 0],

    and f̂(X_*) = K_*X c + P_* b at the M targets X_*, with P_* = P(X_*). With
    β = 0 the interpolant passes through the samples y ∈ ℝ^N; β > 0 trades
    that for smoothness. The plan's fit is a
    `KernelSolve` (factorised once, applied per field) and its read-out a
    dense `KernelReadout`, so the plan has an adjoint 𝒮ᵀ Hᵀ and a lineax
    operator like any other. It equals SciPy's ``RBFInterpolator`` for the
    same kernel, degree and smoothing (`Polyharmonic` holds SciPy's signs).
    Building costs O(N³) for the solve and O(MN) for the read-out; applying
    costs O(N² + MN) per field. Every target is valid (a kernel interpolant
    is defined everywhere), so ``outside`` and ``boundary`` do not apply.

    With ``neighbors=Q``, as SciPy's ``RBFInterpolator(neighbors=Q)``, each
    target i solves the same system on its Q nearest sources 𝒩ᵢ only
    (Q = |𝒩ᵢ|), with the tail scaled to their bounding box:

        [[K_𝒩ᵢ𝒩ᵢ + βI, P_𝒩ᵢ], [P_𝒩ᵢᵀ, 0]] [c; b] = [y_𝒩ᵢ; 0].

    With 𝒮ᵢ that local fit, k_{*,i} = k(X_𝒩ᵢ, x_{*,i}) ∈ ℝ^Q and p_{*,i} the
    tail terms at the target, the read-out is linear in y,
    f̂(x_{*,i}) = wᵢᵀ y_𝒩ᵢ with wᵢ = 𝒮ᵢᵀ [k_{*,i}; p_{*,i}], so the plan is a
    `Stencil` of Q taps per target with the identity fit and its own
    adjoint. Building costs O(M (Q + N_tail)³) and applying O(MQ) per
    field, so it scales to large gap-fill images. The neighbours come from a
    SciPy k-d tree on the host (the ``functax[scipy]`` extra) when the
    coordinates are concrete, and from a chunked brute force inside the trace
    otherwise, as for `InverseDistance`. The M solves run in a compiled
    function, on blocks of targets, so there is no need to split the targets
    by hand. A kernel of your own must therefore be traceable (no Python
    ``if`` on an array) once the targets fill more than one block, about 1000
    targets for Q = 32.

    Args:
        kernel: k, any `Kernel`: `Polyharmonic`, `Wendland`, or a callable
            returning an (M, N) array or lineax operator.
        degree: The polynomial tail's degree, −1 for none; ``None`` (the
            default) takes the kernel's ``min_degree`` (1 for the thin-plate
            spline), or no tail for a kernel without one. A degree below
            ``min_degree`` is allowed, as in SciPy, but the system is then
            not guaranteed to be solvable.
        smoothing: β ≥ 0, added to the diagonal of K_XX.
        solver: The lineax solver of the inner system on the tail's null
            space; ``None`` (the default) takes ``lineax.Cholesky()``, or
            ``lineax.LU()`` when ``degree`` is below ``min_degree`` and that
            system may be indefinite. With ``neighbors`` it solves each
            target's system.
        neighbors: Q, the number of nearest sources each target reads, or
            ``None`` (the default) for the global solve over all N.

    Raises:
        ValidationError: If ``kernel`` is not callable, ``degree`` is below
            −1, ``smoothing`` is not a non-negative finite number, or
            ``neighbors`` is not ``None`` or a positive integer.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Points
        >>> from functax.interp import RBF, Polyharmonic
        >>> sources = Points(
        ...     jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        ... )
        >>> plan = RBF(Polyharmonic(2)).plan(sources, sources)
        >>> data = jnp.array([1.0, 2.0, 3.0, 5.0])
        >>> bool(jnp.allclose(plan(data), data))
        True
        >>> # a degree-1 tail reproduces an affine field exactly
        >>> midpoint = RBF(Polyharmonic(2)).plan(
        ...     sources, Points(jnp.array([[0.5, 0.25]]))
        ... )
        >>> bool(
        ...     jnp.allclose(
        ...         midpoint(1.0 + sources.xy[:, 0] + 2.0 * sources.xy[:, 1]), 2.0
        ...     )
        ... )
        True
        >>> # a local RBF on the 4 nearest of 9 sources: 4 taps per target
        >>> import einx
        >>> rows, cols = jnp.meshgrid(jnp.arange(3.0), jnp.arange(3.0))
        >>> nine = Points(einx.id("a b, a b -> (a b) (1 + 1)", rows, cols))
        >>> local = RBF(Polyharmonic(2), neighbors=4).plan(
        ...     nine, Points(jnp.array([[0.25, 0.5]]))
        ... )
        >>> local.read.indices.shape
        (1, 4)
        >>> bool(jnp.allclose(local(1.0 + nine.xy[:, 0]), 1.25))
        True
    """

    kernel: Kernel
    # int | None rather than a narrower type, so a bad value reaches the check
    degree: int | None = eqx.field(static=True, default=None)
    smoothing: float | int = eqx.field(static=True, default=0.0)
    solver: lx.AbstractLinearSolver | None = None
    # int | None rather than a narrower type, so a bad value reaches the check
    neighbors: int | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        if not callable(self.kernel):
            msg = f"'kernel' must be callable k(targets, sources), got {self.kernel!r}"
            raise ValidationError(msg)
        degree = self.degree
        is_integer = isinstance(degree, int) and not isinstance(degree, bool)
        if degree is not None and (not is_integer or degree < -1):
            msg = f"'degree' must be None or an integer ≥ −1, got {degree!r}"
            raise ValidationError(msg)
        _check_smoothing(self.smoothing, "smoothing")
        neighbors = self.neighbors
        is_count = isinstance(neighbors, int) and not isinstance(neighbors, bool)
        if neighbors is not None and (not is_count or neighbors < 1):
            msg = f"'neighbors' must be None or a positive integer, got {neighbors!r}"
            raise ValidationError(msg)

    @property
    def tail_degree(self) -> int:
        """The degree of the tail the plan uses, −1 for none."""
        if self.degree is not None:
            return self.degree
        return getattr(self.kernel, "min_degree", -1)

    def plan(
        self, source: Any, target: Any, *, policies: Policies | None = None
    ) -> Plan:
        """The plan reading data on the ``source`` points at ``target``.

        Args:
            source: `Points` (no ``valid`` mask), the N sources.
            target: `Points` (padding rows are invalid), an `Axis` or a
                `RectilinearGrid` read at its nodes.
            policies: The missing-sample and fill rules (``missing="fill"``
                fills non-finite samples before the fit).

        Returns:
            The `Plan`, with a `KernelSolve` fit and a `KernelReadout`; with
            ``neighbors``, the identity fit and a `Stencil` of
            Q = min(``neighbors``, N) taps per target.

        Raises:
            GeometryError: If the geometries are unsupported.
            PolicyError: Under ``missing="renormalise"``.
            ValidationError: If the tail has as many terms as there are
                sources (or neighbours), or the kernel returns the wrong
                shape.
            MissingExtraError: With ``neighbors``, if SciPy (the
                ``functax[scipy]`` extra) is missing and the coordinates are
                concrete.
        """
        policies = Policies() if policies is None else policies
        _check_policies(policies)
        degree = self.tail_degree
        if self.neighbors is not None:
            return self._local_plan(source, target, policies, degree)

        def tail_for(sources: Float[Array, "source dim"]) -> Tail | None:
            if degree < 0:
                return None
            return PolynomialTail.from_sources(sources, degree)

        # the system is positive definite on the null space of a tail this high
        min_degree = getattr(self.kernel, "min_degree", -1)
        positive_definite = degree >= min_degree
        system = kernel_system(
            self.kernel,
            source,
            target,
            tail_for=tail_for,
            diagonal=self.smoothing,
            solver=self.solver,
            positive_definite=positive_definite,
        )
        return Plan(system.fit, system.read, policies, None, system.target_shape)

    def _local_plan(
        self, source: Any, target: Any, policies: Policies, degree: int
    ) -> Plan:
        """The plan of the RBF on each target's Q nearest sources, as a `Stencil`."""
        sources = _scattered_source(source)
        coordinates, valid, target_shape = _targets(target)
        n_source = sources.shape[0]
        neighbors = self.neighbors
        assert neighbors is not None
        n_taps = min(neighbors, n_source)
        n_terms = 0
        if degree >= 0:
            powers = _monomial_powers(sources.shape[1], degree)
            n_terms = len(powers)
        if n_terms >= n_taps:
            msg = (
                f"the degree-{degree} tail has {n_terms} terms, so each target "
                f"needs more than {n_terms} neighbours, got {n_taps}"
            )
            raise ValidationError(msg)
        indices, found = nearest_sources(sources, coordinates, None, n_taps, None)
        min_degree = getattr(self.kernel, "min_degree", -1)
        positive_definite = degree >= min_degree

        weights = _local_weights(
            self.kernel,
            self.solver,
            sources,
            coordinates,
            indices,
            smoothing=self.smoothing,
            degree=degree,
            positive_definite=positive_definite,
        )
        # a padding or non-finite target reads nothing
        all_found = einx.all("target [tap]", found)
        row_ok = valid & all_found
        zero = jnp.zeros((), weights.dtype)
        weights = einx.where("target, target tap, -> target tap", row_ok, weights, zero)
        stencil = Stencil(indices, weights, n_source=n_source, valid=row_ok)
        return Plan(Identity(), stencil, policies, None, target_shape)


def _check_smoothing(value: Any, name: str) -> None:
    """Raise unless ``value`` is a non-negative, finite number."""
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    if not is_number or not math.isfinite(value) or value < 0:
        msg = f"'{name}' must be a non-negative, finite number, got {value!r}"
        raise ValidationError(msg)
