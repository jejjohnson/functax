"""Grid transfer: a prolongation P and the restriction R = M_H⁻¹ Pᵀ M_h paired with it.

P is a plan from a coarse grid to a fine one; M_h and M_H are the diagonal mass
matrices of the two grids (their cell volumes), so R is the adjoint of P between
the two mass-weighted inner products. On uniform cells R = c Pᵀ with
c = (h/H)^D, and masses of ones give c = 1, the R = Pᵀ of a multigrid that only
needs the coarse correction, where c cancels. The Galerkin coarse operator
A_H = R A_h P keeps the symmetry of A_h when R is a multiple of Pᵀ.
"""

from __future__ import annotations

from functax._src._backend import is_tracer, require_jax


require_jax(__name__)

import math
from typing import Any, Literal

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array, Float

from functax._src.geometry._types import AffineGrid, RectilinearGrid
from functax._src.interp._conservative import Conservative, _cell_axes
from functax._src.interp._plan import Plan
from functax._src.interp._policies import Policies
from functax._src.interp._schemes import Linear, Scheme
from functax._src.quad._cell_area import cell_area
from functax.exceptions import GeometryError, ValidationError


__all__ = [
    "Transfer",
    "conservative_transfer",
    "galerkin_product",
    "interpolating_transfer",
]


# masses equal to this relative tolerance are uniform, so R is a multiple of Pᵀ
_UNIFORM_RTOL = 1e-12

# a coarse edge within this many fine spacings of a fine edge lies on it
_NESTED_RTOL = 1e-9


def _is_uniform(mass: Float[Array, " cell"]) -> bool:
    """Whether every entry of a concrete mass equals the first, to 1e-12 relative."""
    if is_tracer(mass):
        return False
    host = np.asarray(mass)
    if host.size == 0:
        return True
    reference = host.flat[0]
    # max |mₖ − m₀| ≤ 10⁻¹² |m₀|
    deviation = np.max(np.abs(host - reference))
    return bool(deviation <= _UNIFORM_RTOL * abs(reference))


class Transfer(eqx.Module):
    """A prolongation P and the restriction R = M_H⁻¹ Pᵀ M_h paired with it.

    With M_h = diag(m_h) and M_H = diag(m_H) the cell volumes of the fine and
    coarse grids, R is the adjoint of P between their mass-weighted inner
    products, ⟨P u_H, v_h⟩_{M_h} = ⟨u_H, R v_h⟩_{M_H}. On uniform cells
    R = c Pᵀ with c = (h/H)^D; masses of ones give c = 1, gridax's R = Pᵀ.

    Fields are flat: a coarse field has the coarse grid's nodes last in
    row-major order, as the plan reads it, and a fine field the fine grid's.

    Args:
        prolongation: P, a plan from the coarse grid to the fine one.
        fine_mass: m_h, one volume per fine node, positive.
        coarse_mass: m_H, one volume per coarse node, positive.

    Raises:
        ValidationError: If a mass is not 1-D with one entry per node of its
            grid (the plan's targets for m_h, its sources for m_H).

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, RectilinearGrid
        >>> from functax.transfer import coarsen_grid, interpolating_transfer
        >>> fine = RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, 9))])
        >>> coarse = coarsen_grid(fine)
        >>> transfer = interpolating_transfer(coarse, fine)
        >>> transfer.prolong(jnp.ones(5)).shape
        (9,)
        >>> # R = ½ Pᵀ restricts a constant to itself at interior nodes
        >>> transfer.restrict(jnp.ones(9))[1:-1].tolist()
        [1.0, 1.0, 1.0]
    """

    prolongation: Plan
    fine_mass: Float[Array, " fine"]
    coarse_mass: Float[Array, " coarse"]
    uniform: bool = eqx.field(static=True)

    def __init__(
        self,
        prolongation: Plan,
        fine_mass: Float[Array, " fine"],
        coarse_mass: Float[Array, " coarse"],
    ) -> None:
        self.prolongation = prolongation
        self.fine_mass = jnp.asarray(fine_mass)
        self.coarse_mass = jnp.asarray(coarse_mass)
        # R = c Pᵀ exactly when both masses are constant
        self.uniform = _is_uniform(self.fine_mass) and _is_uniform(self.coarse_mass)

    def __check_init__(self) -> None:
        n_fine = self.prolongation.valid.shape[0]
        n_coarse = self.prolongation.operator().in_structure().shape[0]
        if self.fine_mass.shape != (n_fine,):
            msg = (
                f"'fine_mass' must have one entry per fine node ({n_fine},), "
                f"got shape {self.fine_mass.shape}"
            )
            raise ValidationError(msg)
        if self.coarse_mass.shape != (n_coarse,):
            msg = (
                f"'coarse_mass' must have one entry per coarse node ({n_coarse},), "
                f"got shape {self.coarse_mass.shape}"
            )
            raise ValidationError(msg)

    @property
    def n_fine(self) -> int:
        """The number of fine nodes."""
        return self.fine_mass.shape[0]

    @property
    def n_coarse(self) -> int:
        """The number of coarse nodes."""
        return self.coarse_mass.shape[0]

    def prolong(
        self, coarse: Float[Array, "*batch coarse"]
    ) -> Float[Array, "*batch fine"]:
        """P u_H, the coarse field read at the fine nodes.

        Args:
            coarse: u_H, with the flat coarse grid last.

        Returns:
            P u_H, with the flat fine grid last.
        """
        return self.prolongation(coarse)

    def restrict(
        self, fine: Float[Array, "*batch fine"]
    ) -> Float[Array, "*batch coarse"]:
        """R u_h = M_H⁻¹ Pᵀ M_h u_h, which is c Pᵀ u_h on uniform cells.

        Args:
            fine: u_h, with the flat fine grid last.

        Returns:
            R u_h, with the flat coarse grid last.
        """
        fine = jnp.asarray(fine)
        # M_h u_h
        weighted = einx.multiply("... fine, fine -> ... fine", fine, self.fine_mass)
        # Pᵀ M_h u_h
        scattered = self.prolongation.adjoint(weighted)
        # M_H⁻¹ Pᵀ M_h u_h
        return einx.divide(
            "... coarse, coarse -> ... coarse", scattered, self.coarse_mass
        )

    def galerkin(
        self, fine_operator: lx.AbstractLinearOperator
    ) -> lx.AbstractLinearOperator:
        """A_H = R A_h P, the Galerkin coarse operator.

        Tagged symmetric only when A_h is tagged symmetric and R is a scalar
        multiple of Pᵀ, that is when both masses are uniform. On nonuniform
        cells R A_h P is self-adjoint in the M_H inner product but not
        symmetric, so it gets no tag; a solver that needs a symmetric coarse
        operator uses a transfer with masses of ones (Pᵀ A_h P).

        Args:
            fine_operator: A_h, a lineax operator on the flat fine grid.

        Returns:
            A_H, a ``lineax.FunctionLinearOperator`` on the flat coarse grid.

        Raises:
            ValidationError: If A_h is not square on the fine grid.

        Examples:
            >>> import jax
            >>> import jax.numpy as jnp
            >>> import lineax as lx
            >>> from functax.geometry import Axis, RectilinearGrid
            >>> from functax.transfer import coarsen_grid, interpolating_transfer
            >>> fine = RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, 9))])
            >>> transfer = interpolating_transfer(coarsen_grid(fine), fine)
            >>> identity = lx.IdentityLinearOperator(
            ...     jax.ShapeDtypeStruct((9,), jnp.float64)
            ... )
            >>> coarse = transfer.galerkin(identity)
            >>> coarse.out_structure().shape, lx.is_symmetric(coarse)
            ((5,), True)
        """
        n_fine = self.n_fine
        in_shape = fine_operator.in_structure().shape
        out_shape = fine_operator.out_structure().shape
        if in_shape != (n_fine,) or out_shape != (n_fine,):
            msg = (
                f"'fine_operator' must map the flat fine grid ({n_fine},) to "
                f"itself, got {in_shape} to {out_shape}"
            )
            raise ValidationError(msg)
        dtype = fine_operator.in_structure().dtype
        structure = jax.ShapeDtypeStruct((self.n_coarse,), dtype)

        def apply(coarse: Float[Array, " coarse"]) -> Float[Array, " coarse"]:
            # P u_H
            prolonged = self.prolong(coarse)
            # A_h P u_H
            applied = fine_operator.mv(prolonged)
            # R A_h P u_H
            return self.restrict(applied)

        symmetric = self.uniform and lx.is_symmetric(fine_operator)
        tags = (lx.symmetric_tag,) if symmetric else ()
        return lx.FunctionLinearOperator(apply, structure, tags=tags)


def _flat_mass(grid: AffineGrid | RectilinearGrid) -> Float[Array, " cell"]:
    """The cell volumes of ``grid``, flat in row-major order."""
    weights = cell_area(grid).weights
    return einx.id("... -> (...)", weights)


def _check_grid(grid: Any, name: str) -> None:
    """Raise unless ``grid`` is an `AffineGrid` or a `RectilinearGrid`."""
    if not isinstance(grid, AffineGrid | RectilinearGrid):
        msg = (
            f"'{name}' must be an AffineGrid or a RectilinearGrid, got "
            f"{type(grid).__name__}"
        )
        raise GeometryError(msg)


def interpolating_transfer(
    coarse: AffineGrid | RectilinearGrid,
    fine: AffineGrid | RectilinearGrid,
    *,
    scheme: Scheme | None = None,
    scale: float | Literal["mass"] = "mass",
    policies: Policies | None = None,
) -> Transfer:
    """P interpolates the coarse nodes at the fine ones; R = M_H⁻¹ Pᵀ M_h.

    With ``scale="mass"`` the masses are the two grids' cell volumes
    (`functax.quad.cell_area`), so on uniform cells R = c Pᵀ with
    c = (h/H)^D, and R of a constant is that constant at interior coarse
    nodes. It is not at the boundary nodes of a node-centred grid: there
    the masses count each boundary node as a full cell while P spreads it
    over half a stencil, so with linear P a constant restricts to
    ((k + 1)/(2k))^b times itself, b the number of axes on which the node
    is at an end (0.75 on an edge and 0.5625 at a corner of a 2-D grid at
    k = 2). `conservative_transfer`
    restricts a constant to itself everywhere.
    A number c gives masses of ones on the fine grid and 1/c on the coarse
    one, so R = c Pᵀ: ``scale=1.0`` is the R = Pᵀ of gridax's multigrid,
    which restricts a constant to 2^D times itself. In a coarse-grid
    correction e = P (R A_h P)⁻¹ R r the scale cancels; on its own it does
    not.

    Args:
        coarse: The coarse grid, the source of P.
        fine: The fine grid, the target of P.
        scheme: The interpolation scheme of P; `Linear` by default.
        scale: ``"mass"`` for the cell volumes, or c > 0 for R = c Pᵀ.
        policies: The plan's policies; by default ``outside="clamp"``, so a
            fine node past the outer coarse nodes (cell nesting) reads the
            nearest coarse value. Vertex nesting has no such node.

    Returns:
        The `Transfer`.

    Raises:
        GeometryError: If a grid is not an `AffineGrid` or a `RectilinearGrid`.
        ValidationError: If ``scale`` is neither ``"mass"`` nor a positive,
            finite number.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, RectilinearGrid
        >>> from functax.transfer import coarsen_grid, interpolating_transfer
        >>> fine = RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, 9))])
        >>> coarse = coarsen_grid(fine)
        >>> # R = Pᵀ doubles a constant in the interior
        >>> gridax = interpolating_transfer(coarse, fine, scale=1.0)
        >>> gridax.restrict(jnp.ones(9))[1:-1].tolist()
        [2.0, 2.0, 2.0]
        >>> # P of a linear function is exact
        >>> transfer = interpolating_transfer(coarse, fine)
        >>> x_coarse = coarse.axes[0].values
        >>> bool(jnp.allclose(transfer.prolong(x_coarse), fine.axes[0].values))
        True
    """
    _check_grid(coarse, "coarse")
    _check_grid(fine, "fine")
    scheme = Linear() if scheme is None else scheme
    policies = Policies(outside="clamp") if policies is None else policies
    prolongation = scheme.plan(coarse, fine, policies=policies)
    if isinstance(scale, str):
        if scale != "mass":
            msg = f"'scale' must be 'mass' or a positive number, got {scale!r}"
            raise ValidationError(msg)
        fine_mass = _flat_mass(fine)
        coarse_mass = _flat_mass(coarse)
        return Transfer(prolongation, fine_mass, coarse_mass)
    is_number = isinstance(scale, int | float) and not isinstance(scale, bool)
    if not is_number or not math.isfinite(scale) or scale <= 0:
        msg = f"'scale' must be 'mass' or a positive, finite number, got {scale!r}"
        raise ValidationError(msg)
    dtype = prolongation.read.operator().in_structure().dtype
    n_fine = prolongation.valid.shape[0]
    n_coarse = prolongation.operator().in_structure().shape[0]
    # M_h = I and M_H = c⁻¹ I, so R = c Pᵀ
    fine_mass = jnp.ones((n_fine,), dtype=dtype)
    coarse_mass = jnp.full((n_coarse,), 1.0 / scale, dtype=dtype)
    return Transfer(prolongation, fine_mass, coarse_mass)


def _check_nested(
    coarse: AffineGrid | RectilinearGrid, fine: AffineGrid | RectilinearGrid
) -> None:
    """Raise unless every coarse cell is a whole block of fine cells, per axis."""
    coarse_axes = _cell_axes(coarse, "coarse")
    fine_axes = _cell_axes(fine, "fine")
    if len(coarse_axes) != len(fine_axes):
        msg = (
            f"'coarse' and 'fine' must have as many axes, got {len(coarse_axes)} "
            f"and {len(fine_axes)}"
        )
        raise GeometryError(msg)
    for index, ((coarse_edges, _), (fine_edges, _)) in enumerate(
        zip(coarse_axes, fine_axes, strict=True)
    ):
        # the smallest fine spacing sets what "on a fine edge" means
        spacing = np.min(np.abs(np.diff(fine_edges)))
        # distance of each coarse edge to its nearest fine edge
        gaps = np.abs(
            einx.subtract("coarse, fine -> coarse fine", coarse_edges, fine_edges)
        )
        nearest = einx.min("coarse [fine]", gaps)
        on_fine_edge = nearest <= _NESTED_RTOL * spacing
        ends_match = (
            abs(coarse_edges[0] - fine_edges[0]) <= _NESTED_RTOL * spacing
            and abs(coarse_edges[-1] - fine_edges[-1]) <= _NESTED_RTOL * spacing
        )
        if not (np.all(on_fine_edge) and ends_match):
            msg = (
                f"the coarse cells must be whole blocks of fine cells, but on axis "
                f"{index} the coarse edges {coarse_edges.tolist()} are not fine "
                f"edges spanning {fine_edges[0]} to {fine_edges[-1]}"
            )
            raise GeometryError(msg)


def conservative_transfer(
    coarse: AffineGrid | RectilinearGrid, fine: AffineGrid | RectilinearGrid
) -> Transfer:
    """R averages fine cells into coarse cells by volume; P copies back.

    P copies each coarse value into the fine cells it holds (`Conservative`
    from coarse to fine), and R = M_H⁻¹ Pᵀ M_h with the cell volumes of the
    two grids, which is the area-weighted mean

        (R u_h)(C) = |C|⁻¹ ∑_{c ⊂ C} |c| u_h(c)

    over the fine cells c of each coarse cell C. So R of a constant is that
    constant and R keeps the integral, ∑ |C| (R u_h)(C) = ∑ |c| u_h(c), on
    any rectilinear grid. On uniform cells R = k^(−D) Pᵀ, with k = H/h the
    nesting factor per axis (3 for 20 m into 60 m).

    Args:
        coarse: The coarse grid; each of its cells a block of fine cells.
        fine: The fine grid.

    Returns:
        The `Transfer`.

    Raises:
        GeometryError: If a grid is not an `AffineGrid` or a `RectilinearGrid`,
            an `AffineGrid` is not north-up, the two have different axis
            counts, or the coarse cells are not whole blocks of fine cells.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.geometry import Axis, RectilinearGrid
        >>> from functax.transfer import conservative_transfer
        >>> # fine edges 0, 1, 3, 6, 10 into coarse edges 0, 3, 10
        >>> fine = RectilinearGrid(
        ...     [
        ...         Axis(
        ...             jnp.array([0.5, 2.0, 4.5, 8.0]),
        ...             edges=jnp.array([0.0, 1.0, 3.0, 6.0, 10.0]),
        ...         )
        ...     ]
        ... )
        >>> coarse = RectilinearGrid(
        ...     [Axis(jnp.array([1.5, 6.5]), edges=jnp.array([0.0, 3.0, 10.0]))]
        ... )
        >>> transfer = conservative_transfer(coarse, fine)
        >>> restricted = transfer.restrict(jnp.array([1.0, 0.0, 0.0, 0.0]))
        >>> # the integral of 1 is kept
        >>> bool(jnp.allclose(restricted @ transfer.coarse_mass, 1.0))
        True
        >>> transfer.prolong(jnp.array([2.0, 5.0])).tolist()
        [2.0, 2.0, 5.0, 5.0]
    """
    _check_grid(coarse, "coarse")
    _check_grid(fine, "fine")
    _check_nested(coarse, fine)
    prolongation = Conservative().plan(coarse, fine)
    fine_mass = _flat_mass(fine)
    coarse_mass = _flat_mass(coarse)
    return Transfer(prolongation, fine_mass, coarse_mass)


def galerkin_product(
    restriction: lx.AbstractLinearOperator,
    operator: lx.AbstractLinearOperator,
    prolongation: lx.AbstractLinearOperator,
) -> lx.AbstractLinearOperator:
    """A_H = R A_h P, the Galerkin coarse operator of any R, A_h and P.

    The composition carries no tag: whether it is symmetric depends on how R
    and P are related, which only a `Transfer` knows (`Transfer.galerkin`).

    Args:
        restriction: R, from the fine grid to the coarse one.
        operator: A_h, on the fine grid.
        prolongation: P, from the coarse grid to the fine one.

    Returns:
        A_H as a lineax composition, applied matrix-free.

    Raises:
        ValidationError: If the three operators do not chain.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> from functax.transfer import galerkin_product
        >>> prolong = lx.MatrixLinearOperator(jnp.array([[1.0], [1.0]]))
        >>> restrict = lx.MatrixLinearOperator(jnp.array([[0.5, 0.5]]))
        >>> fine = lx.MatrixLinearOperator(jnp.array([[2.0, 0.0], [0.0, 4.0]]))
        >>> galerkin_product(restrict, fine, prolong).as_matrix().tolist()
        [[3.0]]
    """
    chains = (
        prolongation.out_structure().shape == operator.in_structure().shape
        and operator.out_structure().shape == restriction.in_structure().shape
    )
    if not chains:
        msg = (
            "'restriction', 'operator' and 'prolongation' must chain, got P to "
            f"{prolongation.out_structure().shape}, A_h from "
            f"{operator.in_structure().shape} to {operator.out_structure().shape} "
            f"and R from {restriction.in_structure().shape}"
        )
        raise ValidationError(msg)
    return restriction @ operator @ prolongation
