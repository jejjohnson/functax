"""Proofs about sparse read-outs: adjoints, products, binning and grid transfer.

They hold for any field, residual and weights, on grids of 2 to 5 nodes.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import lineax as lx

from functax.geometry import Axis, Points, RectilinearGrid
from functax.interp import Binning, BrownianBridge, Linear, Policies, Stencil, compose
from functax.transfer import (
    coarsen_grid,
    conservative_transfer,
    interpolating_transfer,
)

from ._scalars import claim


#: 5 targets that read 2 of 4 nodes each, one of them the same node twice
TAPS = jnp.array([[0, 1], [1, 2], [2, 3], [3, 3], [0, 2]])

#: 3 targets that read 2 of the 5 above
OUTER_TAPS = jnp.array([[0, 1], [4, 2], [3, 3]])

#: cells of width 1, 2, 1 and 2
FINE = RectilinearGrid(
    (
        Axis(
            jnp.array([0.5, 2.0, 3.5, 5.0]),
            edges=jnp.array([0.0, 1.0, 3.0, 4.0, 6.0]),
        ),
    )
)

#: 2 coarse cells of width 3, with the plans of the two directions
CONSERVATIVE = conservative_transfer(coarsen_grid(FINE, nesting="cell"), FINE)

NODES = RectilinearGrid((Axis(jnp.array([0.0, 1.0, 2.0, 4.0, 6.0])),))
INTERPOLATING = interpolating_transfer(coarsen_grid(NODES), NODES)

#: the last target is off the axis
LINEAR = Linear().plan(Axis(jnp.arange(4.0)), Points(jnp.array([[0.25], [2.5], [9.0]])))

DEPOSITS = Binning("sum", "linear").plan(
    Points(jnp.array([[0.25], [0.5], [1.0], [1.75]])), Axis(jnp.arange(3.0))
)
MEANS = Binning("mean", "nearest").plan(
    Points(jnp.array([[0.0], [0.25], [1.0]])), Axis(jnp.arange(2.0))
)

MIDDLE = Axis(jnp.array([0.0, 0.5, 1.5, 2.0]))
CLAMP = Policies(outside="clamp")
INNER = Linear().plan(Axis(jnp.arange(3.0)), MIDDLE, policies=CLAMP)
OUTER = Linear().plan(
    MIDDLE, Points(jnp.array([[0.25], [0.75], [1.25], [2.0]])), policies=CLAMP
)


def _stencil(weights: Any, taps: Any = TAPS, n_source: int = 4) -> Stencil:
    return Stencil(taps, weights, n_source=n_source, check=False)


@claim(shapes={"weights": (5, 2), "field": (4,), "residual": (5,)})
def stencil_adjoint_is_the_transpose(weights: Any, field: Any, residual: Any) -> Any:
    """⟨H c, r⟩ = ⟨c, Hᵀ r⟩, with repeated taps."""
    read = _stencil(weights)
    return read.apply(field) @ residual - field @ read.apply_adjoint(residual)


@claim("w0", "w1", "c", false=True)
def stencil_adjoint_is_the_inverse(w0: Any, w1: Any, c: Any) -> Any:
    """Hᵀ sends residuals back; it does not undo H."""
    read = _stencil(jnp.stack([w0, w1])[None], jnp.array([[0, 1]]), 2)
    return read.apply_adjoint(read.apply(jnp.stack([c, c])))[0] - c


@claim(shapes={"outer": (3, 2), "inner": (5, 2), "field": (4,), "u": (3,)})
def composed_stencil_reads_in_turn(outer: Any, inner: Any, field: Any, u: Any) -> Any:
    """`compose` reads what the two stencils read one after the other."""
    first, second = _stencil(inner), _stencil(outer, OUTER_TAPS, 5)
    one = compose(second, first).apply(field)
    return u @ (one - second.apply(first.apply(field)))


@claim("value", shapes={"weights": (5, 2)}, false=True)
def any_stencil_keeps_a_constant(value: Any, weights: Any) -> Any:
    """Only weights that sum to one do."""
    return _stencil(weights).apply(jnp.full(4, value))[0] - value


@claim(shapes={"field": (4,), "residual": (3,)})
def plan_adjoint_skips_the_targets_outside(field: Any, residual: Any) -> Any:
    """⟨H y, r⟩ = ⟨y, Hᵀ r⟩ for the linear plan, whose last target is off the axis."""
    return LINEAR.operator().mv(field) @ residual - field @ LINEAR.adjoint(residual)


@claim(shapes={"samples": (4,)})
def binning_keeps_the_total(samples: Any) -> Any:
    """Linear deposits put every sample in the cells whole."""
    return jnp.sum(DEPOSITS(samples)) - jnp.sum(samples)


@claim("a", "b", false=True)
def binned_means_keep_the_total(a: Any, b: Any) -> Any:
    """The means of the cells do not add up to the samples."""
    return jnp.sum(MEANS(jnp.stack([a, a, b]))) - (2.0 * a + b)


@claim(shapes={"field": (4,)})
def coarse_cells_keep_the_mass(field: Any) -> Any:
    """The restriction of the conservative transfer keeps ∑ |C| f, on uneven cells."""
    coarse = CONSERVATIVE.restrict(field)
    return CONSERVATIVE.coarse_mass @ coarse - CONSERVATIVE.fine_mass @ field


@claim(shapes={"coarse": (2,), "u": (2,)})
def restriction_undoes_prolongation(coarse: Any, u: Any) -> Any:
    """R P = I for the conservative transfer."""
    return u @ (CONSERVATIVE.restrict(CONSERVATIVE.prolong(coarse)) - coarse)


@claim("f", false=True)
def prolongation_undoes_restriction(f: Any) -> Any:
    """P R is not I: the coarse grid loses what varies inside its cells."""
    field = jnp.stack([f, 2.0 * f, f, f])
    return (CONSERVATIVE.prolong(CONSERVATIVE.restrict(field)) - field)[0]


@claim(shapes={"field": (5,), "coarse": (3,)})
def restriction_is_the_weighted_adjoint(field: Any, coarse: Any) -> Any:
    """⟨R f, c⟩_H = ⟨f, P c⟩_h with the cell volumes as weights."""
    left = (INTERPOLATING.restrict(field) * INTERPOLATING.coarse_mass) @ coarse
    return left - (INTERPOLATING.fine_mass * field) @ INTERPOLATING.prolong(coarse)


@claim(shapes={"matrix": (4, 4), "left": (2,), "right": (2,)})
def galerkin_operator_stays_symmetric(matrix: Any, left: Any, right: Any) -> Any:
    """M_H A_H = Pᵀ M_h A_h P is symmetric when M_h A_h is."""
    symmetric = (matrix + matrix.T) / CONSERVATIVE.fine_mass[:, None]
    coarse = CONSERVATIVE.galerkin(lx.MatrixLinearOperator(symmetric))
    there = (CONSERVATIVE.coarse_mass * left) @ coarse.mv(right)
    return there - (CONSERVATIVE.coarse_mass * right) @ coarse.mv(left)


@claim("offset", "scale", positive=("scale",), within={"offset": (0.0, 1.0)})
def bridge_variance_is_largest_mid_cell(offset: Any, scale: Any) -> Any:
    """σ² Δ t (1 − t) falls short of σ² Δ / 4 by σ² Δ (t − ½)²."""
    bridge = BrownianBridge(jnp.zeros(1, int), offset[None], scale[None])
    return bridge.variance()[0] - scale / 4.0 + scale * (offset - 0.5) ** 2


@claim(shapes={"field": (3,), "u": (4,)})
def one_plan_reads_in_turn(field: Any, u: Any) -> Any:
    """``outer @ inner`` reads what the two plans read one after the other."""
    return u @ ((OUTER @ INNER)(field) - OUTER(INNER(field)))
