"""Grid transfer: the nested coarse grid, prolongation P and the restriction paired with it.

A `Transfer` holds P, a plan from a coarse grid to a fine one, and the cell
volumes of both grids, so its restriction is the adjoint of P between their
mass-weighted inner products,

    R = M_H⁻¹ Pᵀ M_h,

which is c Pᵀ with c = (h/H)^D on uniform cells, and Pᵀ itself with masses of
ones. The Galerkin coarse operator is A_H = R A_h P. Needs the ``functax[jax]``
extra.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

from functax._src.transfer._coarsen import NESTINGS, coarsen_grid
from functax._src.transfer._transfer import (
    Transfer,
    conservative_transfer,
    galerkin_product,
    interpolating_transfer,
)


__all__ = [
    "NESTINGS",
    "Transfer",
    "coarsen_grid",
    "conservative_transfer",
    "galerkin_product",
    "interpolating_transfer",
]
