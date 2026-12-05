# Grid transfer between nested grids

Role: ② strategy (`role-ladder`, `references/strategy.md`).
Unit: transfer.

Open this when a field moves between a fine grid and a coarse grid nested in it, in a multigrid solver or a retrieval that mixes resolutions, and the restriction must be the adjoint of the prolongation.

## Names

All of them live in `functax.transfer`.

| Name | What it is |
|---|---|
| `coarsen_grid(grid, *, factor=2, nesting="vertex")` | The coarse grid nested in an `AffineGrid` or a `RectilinearGrid`. Vertex nesting keeps every k-th node (n to (n − 1)/k + 1); cell nesting merges k fine cells per axis. An axis that does not nest raises a `GeometryError` naming the padding. |
| `NESTINGS` | The two nestings, `("vertex", "cell")`. |
| `Transfer(prolongation, fine_mass, coarse_mass)` | P (a `Plan` from coarse to fine) and the two grids' flat cell volumes; `prolong(u)` is P u, `restrict(u)` is R u = M_H⁻¹ Pᵀ M_h u, `galerkin(A)` is R A P, tagged symmetric only on uniform masses. |
| `interpolating_transfer(coarse, fine, *, scheme=None, scale="mass", policies=None)` | P by an interpolation scheme (`Linear` by default); `scale="mass"` uses the cell volumes, a number c gives R = c Pᵀ (`scale=1.0` is gridax's R = Pᵀ). |
| `conservative_transfer(coarse, fine)` | P copies each coarse value into its fine cells and R is the area-weighted block mean, so integrals are kept and a constant restricts to itself. |
| `galerkin_product(restriction, operator, prolongation)` | R A P for any three lineax operators, with no tag. |

## Use it

```python
import jax.numpy as jnp
import lineax as lx

from functax.geometry import Axis, RectilinearGrid
from functax.transfer import (
    coarsen_grid,
    conservative_transfer,
    interpolating_transfer,
)

# multigrid: 65 to 33 points, linear prolongation
fine = RectilinearGrid([Axis(jnp.linspace(0.0, 1.0, 65))])
coarse = coarsen_grid(fine)
mass = interpolating_transfer(coarse, fine)  # R = ½ Pᵀ
gridax = interpolating_transfer(coarse, fine, scale=1.0)  # R = Pᵀ
assert jnp.allclose(mass.restrict(jnp.ones(65))[1:-1], 1.0)
assert jnp.allclose(gridax.restrict(jnp.ones(65))[1:-1], 2.0)

# the Galerkin coarse operator of a symmetric fine operator stays symmetric
fine_operator = lx.MatrixLinearOperator(2.0 * jnp.eye(65), lx.symmetric_tag)
assert lx.is_symmetric(mass.galerkin(fine_operator))

# 20 m pixels into 60 m: the integral is kept
pixels = RectilinearGrid([Axis(jnp.arange(6.0) + 0.5)] * 2)
blocks = coarsen_grid(pixels, factor=3, nesting="cell")
transfer = conservative_transfer(blocks, pixels)
field = jnp.arange(36.0)
restricted = transfer.restrict(field)  # (4,)
assert jnp.allclose(restricted @ transfer.coarse_mass, field @ transfer.fine_mass)
```

## Rules

- Keep `scale="mass"` when the restricted field is used on its own (regridding, a misfit on the coarse grid); `scale=1.0` is fine inside a coarse-grid correction, where the scale cancels.
- Use `conservative_transfer` for densities and fluxes; it keeps the integral on any rectilinear grid, including nonuniform cells, where no scalar c does.
- `Transfer.galerkin` is tagged symmetric only on uniform masses. On nonuniform cells use a `scale=1.0` transfer when the solver needs a symmetric coarse operator.
- Never pad or crop a grid to make it nest; `coarsen_grid` names the padding, and the caller decides.
