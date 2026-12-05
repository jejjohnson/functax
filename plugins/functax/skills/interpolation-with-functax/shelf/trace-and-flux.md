# The trace onto a curve, and fluxes through it

Role: ① primitive (`role-ladder`, `references/primitive.md`).
Unit: transfer.

Open this when a field on a grid must be read along a curve (a transect across a plume, the boundary of a domain) to integrate it or to take a flux through it, at any angle to the grid and with a gradient.

## Names

All of them live in `functax.transfer`.

| Name | What it is |
|---|---|
| `trace_plan(grid, curve, *, scheme=None, policies=None)` | γ_h, a `Plan` from the flat grid to the nodes of a `functax.quad.CurveRule`, bilinear by default; its `adjoint` sends a function on the curve to a line source. A nearest-neighbour scheme is refused, since the trace needs a continuous interpolant. |
| `boundary_curve(grid, *, spacing=None)` | The closed boundary of a 2-D grid's node hull as a `CurveRule`: midpoint nodes, arc lengths and outward normals. |

## Use it

```python
import jax.numpy as jnp

from functax.geometry import Axis, RectilinearGrid
from functax.quad import polyline
from functax.transfer import boundary_curve, trace_plan

grid = RectilinearGrid(
    [Axis(jnp.linspace(0.0, 4.0, 9)), Axis(jnp.linspace(0.0, 2.0, 5))]
)
x, y = jnp.meshgrid(grid.axes[0].values, grid.axes[1].values, indexing="ij")

# a column read on an oblique transect, then the flux of a wind along +x
column = jnp.exp(-((y - 1.0) ** 2)).ravel()
transect = polyline(jnp.array([[3.0, 1.9], [2.0, 0.1]]), 50)  # (100, 2) nodes
on_transect = trace_plan(grid, transect)(column)  # (100,)
wind = jnp.array([3.0, 0.0])
flux = transect.weights @ (on_transect * (transect.normals @ wind))

# the divergence theorem on the boundary: u = (x, y) has ∇·u = 2 on an area of 8
boundary = boundary_curve(grid)
plan = trace_plan(grid, boundary)
u_x, u_y = plan(x.ravel()), plan(y.ravel())
outflow = boundary.weights @ (
    u_x * boundary.normals[:, 0] + u_y * boundary.normals[:, 1]
)
assert jnp.allclose(outflow, 16.0)
```

## Rules

- The flux itself is a rule sum, Φ = ∑_q Δs_q u_q (v_q · n_q); in a model that uses integrix, sum it with `integrix.rule.integrate` on the same curve rule.
- `polyline` puts the normal to the left of the direction of travel, so choose the order of the transect's ends to make the normal point downwind.
- Keep the curve inside the grid's nodes: under the default policies a node outside reads NaN.
- A one-pixel strip of pixels is exact only when the wind runs along a grid axis; the trace was within 0.04 % of the emission rate at 0° and 30° on the design page's plume.
