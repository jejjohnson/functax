# Filters as plans with an adjoint

Role: ② strategy (`role-ladder`, `references/strategy.md`).
Unit: filter.

Open this when a linear filter sits inside a model that is differentiated (a point-spread function in a retrieval, a smoothing prior), so its transpose must be exact at the edges and around masked cells.

## Names

All of them live in `functax.filter` and need the `functax[jax]` extra; they load when first used, so the NumPy-only filters still import without JAX.

| Name | What it is |
|---|---|
| `GaussianFilter(sigma, truncate=4.0, boundary="reflect", min_weight=1e-6)` | A separable Gaussian blur; `.plan(grid, mask=None)` freezes it, tap for tap as `scipy.ndimage.gaussian_filter` with `cval=0`. |
| `BoxFilter(size, boundary="reflect", min_weight=1e-6)` | A separable moving average over an odd box. |
| `Correlation(taps, *, boundary="reflect", min_weight=1e-6)` | Any 1-D taps, one set for every axis or one per axis; asymmetric taps are allowed. |
| `FFTFilter(response, min_weight=1e-6)` | A periodic filter given by its Fourier multiplier H on the grid's `fftn` frequencies. |
| `FilterPlan` | The frozen filter: `plan(field)` is B_m f = K(m f) / (K m), `plan.adjoint(g)` is B_mᵀ g = m Kᵀ(g / (K m)), `plan.operator()` is the lineax view; `jax.grad` goes through `adjoint`. |
| `SeparableFilterPlan`, `FourierFilterPlan` | The two kinds of plan: per-axis taps with the boundary as an index map, and a Fourier multiplier. |

## Use it

```python
import jax
import jax.numpy as jnp
import lineax as lx

from functax.filter import GaussianFilter
from functax.geometry import AffineGrid

grid = AffineGrid([20.0, 0.0, 0.0, 0.0, -20.0, 0.0], (32, 32))
clear = jnp.ones((32, 32), bool).at[10:14, 5:20].set(False)  # a cloud
psf = GaussianFilter(1.5, boundary="nearest").plan(grid, mask=clear)
scene = jax.random.normal(jax.random.key(0), (32, 32))
blurred = psf(scene)  # (32, 32), the cloud filled from its clear neighbours

# the gradient of a misfit goes through the hand-written adjoint
misfit = lambda field: jnp.sum((psf(field) - blurred) ** 2)
gradient = jax.grad(misfit)(scene + 0.1)  # (32, 32)

# reflect with no mask is symmetric, and its lineax view says so
symmetric = GaussianFilter(1.5).plan(grid)
assert symmetric.self_adjoint and lx.is_symmetric(symmetric.operator())
```

## Rules

- With reflect, wrap or constant boundaries, a symmetric kernel and no mask the filter is a symmetric matrix, and the plan's `self_adjoint` is true.
- Never use the forward filter as its own adjoint unless `plan.self_adjoint` is true: mirror and nearest put all their asymmetry within the kernel's half-width of the edges, and a mask makes the filter asymmetric wherever it varies.
- The mask is frozen with the plan; a NaN in the field is not a gap here. Build a new plan when the mask changes.
- Cells where K m falls below `min_weight` read NaN in `plan(field)` and 0 in `plan.operator()`.
- Median, percentile and bilateral filters are nonlinear and have no plan.
