# API Reference

Everything listed in `functax.__all__` is importable from the top level, and each area of the library is a public module that re-exports its private implementation:

```python
import functax as fx

fx.FunctaxError  # the base of every functax error
fx.geometry  # CRS-free axes, grids, point sets and affine raster maths
```

The [capability index](capabilities.md) lists every public name on one page, with a one-line summary each, together with the public API of JAX, Equinox, lineax and einx.

## Modules

| Module | Contents |
|---|---|
| [Geometry](geometry.md) | CRS-free axes, grids, point sets, the sphere and affine raster maths (Wave 0); sphere grids, the icosphere and frames (Wave 1) |
| [Bases](basis.md) | One submodule per family of bases: `features` (Fourier features at given frequencies, seasonal and windowed features), `fourier` (box Laplacian eigenfunctions), `local` (radial bumps, Gabor frames, wavelets), `vector` (divergence-free and curl-free atoms), `polynomial` (Legendre), `sphere` (scalar and vector harmonics, needlets, shell bases), `slepian` (caps, polar gaps, regions), `eigen` (EOFs, graph and mesh Laplacian eigenbases) (Wave 1) |
| [Quadrature](quad.md) | `gauss_legendre` (Wave 1) |
| [Transforms](transform.md) | `SphericalHarmonicTransform`, `nonuniform_rfft`, `nonuniform_irfft` (Wave 1) |
| [Derivatives](diffops.md) | `gradient`, `jacobian_field`, `divergence`, `curl2d`, `laplacian`, `surface_grad`, `surface_grad_enu`, `laplace_beltrami` (Wave 1) |
| [Interpolation](interp.md) | `Stencil`, `locate`, `Policies`, `Nearest`, `Linear`, `Tensor`, `Plan` (Wave 2) |
| [Projection](project.md) | `least_squares`, `galerkin`, `Variational`, `fill_gaps` (Wave 3) |
| [Grid transfer](transfer.md) | `coarsen_grid`, `Transfer`, `interpolating_transfer`, `conservative_transfer`, `galerkin_product`: prolongation P, restriction R = M_H⁻¹ Pᵀ M_h and Galerkin coarse operators; `trace_plan` and `boundary_curve` for the trace onto a curve |
| [Filters](filter.md) | `gaussian_filter`, `box_filter`, `correlate1d`, `local_moments`, `fft_filter`, `median_filter`, `percentile_filter`, `window_map`, `bilateral_filter` and their kernels, on NumPy or JAX; `GaussianFilter`, `BoxFilter`, `Correlation`, `FFTFilter` and their `FilterPlan` with an adjoint |
| [Type aliases](typing.md) | `Shape` |
| [Exceptions](exceptions.md) | `FunctaxError`, `ValidationError`, `MissingExtraError` |

## Package overview

::: functax
    options:
      members: false
      show_root_heading: false
      show_source: false
