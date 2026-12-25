---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## Module map

| Module | Owns | Lands in |
|---|---|---|
| `_typing.py` | PEP 695 aliases shared across areas (`Shape`) | #14 |
| `exceptions.py` | `FunctaxError` and its subclasses `ValidationError` (also a `ValueError`) and `MissingExtraError` (also an `ImportError`) | #14 |
| `_src/_backend.py` | `require_jax` and `JAX_EXTRA`, the import-time check for the `functax[jax]` extra | #14 |
| `geometry` | CRS-free axes, grids and point sets; the sphere; the affine raster kernels in `geometry.affine` | Wave 0 (#15, #16, #17) |
| `basis` | the basis zoo and Fourier features, moved in from geonnax | Wave 1 (#19, #21) |
| `diffops` | derivatives of continuous fields | Wave 1 (#22) |
| `transform` | spherical-harmonic transform, NUFFT, Chebyshev transforms; the continuous wavelet transforms on NumPy or JAX, in the NumPy-only base | Waves 1 and 4 (#23, #46), #197 |
| `interp` | `Stencil`, `Scheme`, `Plan` and every interpolation scheme; inverse-distance weighting on SciPy, `inverse_distance_direct`, in the base install (it needs the `scipy` extra when it runs) | Waves 2 and 3 |
| `project` | least-squares, Galerkin and variational fits, and gap fill; the gap fill on SciPy, `fill_gaps_direct`, in the base install (it needs the `scipy` extra when it runs) | Wave 3 (#42), #240 |
| `quad` | quadrature rules on intervals and the sphere | Waves 1 and 4 (#20, #44, #45) |
| `transfer` | grid transfer between nested grids: the coarse grid, prolongation P with the restriction R = M_H⁻¹ Pᵀ M_h, Galerkin coarse operators; the trace onto a curve rule and the boundary curve of a grid | #212, #213 |
| `filter` | discrete filters on grids (separable smoothing, windowed statistics), on NumPy or JAX, with SciPy's boundary names and the masked-gap rule; in the NumPy-only base; filter plans with a hand-written adjoint, loaded lazily with the `jax` extra | #184 (#185 to #189), #211 |

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your example and fails in someone else's pipeline or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **NumPy** | the base install: the affine raster kernels, and host-side fits | The affine kernels take the array namespace of their input and import JAX only when a JAX array arrives (decision 16). No NumPy call inside a traced apply. |
| **JAX** | every apply | Traceable: static shapes, no Python control flow on traced values, no host round-trips. `jit`, `vmap` and `grad` agree with an eager loop. |
| **Equinox** | geometry types, stencils, plans and bases as `eqx.Module`s | Arrays are always leaves; configuration is `eqx.field(static=True)`. Field checks in `__check_init__`, checks on traced values with `eqx.error_if`. |
| **lineax** | the lineax view of a plan (`operator()`), and every solve | Solve, never invert; never `jnp.linalg.solve` or `inv`. |
| **einx** | reductions, contractions, broadcasts and rearranges | No `axis=`, `.T`, `reshape` or `[:, None]`. |
| **jaxtyping** | array annotations | Named dims from the shared vocabulary ("House style"); checked at runtime in tests through the import hook in `conftest.py`. |
| **SciPy** (test group) | the oracle every scheme is tested against | A test oracle, not a runtime dependency. |
| **pytest + `--doctest-modules`** | the suite and every docstring `Examples:` block | An example's expected output is what the code prints; a stale example is a failing test. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| `try: import jax` with a hand-written message | `require_jax(__name__)` (`functax._src._backend`), which raises `MissingExtraError` naming `functax[jax]` |
| A new exception for bad input or a missing extra | `ValidationError`, `MissingExtraError` |
| `tuple[int, ...]` for a grid shape | `Shape` (`functax._typing`) |
| Reading an `Affine`, six numbers or a 3 × 3 matrix into (a, b, c, d, e, f) | `as_transform` (`functax._src.geometry._transform`, NumPy only) |
| A malformed axis, grid or point set | `GeometryError` (a `ValidationError`) |
| A value check that must survive `jit`, or a floating-dtype check | `check_values`, `require_floating` (`functax._src._checks`) |
| Casting an integer input (time steps, indices) to float before a trigonometric or affine map | `promote_integers` (`functax._src._dtypes`), geonnax's rule: integers become float32, floats keep their dtype |
| `jnp.linalg.solve`, `jnp.linalg.inv`, a hand-rolled CG | lineax (`lx.linear_solve` with the right solver) |
| The transpose of a linear map | the plan's hand-written adjoint, checked against `jax.linear_transpose` by the dot-product test |
| A SciPy comparison, a dot-product test, a `jit`/`vmap` agreement check or a finite-difference gradient check in a test | `assert_matches_oracle`, `assert_adjoint`, `assert_transpose_matches`, `assert_traces`, `assert_grad_matches_fd` (`tests/_harness.py`; "Testing a scheme" in `docs/contributing.md`) |
| `x.T`, `x.reshape(...)`, `x[:, None]`, `jnp.sum(x, axis=…)` | `einx.rearrange`, `einx.sum` and friends |
| A cell locate, a `searchsorted` on an axis, a boundary remap, an outside or missing-sample rule | `locate`, `index_positions`, `remap_taps`, `check_outside`, `Policies` (`functax.interp`) |
| Bilinear (or D-linear) weights, a nearest-neighbour sampler, Keys cubic weights, a spline prefilter, `map_coordinates`, a hand-written transpose of a sampler | `Nearest`, `Linear`, `Cubic`, `BSpline`, `Tensor` and their `Plan` (`plan(y)`, `plan.adjoint(r)`, `plan.operator()`), or `tensor_stencil` with a `Basis` per axis (`functax.interp`) |
| Two samplers applied in turn, a product of sparse matrices, a chip warped with a margin, interpolation indices and weights for gaussx (SKI), a `scipy.sparse` matrix of interpolation weights | `outer @ inner` (`ComposedPlan`, or `compose` on two `Stencil`s), `plan[window]` (`WindowedPlan`), `plan.to_gaussx()`, `plan.to_scipy()` (`functax.interp`) |
| A sampler rebuilt inside `lax.scan` for moving particles, a `map_coordinates` call at departure points | `scheme.fit(source, data)` → `Interpolant`, called at the current positions (`functax.interp`) |
| Points on the sphere with quadrature weights (Fibonacci, Gauss–Legendre, lon/lat cells, HEALPix), an icosphere, lumped vertex areas | `fibonacci_sphere`, `gauss_legendre_grid`, `latlon_grid`, `healpix_grid`, `icosphere`, `mesh_vertex_areas` (`functax.geometry`), `gauss_legendre` (`functax.quad`) |
| P1 finite-element mass and stiffness of a triangle mesh, the cotangent Laplacian, barycentric interpolation at points | `p1_matrices`, `p1_interpolation` (`functax.geometry`) |
| Quadrature nodes and weights on an interval (`leggauss`, Clenshaw–Curtis weights, `scipy.integrate.trapezoid` or `simpson` weights on a field's own nodes) | `Rule`, `gauss_legendre`, `clenshaw_curtis`, `trapezoid`, `simpson` (`functax.quad`); a rule is data, and integrix sums with it |
| A sphere integral with Gauss–Legendre, lon/lat, HEALPix or Fibonacci weights scaled to a radius, the exactness degree of a sphere grid | `SphereRule`, `sphere_gauss_legendre`, `sphere_latlon`, `sphere_healpix`, `sphere_fibonacci` (`functax.quad`) |
| Pixel or cell areas of a grid (the determinant ae − bd, products of cell widths, a² Δλ Δ sin φ for lon/lat cells), an area-weighted sum of an image | `cell_area` (`functax.quad`; weights in the grid's shape, `sphere_radius=…, unit=…` on the sphere) |
| A line integral or a flux across a transect, a strip of pixels one pixel wide standing in for a curve, a line-of-sight sum | `polyline` and its `CurveRule` (`functax.quad`): arc-length weights and, in 2-D, unit normals; `trace_plan` (`functax.transfer`) reads a grid field on its nodes, and `boundary_curve` is the closed boundary of a grid |
| ECEF conversions, east/north/up frames, tangent-vector components, a tangent-plane projection, a rotation to the pole | `lonlat_to_ecef`, `ecef_to_lonlat` (with `semi_major`, `flattening`), `enu_basis`, `tangent_to_cartesian`, `cartesian_to_tangent`, `local_tangent_plane`, `rotation_to_pole` (`functax.geometry`) |
| Legendre polynomials, associated Legendre functions, real or vector spherical harmonics, needlets, a harmonic times a radial polynomial | `legendre_polynomials`, `associated_legendre` (`functax.basis.polynomial`), `real_spherical_harmonics`, `vector_spherical_harmonics`, `needlet_basis`, `shell_basis` (`functax.basis.sphere`) |
| A Legendre series ∑ₗ cₗ Pₗ(x) summed by a hand-written recurrence (kernellib's sphere-series and axial kernels) | `legendre_series` (`functax.basis.polynomial`), kernellib's signature, exact gradient at x = ±1 |
| Functions concentrated in a cap, a polar gap or a region of the sphere, a spherical point-in-polygon test | `slepian_cap_basis`, `slepian_polar_gap_basis`, `slepian_region_basis`, `spherical_polygon_mask` (`functax.basis.slepian`) |
| Laplacian eigenfunctions of a box (Dirichlet, Neumann or periodic per axis), a divergence-free or curl-free vector basis | `fourier_basis`, `fourier_eigenvalues` (`functax.basis.fourier`), `divfree_basis`, `curlfree_basis` (`functax.basis.vector`) |
| Radial bumps at chosen centres (Gaussian or compact Wendland, flat or on the sphere), a Gabor frame, plane waves under a compact taper, a Hann or cos² window of a scaled distance, an orthonormal wavelet basis | `rbf_basis`, `spherical_rbf_basis`, `wendland_c2`, `wendland_c4`, `gabor_frame`, `gabor_frame_grid`, `wave_packets`, `raised_cosine`, `wavelet_basis_1d`, `wavelet_basis_2d` (`functax.basis.local`) |
| Empirical orthogonal functions (PCA) of a data matrix, area-weighted EOFs (NumPy or JAX), graph or mesh Laplacian eigenpairs | `eof_basis` (`weights=`), `graph_laplacian_eigpairs`, `cotangent_laplacian_eigpairs` (`functax.basis.eigen`) |
| `jax.grad`, `jax.jacfwd` or a Hessian trace written around a field of one point, a surface gradient or Laplace–Beltrami operator on the sphere | `gradient`, `jacobian_field`, `divergence`, `curl2d`, `laplacian`, `surface_grad`, `surface_grad_enu`, `laplace_beltrami` (`functax.diffops`) |
| A Torrence and Compo continuous wavelet transform (Morlet, Paul, DoG), its inverse, its scales or cone of influence | `cwt`, `icwt`, `Mother`, `wavelet_scales`, `cone_of_influence` (`functax.transform`), NumPy or JAX |
| A directional 2-D Morlet wavelet transform, a local wavelet cross-spectrum, a 2-D cone of influence with land or NaN gaps | `cwt_2d`, `wavelet_cross_spectrum_2d`, `cone_of_influence_2d`, `scale_to_wavenumber`, `wavenumber_to_scale` (`functax.transform`), NumPy or JAX |
| A spherical-harmonic analysis or synthesis on a lat/lon grid, Fourier coefficients of scattered samples, a Fourier series at scattered points | `SphericalHarmonicTransform`, `nonuniform_rfft`, `nonuniform_irfft` (`functax.transform`) |
| Chebyshev–Gauss–Lobatto or Gauss nodes, a DCT-I or DCT-II Chebyshev transform between nodal values and Chebyshev coefficients (1-D or tensor-product 2-D), spectraldiffx's `ChebyshevGrid` nodes and `ChebyshevTransform1D/2D` | `chebyshev_nodes` (`functax.geometry`), `ChebyshevTransform1D`, `ChebyshevTransform2D` (`functax.transform`), with spectraldiffx's order (descending) and normalisation |
| Random Fourier features at given frequencies, `cos`/`sin` features of a time or coordinate, Gaussian time windows, piecewise-linear (hat) windows on knots | `rff_forward`, `rff_cosine_forward`, `fourier_features`, `seasonal_features`, `gaussian_window_features`, `hat_features` (`functax.basis.features`) |
| A multigrid prolongation and restriction written as stencils, a coarse grid built by slicing every second node, R = Pᵀ or ¼ Pᵀ by hand, a Galerkin product R A P | `coarsen_grid`, `interpolating_transfer`, `conservative_transfer`, `Transfer.galerkin`, `galerkin_product` (`functax.transfer`): R = M_H⁻¹ Pᵀ M_h from the cell volumes |
| Area-weighted (conservative) regridding, a block mean at an integer factor, 1-D cell overlap lengths, cell edges from centres or CF bounds, regridding a swath or a curvilinear grid without ESMF, polygon clipping, the area of a spherical polygon | `Conservative` (`sphere=True, unit=…` on the sphere) and its `Plan`, `overlap_weights_1d` and its band form `overlap_band` (`functax.interp`), `Axis(edges=…)` and `Axis.cell_edges()`, `spherical_polygon_area` (`functax.geometry`) |
| A 1-D cubic spline, PCHIP, Akima or Steffen, `interpax.interp1d`, a monotone lookup table | `CubicSpline`, `Pchip`, `Akima`, `Steffen` and `scheme.fit(axis, y)` (`functax.interp`); interpax stays out of the stack (decision 14) |
| A `cKDTree` k-nearest search with inverse-distance weights, IDW gridding of scattered points, a neighbour search on lon/lat | `InverseDistance` and its `Plan` (`functax.interp`): a tree on the host, a chunked brute force under `jit`, the chord metric for `Points(metric="chord")`; `inverse_distance_direct` for data gridded or filled once (SciPy, no JAX, Euclidean) |
| `scipy.interpolate.LinearNDInterpolator`, barycentric weights on a triangle mesh, a `find_simplex` locate | `Delaunay()` or `Delaunay(simplices=mesh)` and its `Plan` (`functax.interp`): D + 1 taps, NaN outside the hull |
| `binned_statistic_dd`, a histogram or `searchsorted` binning of samples into cells, particle deposition (cloud-in-cell), a hand-written `segment_sum` over cell indices | `Binning(statistic, weights)` and its `BinningPlan` (`functax.interp`): the adjoint Hᵀ of the nearest or linear sampling stencil, normalised for the mean, differentiable in the positions |
| A radial basis function interpolant, a thin-plate spline, `scipy.interpolate.RBFInterpolator`, a kernel solve with a polynomial tail, a kernel passed in from another library | `RBF` with `Polyharmonic`, `Wendland` or any `Kernel` callable, `KernelSolve` and `KernelReadout` (`functax.interp`) |
| Simple, ordinary or universal kriging, a GP posterior mean and variance on scattered sources, a dense posterior covariance with samples | `Kriging` (a `GaussianPlan` with a `KernelCovariance`, `functax.interp`) |
| `np.linalg.lstsq` onto a basis, a ridge regression, a projection with quadrature weights | `least_squares`, `galerkin` (`functax.project`) |
| A hand-rolled 3D-Var / DIVA-style smoothing solve, (HᵀR⁻¹H + λLᵀL)x = HᵀR⁻¹y, with H, R⁻¹ and L as operators | `Variational` (`functax.project`), a `Fit` that sits in a `Plan` |
| A Jacobi or SOR loop that fills NaN holes, a Laplace or biharmonic inpaint | `fill_gaps_direct` for a fill done once per field (SciPy, no JAX), `fill_gaps` inside a compiled function or under a gradient (`functax.project`) |
| `scipy.signal.resample`, an FFT zero-padding to upsample a periodic signal, geonnax `band_limited_resize` on one axis | `Fourier` and its `Plan` (`functax.interp`), with an adjoint |
| `scipy.ndimage.gaussian_filter`, `uniform_filter`, `correlate1d` or `correlate` on a grid, `fftconvolve` with a disc, `median_filter`, `percentile_filter` or `generic_filter`, a hand-built stack of shifted windows, `cv2.bilateralFilter` or an edge-preserving smoother, a hand-written moving average, zero padding before smoothing, a local mean and variance for despeckling | `gaussian_filter`, `box_filter`, `correlate1d`, `local_moments`, `fft_filter` for a wide or non-separable kernel, `median_filter`, `percentile_filter`, `window_map` for windowed statistics, `bilateral_filter` for edges (`functax.filter`): NumPy or JAX, SciPy's boundary names, `mask=` for gaps |
| The transpose of a blur or a point-spread function for a gradient, the forward filter used as its own adjoint, a masked normalised convolution inside a retrieval | `GaussianFilter`, `BoxFilter`, `Correlation`, `FFTFilter` and their `FilterPlan` (`functax.filter`): `plan.adjoint`, `plan.operator()`, `self_adjoint`; they need the `functax[jax]` extra and load lazily |
| A radial band-pass in Fourier space, `scipy.signal.filtfilt` or `sosfiltfilt`, Lanczos or Kaiser windowed-sinc taps, a Butterworth design | `band_pass`, `fir_taps`, `fir_filtfilt`, `butterworth_sos`, `sos_filtfilt` (`functax.filter`), NumPy or JAX |
| Padding by a boundary mode, normalised convolution over a mask or NaN, per-axis boundary or width arguments in a new filter | `pad_axis`, `normalised`, `per_axis`, `check_boundary` (`functax._src.filter._boundary`) |
| `numpy.polynomial.chebyshev.chebval` or a hand-written Clenshaw sum in JAX, reading samples on Chebyshev nodes at arbitrary points, a Chebyshev read-out matrix T_pk = T_k(x_p) | `clenshaw`, `Chebyshev(n_coefficients=K)` with `ChebyshevFit` and `ChebyshevInterpolant` (`functax.interp`), with an adjoint |

## The contracts

Everything composes because it keeps these contracts; the tests in "What enforces them" check most of them.

### 1. Public functions and modules

- **Validate once, at the boundary.** A public function or module checks its inputs and raises `ValidationError` whose message names the argument: `'shape' must have one positive length per axis, got (0, 3)`. Static checks go in `__check_init__`; checks on traced arrays use `eqx.error_if`, so they survive `jit`. Internal helpers assume well-formed data.
- **Pure and traceable.** Never mutate an input. An apply runs under `jit`, `vmap` and `grad` with static shapes.
- **Precision is the caller's.** Preserve the input dtype and never cast silently; create constants in the input's dtype (`jnp.asarray(c, dtype=x.dtype)`) or as Python scalars.
- **Documented.** Google-style docstring in the `python-style` layout: a one-line summary, the defining equation in Unicode (`eman-style-math`, no `$…$` in docstrings), `Algorithm:` for a function that implements a method, `Args:` (meaning and symbol, no type), `Returns:`, `Raises:` and an executable `Examples:` block whose outputs are shapes, `allclose` booleans or reprs, never raw floats.

### 2. The two installs

- A module in the NumPy-only base (`functax`, `functax.geometry`, `functax.geometry.affine`, `functax.filter`, `functax.transform`, `functax._src._backend`, `functax._src.geometry._affine`, `functax._src.geometry._transform`, `functax._src.filter`, `functax._src.transform._wavelet`, `functax._src.transform._wavelet_2d`, `functax.project`, `functax._src.project._fill_direct`, `functax.interp`, `functax._src.interp._neighbourhood_direct`, `functax.basis` (its `__init__`), `functax.basis.eigen`, `functax._src.basis._eof`) imports nothing from the `jax` extra at module level. A JAX type it needs to re-export is reached lazily, through a module `__getattr__`.
- Every other module calls `require_jax(__name__)` before its first JAX import.
- A module that joins the base adds itself to `BASE_MODULES` in `tests/integration/test_install.py` and to the imports in the `base-install` job of `environments.yml`.

### 3. Linear read-outs (from Wave 2)

- A linear scheme passes the dot-product test, ⟨Hx, r⟩ = ⟨x, Hᵀr⟩ to 1e-12 relative in float64, on random x and r (gate G2-adjoint).
- It equals its SciPy oracle (`scipy.ndimage.map_coordinates`, `RegularGridInterpolator`, or the one its issue names) to 1e-12 relative in float64 on interior targets (G2-oracle).
- `jit`, `vmap` and `grad` agree with an eager loop to 1e-12 relative (G2-trace).

### 4. Exceptions

- Every error derives from `FunctaxError` **and** the closest standard-library exception, so `except ValueError` keeps working. A new error goes into `exceptions.py`, is exported, and joins the parametrised lists in `tests/fast/test_exceptions.py`.

### The public API

- Logic lives in `functax._src.<area>`; the public area module only re-exports, from its own sorted `__all__`. The top-level `functax.__all__` holds only the exceptions and `__version__`; both stay sorted (ruff's `RUF022` and `test_all_is_sorted_and_unique` agree on the order).
- A new top-level module joins `SUBMODULES` (a subpackage joins `SUBPACKAGES`) in `tests/fast/test_public_api.py`, and gets its own page in `docs/api/` (a `::: functax.<module>` block), a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`; a name on an existing module's page is picked up by its `:::` block.
- Run `uv run poe capabilities` after any public API change.
- Downstream agents read functax through the Claude Code plugin in `plugins/functax/` (published by `.claude-plugin/marketplace.json`). It is a shelf: `plugins/functax/tree/shelf.toml` lists three listed skills, ten units and one entry per job. When you add, rename or remove a public name, put it in an entry of `shelf.toml`, name it in that entry's file (`plugins/functax/skills/<skill>/shelf/<entry>.md`) and run `uv run poe skill-shelf`. A new public module also gets a line under `[modules]`.
- `scripts/skill_shelf.py` is the copy of the shelf check that every GeoStack library carries: geostack owns it (`scripts/templates/skill_shelf.py` there) and rewrites it here with `python scripts/skill_tree.py --shelf-check functax`, so never edit it in this repository. It is the second exception to the `cyclopts` and `loguru` rule below, for that reason. The "Builds on" block at the end of each `SKILL.md` is generated by geostack too.
- Link prose to the API by the public name (``[`FunctaxError`](xref:api#functax.FunctaxError)``), see "Documentation".

## House style: Python

`python-style` is the house style. Its general rules:

- Python 3.12+, `from __future__ import annotations` in every module, type hints on every public function, `X | None` over `Optional`, specific exceptions with `raise … from …`, pure functions with side effects isolated and explicit.
- Every module opens with a docstring saying what it holds, in one or two sentences.
- Docstrings follow the layout in "The contracts" above; `Examples:` gives two or three cases (typical, edge, composition), each building its own small data, and `References:` names the paper when one defines the method.
- Comments go above the line, never beside it. A mathematical line has its Unicode equation above it (`# x̄ = (1/N) ∑ᵢ xᵢ`), a long function is split into stages with step headers (`# --- whiten ---`), and every other comment says why, not what.
- Names are descriptive (`posterior_precision`, not `Lam`); the symbol lives only in the equation comment.
- One operation per line, no nested calls that hide an intermediate result, 88 columns.
- One package base error; subclasses are named by what failed.
- Extract only real duplicates (code that must change together); code that merely looks alike stays separate.

## House style: JAX and Equinox

functax uses JAX, so the JAX/Equinox rules of `python-style` apply in full:

- **Layout.** Logic lives only under `functax/_src/`; a public module only re-exports (`from functax._src.geometry.grids import RegularGrid`). One concept per file: a protocol and its implementations share a file, and a file splits when a second concept appears, not at a line count.
- **Imports.** Modules under fixed aliases, never bare function imports: `import einx`, `import equinox as eqx`, `import jax`, `import jax.numpy as jnp`, `import lineax as lx`. jaxtyping names (`from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray`) are the one exception.
- **Types and shapes.** Every array argument and return is annotated with jaxtyping and named dims (`Float[Array, "obs channel"]`); shapes live in types, never in comments. Dims come from the shared vocabulary of `python-style` (`sample`, `test`, `member`, `batch`, `time`, `cell`, `obs`, `channel`, `var`, `level`, `inducing`, `state`, `latent`, `param`); functax adds `node` (the nodes of an `Axis`), `dim` (the D coordinates of a point), `feature` (the columns of a feature map or basis), `vertex` and `triangle` (of a mesh), `term` (the P terms of a polynomial tail or drift), `coefficient` (the N + P coefficients of a kernel fit) `free` (the N − P directions of the null space of a tail), `edge` (the n + 1 cell edges of an axis; `source_edge` and `target_edge` by role) `mode` (the modes k of a spectral expansion, such as Chebyshev coefficients; `mode_y` and `mode_x` by axis) and `fine` and `coarse` (the flat nodes of the two grids of a grid transfer), and a new functax-specific dim is added here with the first module that needs it. Types are checked at runtime in tests only, through the jaxtyping import hook in `conftest.py`.
- **Array operations.** einx for reductions, contractions, broadcasts and rearranges, never `axis=`, `.T`, `reshape` or `[:, None]`. einx is for dense arrays: a linear operator keeps its own methods (`.mv`, `.T`, the solve primitives) and is never materialised to use einx. Two axes of the same dim are named by role (`row col`, `next prev`), never `i j`. lineax for linear solves: solve, never invert.
- **Modules and functions.** Arrays live in `eqx.Module`s and are always leaves, never static fields; host-side records that are never traced are frozen dataclasses. Modules carry state, functions carry transforms. Fixed parameters (a scheme's order, a basis's θ) are fields; data goes into `__call__`. One parameterisation per module. Inputs that travel together form their own small module. Protocols are abstract modules with `eqx.AbstractVar`. Few positionals, the rest keyword-only after `*`. Updates go through public `with_*` methods: config fields with `dataclasses.replace` (so `__check_init__` re-runs), array leaves with `eqx.tree_at`. `vmap` sits outside `jacrev`.
- **No `jax.jit` inside the library.** Functions and modules stay un-jitted, and the caller compiles once at the top (around a whole step, loss or solve). An internal jit is inlined under the caller's jit anyway; on its own it fixes which arguments must be static and hides compile time in an ordinary call. Tests and `tests/_harness.py` may jit, as callers do. Eager calls that are slow because einx compiles each new shape are a test-tier matter (`tests/slow`), not a reason to jit. One exception ([#241](https://github.com/jejjohnson/functax/issues/241)): a plan builder that runs one small solve per target compiles that batch itself (`_local_weights` in `_src/interp/_rbf.py`), because plans are usually built eagerly, where it is five times faster.
- **PRNG keys** are keyword-only, named `key`, and last; split once at the top into one named key per stochastic stage.
- **Validation.** Static checks on fields in `__check_init__`; value checks on traced arrays with `eqx.error_if` (`check_values` in `functax._src._checks` raises a `FunctaxError` on concrete arrays and defers to `eqx.error_if` under `jit`). The jaxtyping hook in `conftest.py` rejects anything outside an annotation before the module's own check runs, so: annotate a non-array input with what the code accepts (`ArrayLike | Sequence[float]` for a constructor that coerces, `str` for an option checked against a fixed set), not the narrower type it is coerced to; keep the jaxtyping shape annotation on an array argument, and test the module's own shape and dtype checks through `inspect.unwrap(fn)`, which skips the hook (as `tests/fast/geometry/test_sphere.py` does).
- **Precision.** The caller decides: preserve the input dtype, never cast silently, and create constants in the input's dtype or as Python scalars. Tests that need float64 get it from `conftest.py`.
- **Configuration.** Objects round-trip through `get_config()` / `from_config()`, with arrays excluded (strict JSON for schemes, #33).
- **Tests.** Every public forward function gets four: a closed-form or SciPy oracle at a stated tolerance (`rtol=1e-12` in float64), hypothesis properties, a gradient check (`jacrev` against central differences), and transform invariance (eager, `jit` and `vmap` agree with a Python loop). A linear read-out adds the dot-product test.

functax departs from `python-style` in two places, on purpose. Every error inherits the closest standard-library exception as well as `FunctaxError` (an open question in `python-style`, settled here). The NumPy-only base modules (`geometry.affine`, `_src._backend`) use plain NumPy-namespace code without `eqx.Module` or jaxtyping, because they must import without the extra.

**CLIs and scripts** use `cyclopts` for arguments and `loguru` for output; never argparse, click, typer, progress `print`s or stdlib `logging`. For a repo script they are in the `dev` group already; for a package CLI they are runtime dependencies and need the usual discussion. One exception remains: `scripts/capabilities.py` still uses `argparse` and `print`; move it over when you next change it (`scripts/build_docs.py` shows the pattern: a `cyclopts.App` with `@app.default`, and `loguru` for every message).
