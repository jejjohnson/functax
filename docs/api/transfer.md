# Grid transfer

Grid transfer moves a field between a fine grid and a coarse grid nested in it. A prolongation $\mat{P}$ reads the coarse values at the fine nodes, and the restriction paired with it is its adjoint between the two grids' inner products. With $\mat{M}_h$ and $\mat{M}_H$ the diagonal matrices of the fine and coarse cell volumes,

$$
\mat{R} = \mat{M}_H^{-1} \mat{P}^\top \mat{M}_h,
$$

so that $\langle \mat{P} \vect{u}_H, \vect{v}_h \rangle_{\mat{M}_h} = \langle \vect{u}_H, \mat{R} \vect{v}_h \rangle_{\mat{M}_H}$. A `Transfer` holds $\mat{P}$ (a `Plan` from the coarse grid to the fine one) and both masses, and applies $\mat{P}$ with `prolong` and $\mat{R}$ with `restrict`. The design is §4.3 of the GeoStack page on [missing operators](https://github.com/jejjohnson/geostack/blob/main/docs/design/missing_operators.md).

## The nested coarse grid

`coarsen_grid` builds the coarse grid from the fine one. Vertex nesting keeps every $k$-th node, so an open axis of $n$ nodes keeps $(n - 1)/k + 1$ of them with both end nodes (gridax's multigrid, $n$ to $(n + 1)/2$ at $k = 2$). Cell nesting merges $k$ fine cells into one per axis, so each coarse cell holds $k^D$ fine cells. An axis that does not nest raises a `GeometryError` that names the padding which would make it nest: the grid is never padded or cropped, since a silent pad changes a conservative total.

## The scale of the restriction

On uniform cells $\mat{R} = c \mat{P}^\top$ with $c = (h/H)^D$. The scale cancels in the coarse-grid correction $\vect{e} = \mat{P} (\mat{R} \mat{A}_h \mat{P})^{-1} \mat{R} \vect{r}$, which is why a multigrid with $\mat{R} = \mat{P}^\top$ works, but it does not cancel when $\mat{R}$ is used on its own. `interpolating_transfer` takes `scale="mass"` (the default, the cell volumes) or a number $c$ (masses of ones on the fine grid and $1/c$ on the coarse one, so $\mat{R} = c \mat{P}^\top$). Measured on the design page's prototype and checked by the tests here:

| Restriction | Interior value of $\mat{R} \vect{1}$, 1-D, 65 to 33 points | Integral kept |
|---|---|---|
| $\mat{P}^\top$ (`scale=1.0`, gridax) | 2 | no |
| $\frac{1}{2} \mat{P}^\top$ (`scale="mass"`, uniform cells) | 1 | on uniform cells |
| $k^{-D} \mat{P}^\top$, conservative, $k = 2$ and $3$ in 2-D | 1 | to $10^{-14}$ |
| $2^{-D} \mat{P}^\top$, conservative, at $k = 3$ | 9/4 | no |
| $\mat{M}_H^{-1} \mat{P}^\top \mat{M}_h$, fine edges 0, 1, 3, 6, 10 into 0, 3, 10 | 1 | yes (1.000, where $\frac{1}{2} \mat{P}^\top$ gives 1.500) |

`conservative_transfer` copies each coarse value into its fine cells and restricts by the area-weighted mean, $(\mat{R} \vect{u})(C) = |C|^{-1} \sum_{c \subset C} |c| u(c)$, so a constant restricts to itself and the integral is kept on any rectilinear grid.

## Galerkin coarse operators

`Transfer.galerkin` returns $\mat{A}_H = \mat{R} \mat{A}_h \mat{P}$ as a matrix-free lineax operator. It is tagged symmetric only when $\mat{A}_h$ is and both masses are uniform, so that $\mat{R}$ is a multiple of $\mat{P}^\top$. On nonuniform cells $\mat{R} \mat{A}_h \mat{P}$ is self-adjoint in the $\mat{M}_H$ inner product but not symmetric, so it gets no tag; a solver that needs a symmetric coarse operator uses a transfer with `scale=1.0` ($\mat{P}^\top \mat{A}_h \mat{P}$). `galerkin_product` composes any $\mat{R}$, $\mat{A}_h$ and $\mat{P}$ without a tag.

## The trace and fluxes

The trace $\gamma$ restricts a function on $\Omega$ to a curve $\Gamma$, $\gamma u = u|_{\Gamma}$. It is bounded from $H^1(\Omega)$ to $H^{1/2}(\Gamma)$ but not from $L^2(\Omega)$, so the discrete trace reads from an interpolant that is at least continuous. `trace_plan` is a `Plan` from the grid to the nodes of a `CurveRule`, bilinear by default, and refuses a nearest-neighbour scheme. Its adjoint sends a function on $\Gamma$ to a line source. The flux of a column $\Delta\Omega$ carried by a wind $\vect{u}$ through $\Gamma$ is then one rule sum,

$$
\Phi = \int_{\Gamma} \gamma(\Delta\Omega) \vect{u} \cdot \vect{n} \mathrm{d}\ell \approx \sum_q \Delta s_q \gamma(\Delta\Omega)_q \vect{u}_q \cdot \vect{n}_q,
$$

which integrix computes with `integrix.rule.integrate` on the same rule. On the design page's Gaussian plume (20 m pixels, 400 nodes across the wind) the trace gives $\Phi / Q$ within $10^{-3}$ at 0° and 30° to the grid, where a one-pixel strip is biased by up to 12 % at 30°. `boundary_curve` gives the closed boundary of a 2-D grid's node hull as a curve rule with outward normals, so $\oint \vect{u} \cdot \vect{n} \mathrm{d}\ell = \int_{\Omega} \nabla \cdot \vect{u} \mathrm{d}A$ can be checked on any grid.

::: functax.transfer
