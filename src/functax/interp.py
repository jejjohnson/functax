"""Interpolation: stencils, locate and policies, schemes and plans with adjoints.

A scheme is configuration; a plan freezes it for one source and one target
geometry. Every plan reads a field as

    f̂(X_*) = H 𝒮(y),

with y ∈ ℝᴺ the samples at the N source nodes, X_* ∈ ℝ^{M×D} the M targets of
D coordinates each, a fit c = 𝒮(y) ∈ ℝ^{D_c} from the samples to D_c
coefficients (the identity for local schemes, c = y), and a linear read-out
H ∈ ℝ^{M×D_c} from the coefficients to the values f̂ ∈ ℝᴹ at the targets. Rows
of H are indexed by the target k = 1, …, M. A residual r ∈ ℝᴹ goes back
through the hand-written adjoint 𝒮ᵀ Hᵀ. Plans compose (``outer @ inner``), cut to
windows of a grid target (``plan[window]``) and export their stencil for
gaussx (``plan.to_gaussx()``) or as a SciPy sparse matrix
(``plan.to_scipy()``). Schemes and policies round-trip
through strict JSON, plans through bytes, and `plan_key` names a plan by the
content hash of its inputs. Needs the ``functax[jax]`` extra.
"""

from __future__ import annotations

from functax._src.interp._aggregate import Binning, BinningPlan, TransposedStencil
from functax._src.interp._bases import (
    Basis,
    BSplineBasis,
    CubicBasis,
    LinearBasis,
    NearestBasis,
    bspline,
)
from functax._src.interp._cache import plan_key
from functax._src.interp._compose import compose
from functax._src.interp._conservative import Conservative
from functax._src.interp._covariance import (
    BrownianBridge,
    KernelCovariance,
    PosteriorCovariance,
)
from functax._src.interp._curvilinear import locate_curvilinear
from functax._src.interp._derivative import LocalGeometry, ReadGeometry
from functax._src.interp._fit import Fit, Identity, KernelSolve
from functax._src.interp._gaussian import GaussianPlan
from functax._src.interp._hermite import HermiteFit, HermiteGeometry
from functax._src.interp._interpolant import Interpolant
from functax._src.interp._kernels import Kernel, Polyharmonic, RadialKernel, Wendland
from functax._src.interp._kriging import Kriging
from functax._src.interp._locate import (
    check_outside,
    index_positions,
    locate,
    remap_taps,
)
from functax._src.interp._neighbourhood import InverseDistance
from functax._src.interp._overlap import OverlapBand, overlap_band, overlap_weights_1d
from functax._src.interp._plan import ComposedPlan, DerivativePlan, Plan, WindowedPlan
from functax._src.interp._policies import Policies
from functax._src.interp._prefilter import BandedPrefilter, spline_poles
from functax._src.interp._rbf import RBF, KernelReadout
from functax._src.interp._schemes import (
    BSpline,
    Cubic,
    Linear,
    LocalScheme,
    Nearest,
    Scheme,
    Tensor,
)
from functax._src.interp._series import (
    Akima,
    CubicSpline,
    NonlinearDerivativePlan,
    NonlinearPlan,
    Pchip,
    SeriesInterpolant,
    SeriesScheme,
    Steffen,
)
from functax._src.interp._spectral import (
    Chebyshev,
    ChebyshevFit,
    ChebyshevInterpolant,
    Fourier,
    FourierReadout,
    clenshaw,
)
from functax._src.interp._stencil import Readout, Stencil
from functax._src.interp._tensor import tensor_stencil
from functax._src.interp._triangulation import Delaunay


# plain sorted order (test_submodules_declare_all); ruff's isort-style order
# would put the all-caps RBF first
__all__ = [  # noqa: RUF022
    "Akima",
    "BSpline",
    "BSplineBasis",
    "BandedPrefilter",
    "Basis",
    "Binning",
    "BinningPlan",
    "BrownianBridge",
    "Chebyshev",
    "ChebyshevFit",
    "ChebyshevInterpolant",
    "ComposedPlan",
    "Conservative",
    "Cubic",
    "CubicBasis",
    "CubicSpline",
    "Delaunay",
    "DerivativePlan",
    "Fit",
    "Fourier",
    "FourierReadout",
    "GaussianPlan",
    "HermiteFit",
    "HermiteGeometry",
    "Identity",
    "Interpolant",
    "InverseDistance",
    "Kernel",
    "KernelCovariance",
    "KernelReadout",
    "KernelSolve",
    "Kriging",
    "Linear",
    "LinearBasis",
    "LocalGeometry",
    "LocalScheme",
    "Nearest",
    "NearestBasis",
    "NonlinearDerivativePlan",
    "NonlinearPlan",
    "OverlapBand",
    "Pchip",
    "Plan",
    "Policies",
    "Polyharmonic",
    "PosteriorCovariance",
    "RBF",
    "RadialKernel",
    "ReadGeometry",
    "Readout",
    "Scheme",
    "SeriesInterpolant",
    "SeriesScheme",
    "Steffen",
    "Stencil",
    "Tensor",
    "TransposedStencil",
    "Wendland",
    "WindowedPlan",
    "bspline",
    "check_outside",
    "clenshaw",
    "compose",
    "index_positions",
    "locate",
    "locate_curvilinear",
    "overlap_band",
    "overlap_weights_1d",
    "plan_key",
    "remap_taps",
    "spline_poles",
    "tensor_stencil",
]
