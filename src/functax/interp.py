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
content hash of its inputs.

`inverse_distance_direct` reads scattered samples once, on SciPy (the
``functax[scipy]`` extra), and imports without JAX; the other names need the
``functax[jax]`` extra and are imported when first used.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from functax._src.interp._neighbourhood_direct import inverse_distance_direct


if TYPE_CHECKING:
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
    from functax._src.interp._kernels import (
        Kernel,
        Polyharmonic,
        RadialKernel,
        Wendland,
    )
    from functax._src.interp._kriging import Kriging
    from functax._src.interp._locate import (
        check_outside,
        index_positions,
        locate,
        remap_taps,
    )
    from functax._src.interp._neighbourhood import InverseDistance
    from functax._src.interp._overlap import (
        OverlapBand,
        overlap_band,
        overlap_weights_1d,
    )
    from functax._src.interp._plan import (
        ComposedPlan,
        DerivativePlan,
        Plan,
        WindowedPlan,
    )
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

# The names that need the `functax[jax]` extra, and the module that holds each.
_LAZY: dict[str, str] = {
    "Akima": "functax._src.interp._series",
    "BSpline": "functax._src.interp._schemes",
    "BSplineBasis": "functax._src.interp._bases",
    "BandedPrefilter": "functax._src.interp._prefilter",
    "Basis": "functax._src.interp._bases",
    "Binning": "functax._src.interp._aggregate",
    "BinningPlan": "functax._src.interp._aggregate",
    "BrownianBridge": "functax._src.interp._covariance",
    "Chebyshev": "functax._src.interp._spectral",
    "ChebyshevFit": "functax._src.interp._spectral",
    "ChebyshevInterpolant": "functax._src.interp._spectral",
    "ComposedPlan": "functax._src.interp._plan",
    "Conservative": "functax._src.interp._conservative",
    "Cubic": "functax._src.interp._schemes",
    "CubicBasis": "functax._src.interp._bases",
    "CubicSpline": "functax._src.interp._series",
    "Delaunay": "functax._src.interp._triangulation",
    "DerivativePlan": "functax._src.interp._plan",
    "Fit": "functax._src.interp._fit",
    "Fourier": "functax._src.interp._spectral",
    "FourierReadout": "functax._src.interp._spectral",
    "GaussianPlan": "functax._src.interp._gaussian",
    "HermiteFit": "functax._src.interp._hermite",
    "HermiteGeometry": "functax._src.interp._hermite",
    "Identity": "functax._src.interp._fit",
    "Interpolant": "functax._src.interp._interpolant",
    "InverseDistance": "functax._src.interp._neighbourhood",
    "Kernel": "functax._src.interp._kernels",
    "KernelCovariance": "functax._src.interp._covariance",
    "KernelReadout": "functax._src.interp._rbf",
    "KernelSolve": "functax._src.interp._fit",
    "Kriging": "functax._src.interp._kriging",
    "Linear": "functax._src.interp._schemes",
    "LinearBasis": "functax._src.interp._bases",
    "LocalGeometry": "functax._src.interp._derivative",
    "LocalScheme": "functax._src.interp._schemes",
    "Nearest": "functax._src.interp._schemes",
    "NearestBasis": "functax._src.interp._bases",
    "NonlinearDerivativePlan": "functax._src.interp._series",
    "NonlinearPlan": "functax._src.interp._series",
    "OverlapBand": "functax._src.interp._overlap",
    "Pchip": "functax._src.interp._series",
    "Plan": "functax._src.interp._plan",
    "Policies": "functax._src.interp._policies",
    "Polyharmonic": "functax._src.interp._kernels",
    "PosteriorCovariance": "functax._src.interp._covariance",
    "RBF": "functax._src.interp._rbf",
    "RadialKernel": "functax._src.interp._kernels",
    "ReadGeometry": "functax._src.interp._derivative",
    "Readout": "functax._src.interp._stencil",
    "Scheme": "functax._src.interp._schemes",
    "SeriesInterpolant": "functax._src.interp._series",
    "SeriesScheme": "functax._src.interp._series",
    "Steffen": "functax._src.interp._series",
    "Stencil": "functax._src.interp._stencil",
    "Tensor": "functax._src.interp._schemes",
    "TransposedStencil": "functax._src.interp._aggregate",
    "Wendland": "functax._src.interp._kernels",
    "WindowedPlan": "functax._src.interp._plan",
    "bspline": "functax._src.interp._bases",
    "check_outside": "functax._src.interp._locate",
    "clenshaw": "functax._src.interp._spectral",
    "compose": "functax._src.interp._compose",
    "index_positions": "functax._src.interp._locate",
    "locate": "functax._src.interp._locate",
    "locate_curvilinear": "functax._src.interp._curvilinear",
    "overlap_band": "functax._src.interp._overlap",
    "overlap_weights_1d": "functax._src.interp._overlap",
    "plan_key": "functax._src.interp._cache",
    "remap_taps": "functax._src.interp._locate",
    "spline_poles": "functax._src.interp._prefilter",
    "tensor_stencil": "functax._src.interp._tensor",
}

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
    "inverse_distance_direct",
    "locate",
    "locate_curvilinear",
    "overlap_band",
    "overlap_weights_1d",
    "plan_key",
    "remap_taps",
    "spline_poles",
    "tensor_stencil",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        # All at once: `Scheme.from_config` finds a scheme among the loaded classes,
        # so a config must not depend on which names were used before it.
        for lazy_name, path in _LAZY.items():
            module = importlib.import_module(path)
            globals()[lazy_name] = getattr(module, lazy_name)
        return globals()[name]
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
