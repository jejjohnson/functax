"""Shared pytest configuration.

The oracle comparisons run in float64, so JAX's 64-bit mode is enabled for the
whole suite, and jaxtyping checks every annotated array at runtime through its
import hook (`python-style`). The guard keeps the suite importable in a
NumPy-only install, where only the JAX-free modules can be tested.
"""

from __future__ import annotations


try:
    import jax
    from jaxtyping import install_import_hook
except ImportError:  # pragma: no cover - exercised only in a NumPy-only install
    pass
else:
    jax.config.update("jax_enable_x64", True)
    # Installed before pytest imports functax for doctest collection, so every
    # functax module imported afterwards is checked with beartype.
    install_import_hook("functax", "beartype.beartype")


# The unit tier is every test without a tier marker (see "Test tiers" in
# AGENTS.md). Where a test lives says the rest:
#
# - tests/fast/ -> unmarked: the unit tier, at most 5 s each;
# - tests/slow/ -> ``slow``: sweeps, oracle, dot-product, gradient and trace
#   checks, anything that compiles many new shapes;
# - tests/integration/ -> ``integration``: subprocesses, other libraries'
#   pinned outputs, workflows, the built site.
#
# Doctests in src/functax are unit tests, except the examples listed in
# SLOW_DOCTESTS, which run over the budget on CI and are ``slow``. Every module
# in tests/slow and tests/integration carries its marker as ``pytestmark``;
# a test in tests/fast takes ``docs`` or ``slow`` where it needs one.
TIERS = ("slow", "integration")

# Doctests (by their pytest name, the dotted path of the documented object)
# measured over ~0.3 s on CI. Keep the list sorted.
SLOW_DOCTESTS: frozenset[str] = frozenset(
    {
        "functax._src.basis._divfree.curlfree_basis",
        "functax._src.basis._divfree.divfree_basis",
        "functax._src.basis._eof.eof_basis",
        "functax._src.basis._fourier.fourier_basis",
        "functax._src.basis._fourier.fourier_eigenvalues",
        "functax._src.basis._fourier.fourier_eigenvalues_1d",
        "functax._src.basis._gabor.gabor_frame",
        "functax._src.basis._gabor.gabor_frame_grid",
        "functax._src.basis._legendre.associated_legendre",
        "functax._src.basis._legendre.legendre_polynomials",
        "functax._src.basis._legendre.legendre_series",
        "functax._src.basis._mesh_laplacian.cotangent_laplacian_eigpairs",
        "functax._src.basis._needlets.needlet_basis",
        "functax._src.basis._needlets.needlet_window",
        "functax._src.basis._rbf.rbf_basis",
        "functax._src.basis._rbf.spherical_rbf_basis",
        "functax._src.basis._shell.shell_basis",
        "functax._src.basis._slepian_cap.SlepianCapBasis",
        "functax._src.basis._slepian_cap.SlepianCapBasis.centred_coordinates",
        "functax._src.basis._slepian_cap.SlepianCapBasis.evaluate",
        "functax._src.basis._slepian_cap.SlepianCapBasis.num_modes",
        "functax._src.basis._slepian_cap.SlepianCapBasis.rotate_to",
        "functax._src.basis._slepian_cap.slepian_cap_basis",
        "functax._src.basis._slepian_cap.slepian_cap_eigh_per_m",
        "functax._src.basis._slepian_cap.slepian_concentration_matrix",
        "functax._src.basis._slepian_region.SlepianBasis",
        "functax._src.basis._slepian_region.SlepianBasis.evaluate",
        "functax._src.basis._slepian_region.SlepianBasis.num_modes",
        "functax._src.basis._slepian_region.slepian_polar_gap_basis",
        "functax._src.basis._slepian_region.slepian_region_basis",
        "functax._src.basis._slepian_region.spherical_polygon_mask",
        "functax._src.basis._spherical_harmonics.real_spherical_harmonics",
        "functax._src.basis._vector_harmonics.vector_spherical_harmonics",
        "functax._src.diffops._fields.curl2d",
        "functax._src.diffops._fields.divergence",
        "functax._src.diffops._fields.laplacian",
        "functax._src.diffops._sphere.laplace_beltrami",
        "functax._src.diffops._sphere.surface_grad",
        "functax._src.diffops._sphere.surface_grad_enu",
        "functax._src.geometry._frames.ecef_to_lonlat",
        "functax._src.geometry._metric.pairwise_distance",
        "functax._src.geometry._sphere.chord_distance",
        "functax._src.geometry._sphere.lonlat_to_unit",
        "functax._src.geometry._sphere.spherical_polygon_area",
        "functax._src.geometry._types.Axis",
        "functax._src.geometry._types.RectilinearGrid",
        "functax._src.interp._aggregate.Binning",
        "functax._src.interp._aggregate.BinningPlan",
        "functax._src.interp._aggregate.TransposedStencil",
        "functax._src.interp._bases.BSplineBasis",
        "functax._src.interp._compose.compose",
        "functax._src.interp._conservative.Conservative",
        "functax._src.interp._covariance.BrownianBridge",
        "functax._src.interp._covariance.KernelCovariance",
        "functax._src.interp._curvilinear.locate_curvilinear",
        "functax._src.interp._fit.KernelSolve",
        "functax._src.interp._gaussian.GaussianPlan",
        "functax._src.interp._hermite.HermiteFit",
        "functax._src.interp._interpolant.Interpolant",
        "functax._src.interp._kernels.Kernel",
        "functax._src.interp._kernels.Wendland",
        "functax._src.interp._kriging.Kriging",
        "functax._src.interp._locate.index_positions",
        "functax._src.interp._neighbourhood.InverseDistance",
        "functax._src.interp._pieces.piecewise_akima_slopes",
        "functax._src.interp._pieces.piecewise_pchip_slopes",
        "functax._src.interp._pieces.piecewise_steffen_slopes",
        "functax._src.interp._plan.ComposedPlan",
        "functax._src.interp._plan.Plan.__add__",
        "functax._src.interp._plan.Plan.derivative",
        "functax._src.interp._plan.Plan.deserialize",
        "functax._src.interp._plan.WindowedPlan",
        "functax._src.interp._prefilter.BandedPrefilter",
        "functax._src.interp._rbf.RBF",
        "functax._src.interp._schemes.BSpline",
        "functax._src.interp._schemes.Linear",
        "functax._src.interp._schemes.Nearest",
        "functax._src.interp._schemes.Tensor",
        "functax._src.interp._series.Akima",
        "functax._src.interp._series.CubicSpline",
        "functax._src.interp._series.NonlinearPlan",
        "functax._src.interp._series.Pchip",
        "functax._src.interp._series.SeriesInterpolant",
        "functax._src.interp._spectral.Chebyshev",
        "functax._src.interp._spectral.ChebyshevInterpolant",
        "functax._src.interp._spectral.Fourier",
        "functax._src.interp._spectral.FourierReadout",
        "functax._src.interp._spectral.clenshaw",
        "functax._src.interp._stencil.Stencil.__matmul__",
        "functax._src.interp._triangulation.Delaunay",
        "functax._src.project._fill.fill_gaps",
        "functax._src.project._fill.mirror_laplacian",
        "functax._src.project._fill.periodic_laplacian",
        "functax._src.project._linear.galerkin",
        "functax._src.project._linear.least_squares",
        "functax._src.project._variational.Variational",
        "functax._src.project._variational.Variational.apply_adjoint",
        "functax._src.quad._cell_area.cell_area",
        "functax._src.quad._curve.polyline",
        "functax._src.transfer._transfer.Transfer",
        "functax._src.transform._chebyshev.ChebyshevTransform1D",
        "functax._src.transform._chebyshev.ChebyshevTransform1D.from_spectral",
        "functax._src.transform._chebyshev.ChebyshevTransform1D.to_spectral",
        "functax._src.transform._chebyshev.ChebyshevTransform2D",
        "functax._src.transform._chebyshev.ChebyshevTransform2D.from_spectral",
        "functax._src.transform._chebyshev.ChebyshevTransform2D.to_spectral",
        "functax._src.transform._nufft.nonuniform_irfft",
        "functax._src.transform._nufft.nonuniform_rfft",
        "functax._src.transform._sht.SphericalHarmonicTransform",
        "functax._src.transform._sht.SphericalHarmonicTransform.forward",
        "functax._src.transform._sht.SphericalHarmonicTransform.init",
        "functax._src.transform._sht.SphericalHarmonicTransform.inverse",
        "functax._src.transform._spherical_wavelet.SphericalWaveletTransform",
        "functax._src.transform._spherical_wavelet.SphericalWaveletTransform.forward",
        "functax._src.transform._spherical_wavelet.SphericalWaveletTransform.init",
        "functax._src.transform._spherical_wavelet.SphericalWaveletTransform.inverse",
        "functax.exceptions.ValidationError",
    }
)


def _tier(item) -> str | None:  # type: ignore[no-untyped-def]
    """The tier marker a collected test must carry, or None for the unit tier."""
    parts = item.path.parts
    if "tests" in parts:
        directory = parts[parts.index("tests") + 1]
        if directory in TIERS:
            return directory
        return None
    return "slow" if item.name in SLOW_DOCTESTS else None


def pytest_collection_modifyitems(config, items):  # type: ignore[no-untyped-def]
    """Mark the slow doctests, and reject a test that is out of its directory's tier."""
    import pytest

    for item in items:
        tier = _tier(item)
        if tier is None:
            continue
        if item.get_closest_marker(tier) is None and item.path.suffix == ".py":
            if "tests" not in item.path.parts:
                item.add_marker(getattr(pytest.mark, tier))
                continue
            msg = (
                f"{item.nodeid} is in tests/{tier} but is not marked {tier!r}; "
                f"add `pytestmark = pytest.mark.{tier}` to its module"
            )
            raise pytest.UsageError(msg)
