"""Transforms between bases: wavelet, spherical-harmonic, NUFFT and Chebyshev.

The continuous wavelet transforms (`cwt`, `icwt`, `Mother`, `wavelet_scales`,
`cone_of_influence`, and the 2-D `cwt_2d` and its companions) are part of
the NumPy-only base install: NumPy in gives NumPy out, and JAX is imported
only when a JAX array arrives. The other transforms need the ``functax[jax]``
extra; they are imported when first used, so ``import functax.transform``
works without JAX.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from functax._src.transform._wavelet import (
    Mother,
    cone_of_influence,
    cwt,
    icwt,
    wavelet_scales,
)
from functax._src.transform._wavelet_2d import (
    cone_of_influence_2d,
    cwt_2d,
    scale_to_wavenumber,
    wavelet_cross_spectrum_2d,
    wavenumber_to_scale,
)


if TYPE_CHECKING:
    from functax._src.transform._chebyshev import (
        ChebyshevTransform1D,
        ChebyshevTransform2D,
    )
    from functax._src.transform._nufft import nonuniform_irfft, nonuniform_rfft
    from functax._src.transform._sht import SphericalHarmonicTransform
    from functax._src.transform._spherical_wavelet import SphericalWaveletTransform

# The names that need the `functax[jax]` extra, and the module that holds each.
_LAZY: dict[str, str] = {
    "ChebyshevTransform1D": "functax._src.transform._chebyshev",
    "ChebyshevTransform2D": "functax._src.transform._chebyshev",
    "SphericalHarmonicTransform": "functax._src.transform._sht",
    "SphericalWaveletTransform": "functax._src.transform._spherical_wavelet",
    "nonuniform_irfft": "functax._src.transform._nufft",
    "nonuniform_rfft": "functax._src.transform._nufft",
}

__all__ = [
    "ChebyshevTransform1D",
    "ChebyshevTransform2D",
    "Mother",
    "SphericalHarmonicTransform",
    "SphericalWaveletTransform",
    "cone_of_influence",
    "cone_of_influence_2d",
    "cwt",
    "cwt_2d",
    "icwt",
    "nonuniform_irfft",
    "nonuniform_rfft",
    "scale_to_wavenumber",
    "wavelet_cross_spectrum_2d",
    "wavelet_scales",
    "wavenumber_to_scale",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name])
        value = getattr(module, name)
        # Cache it, so later accesses skip __getattr__.
        globals()[name] = value
        return value
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
