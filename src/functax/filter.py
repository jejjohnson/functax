"""Filters on grids: smoothing, FFT kernels, window statistics, edge-preserving,
a radial band-pass, and FIR and Butterworth design with zero-phase application.

Every filter takes the same edge and gap rules: a boundary mode with SciPy's
names (``"reflect"``, ``"mirror"``, ``"nearest"``, ``"wrap"``, ``"constant"``),
one per filtered axis, and a validity ``mask`` (NaN counts as invalid) that
turns the filter into a normalised convolution, y = k ⋆ (m ⊙ x) / (k ⋆ m).
Sizes and widths are in grid cells; the band-pass takes wavenumbers and the
filter designs fractions of the Nyquist rate. This module is part of the NumPy-only
base install: NumPy in gives NumPy out, and JAX is imported only when a JAX
array arrives, which then traces under ``jit``, ``vmap`` and ``grad``. The
filter plans (`GaussianFilter`, `BoxFilter`, `Correlation`, `FFTFilter` and
their `FilterPlan`) freeze a linear filter against a grid with a hand-written
adjoint; they need the ``functax[jax]`` extra and load when first used.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from functax._src.filter._band import band_pass
from functax._src.filter._bilateral import bilateral_filter
from functax._src.filter._boundary import BOUNDARIES
from functax._src.filter._design import (
    butterworth_sos,
    fir_filtfilt,
    fir_taps,
    sos_filtfilt,
)
from functax._src.filter._fft import fft_filter
from functax._src.filter._separable import (
    box_filter,
    box_kernel,
    correlate1d,
    gaussian_filter,
    gaussian_kernel,
    local_moments,
)
from functax._src.filter._window import (
    median_filter,
    percentile_filter,
    sliding_windows,
    window_map,
)


if TYPE_CHECKING:
    from functax._src.filter._plans import (
        BoxFilter,
        Correlation,
        FFTFilter,
        FilterPlan,
        FourierFilterPlan,
        GaussianFilter,
        SeparableFilterPlan,
    )

# The filter plans need the `functax[jax]` extra; they load when first used.
_LAZY: dict[str, str] = {
    "BoxFilter": "functax._src.filter._plans",
    "Correlation": "functax._src.filter._plans",
    "FFTFilter": "functax._src.filter._plans",
    "FilterPlan": "functax._src.filter._plans",
    "FourierFilterPlan": "functax._src.filter._plans",
    "GaussianFilter": "functax._src.filter._plans",
    "SeparableFilterPlan": "functax._src.filter._plans",
}

__all__ = [
    "BOUNDARIES",
    "BoxFilter",
    "Correlation",
    "FFTFilter",
    "FilterPlan",
    "FourierFilterPlan",
    "GaussianFilter",
    "SeparableFilterPlan",
    "band_pass",
    "bilateral_filter",
    "box_filter",
    "box_kernel",
    "butterworth_sos",
    "correlate1d",
    "fft_filter",
    "fir_filtfilt",
    "fir_taps",
    "gaussian_filter",
    "gaussian_kernel",
    "local_moments",
    "median_filter",
    "percentile_filter",
    "sliding_windows",
    "sos_filtfilt",
    "window_map",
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
