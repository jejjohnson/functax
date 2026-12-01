"""Filters on grids: smoothing, FFT kernels, window statistics, edge-preserving.

Every filter takes the same edge and gap rules: a boundary mode with SciPy's
names (``"reflect"``, ``"mirror"``, ``"nearest"``, ``"wrap"``, ``"constant"``),
one per filtered axis, and a validity ``mask`` (NaN counts as invalid) that
turns the filter into a normalised convolution, y = k ⋆ (m ⊙ x) / (k ⋆ m).
Sizes and widths are in grid cells. This module is part of the NumPy-only
base install: NumPy in gives NumPy out, and JAX is imported only when a JAX
array arrives, which then traces under ``jit``, ``vmap`` and ``grad``.
"""

from __future__ import annotations

from functax._src.filter._bilateral import bilateral_filter
from functax._src.filter._boundary import BOUNDARIES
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


__all__ = [
    "BOUNDARIES",
    "bilateral_filter",
    "box_filter",
    "box_kernel",
    "correlate1d",
    "fft_filter",
    "gaussian_filter",
    "gaussian_kernel",
    "local_moments",
    "median_filter",
    "percentile_filter",
    "sliding_windows",
    "window_map",
]
