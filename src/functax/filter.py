"""Filters on grids: separable smoothing and full kernels through the FFT.

Every filter takes the same edge and gap rules: a boundary mode with SciPy's
names (``"reflect"``, ``"mirror"``, ``"nearest"``, ``"wrap"``, ``"constant"``),
one per filtered axis, and a validity ``mask`` (NaN counts as invalid) that
turns the filter into a normalised convolution, y = k ⋆ (m ⊙ x) / (k ⋆ m).
Sizes and widths are in grid cells. This module is part of the NumPy-only
base install: NumPy in gives NumPy out, and JAX is imported only when a JAX
array arrives, which then traces under ``jit``, ``vmap`` and ``grad``.
"""

from __future__ import annotations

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


__all__ = [
    "BOUNDARIES",
    "box_filter",
    "box_kernel",
    "correlate1d",
    "fft_filter",
    "gaussian_filter",
    "gaussian_kernel",
    "local_moments",
]
