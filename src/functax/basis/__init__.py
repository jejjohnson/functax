"""Bases φⱼ(x; θ) for the expansion f̂(x) = ∑ⱼ cⱼ φⱼ(x; θ), one submodule per family.

The submodules are the public homes; this package re-exports none of their
names: ``features`` (Fourier features at given frequencies, seasonal and
windowed features), ``fourier`` (box Laplacian eigenfunctions), ``local``
(radial bumps, Gabor frames, wavelets), ``vector``
(divergence-free and curl-free atoms), ``polynomial`` (Legendre), ``sphere``
(scalar and vector harmonics, needlets, shell bases), ``slepian`` (caps, polar
gaps, regions) and ``eigen`` (EOFs, graph and mesh Laplacians). In the
expansion, cⱼ are the coefficients of the basis functions φⱼ, j = 1, …, M, and
θ their parameters, which may be learned: centres, widths and frequencies are
ordinary arrays. The submodules need the ``functax[jax]`` extra, except
`functax.basis.eigen.eof_basis`, which runs on NumPy alone; they are imported
when first used, so ``import functax.basis`` works without JAX.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from functax.basis import (
        eigen,
        features,
        fourier,
        local,
        polynomial,
        slepian,
        sphere,
        vector,
    )


__all__ = [
    "eigen",
    "features",
    "fourier",
    "local",
    "polynomial",
    "slepian",
    "sphere",
    "vector",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        module = importlib.import_module(f"{__name__}.{name}")
        # Cache it, so later accesses skip __getattr__.
        globals()[name] = module
        return module
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
