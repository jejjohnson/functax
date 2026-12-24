"""Projection: fits from data to coefficients, c = 𝒮(y).

Least squares onto any basis, Galerkin projection with quadrature weights,
the matrix-free variational fit with a pluggable roughness operator, and the
Laplace and biharmonic gap fills. `fill_gaps_direct` runs on SciPy (the
``functax[scipy]`` extra) and imports without JAX; the other names need the
``functax[jax]`` extra and are imported when first used.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from functax._src.project._fill_direct import fill_gaps_direct


if TYPE_CHECKING:
    from functax._src.project._fill import fill_gaps
    from functax._src.project._linear import galerkin, least_squares
    from functax._src.project._variational import Variational

# The names that need the `functax[jax]` extra, and the module that holds each.
_LAZY: dict[str, str] = {
    "Variational": "functax._src.project._variational",
    "fill_gaps": "functax._src.project._fill",
    "galerkin": "functax._src.project._linear",
    "least_squares": "functax._src.project._linear",
}

__all__ = [
    "Variational",
    "fill_gaps",
    "fill_gaps_direct",
    "galerkin",
    "least_squares",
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
