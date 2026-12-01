"""Eigenbases of data and discrete operators: EOFs, graph and mesh Laplacians.

`eof_basis` runs on NumPy or JAX and imports without JAX; the two Laplacian
eigenbases need the ``functax[jax]`` extra and are imported when first used.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from functax._src.basis._eof import eof_basis


if TYPE_CHECKING:
    from functax._src.basis._graph_laplacian import graph_laplacian_eigpairs
    from functax._src.basis._mesh_laplacian import cotangent_laplacian_eigpairs

# The names that need the `functax[jax]` extra, and the module that holds each.
_LAZY: dict[str, str] = {
    "cotangent_laplacian_eigpairs": "functax._src.basis._mesh_laplacian",
    "graph_laplacian_eigpairs": "functax._src.basis._graph_laplacian",
}

__all__ = [
    "cotangent_laplacian_eigpairs",
    "eof_basis",
    "graph_laplacian_eigpairs",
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
