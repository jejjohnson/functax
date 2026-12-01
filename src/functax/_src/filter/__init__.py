"""Private implementation of `functax.filter`.

This package's ``__init__`` imports nothing, so every filter module under it
imports without JAX and runs on NumPy alone until a JAX array arrives.
"""

from __future__ import annotations
