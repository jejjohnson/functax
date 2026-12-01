"""The edge and gap rules every filter of `functax.filter` shares.

A filter reads the field beyond the grid through a boundary mode with SciPy's
name and meaning (``scipy.ndimage``), and skips invalid cells (a false mask or
a NaN) by normalised convolution,

    y = k ⋆ (m ⊙ x) / (k ⋆ m),

with k the filter, m the validity as 0 or 1 and x set to 0 where it is
invalid. The helpers run on the array namespace of their input, so NumPy in
gives NumPy out without importing JAX.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from types import ModuleType
from typing import Any

import numpy as np

from functax._src._backend import is_tracer, namespace
from functax.exceptions import ValidationError


__all__ = [
    "BOUNDARIES",
    "as_float_array",
    "check_boundary",
    "normalise_axes",
    "normalised",
    "pad_axis",
    "per_axis",
    "window_slice",
]


BOUNDARIES: tuple[str, ...] = ("reflect", "mirror", "nearest", "wrap", "constant")
"""How a filter extends the field beyond the grid, by SciPy's names (see `pad_axis`)."""

# SciPy's name for an extension and NumPy's name for the same padding
_PAD_MODE = {
    "reflect": "symmetric",
    "mirror": "reflect",
    "nearest": "edge",
    "wrap": "wrap",
    "constant": "constant",
}


def as_float_array(x: Any, name: str = "x") -> tuple[ModuleType, Any]:
    """The namespace of ``x`` and ``x`` as an array of it, which must be floating.

    Args:
        x: The field to filter, NumPy or JAX (lists count as NumPy).
        name: The argument name used in the message.

    Returns:
        ``(xp, x)`` with ``xp`` the namespace (``numpy`` or ``jax.numpy``).

    Raises:
        ValidationError: If ``x`` is not a floating array.
    """
    xp = namespace(x)
    x = xp.asarray(x)
    if not np.issubdtype(x.dtype, np.floating):
        msg = f"{name!r} must be a floating array, got dtype {x.dtype}"
        raise ValidationError(msg)
    return xp, x


def normalise_axes(ndim: int, axes: int | Sequence[int] | None) -> tuple[int, ...]:
    """The filtered axes as non-negative indices; ``None`` means every axis.

    Raises:
        ValidationError: If an axis is out of range or repeated.
    """
    if axes is None:
        return tuple(range(ndim))
    raw = (axes,) if isinstance(axes, int) else tuple(axes)
    out = []
    for axis in raw:
        if not -ndim <= axis < ndim:
            msg = f"'axes' must index the {ndim} axes of 'x', got {raw}"
            raise ValidationError(msg)
        out.append(axis % ndim)
    if len(set(out)) != len(out):
        msg = f"'axes' must not repeat an axis, got {raw}"
        raise ValidationError(msg)
    return tuple(out)


def per_axis(value: Any, count: int, name: str) -> tuple[Any, ...]:
    """One ``value`` per filtered axis: a scalar is repeated, a sequence is checked.

    Raises:
        ValidationError: If a sequence does not have one entry per filtered axis.
    """
    if isinstance(value, str) or not isinstance(value, Sequence):
        return (value,) * count
    values = tuple(value)
    if len(values) != count:
        msg = (
            f"{name!r} must be one value or one per filtered axis ({count}), "
            f"got {len(values)}"
        )
        raise ValidationError(msg)
    return values


def check_boundary(boundary: str) -> str:
    """``boundary`` itself, after checking it is one of `BOUNDARIES`.

    Raises:
        ValidationError: If the name is not a boundary mode.
    """
    if boundary not in _PAD_MODE:
        msg = f"'boundary' must be one of {BOUNDARIES}, got {boundary!r}"
        raise ValidationError(msg)
    return boundary


def pad_axis(
    xp: ModuleType,
    x: Any,
    axis: int,
    before: int,
    after: int,
    boundary: str,
    cval: float = 0.0,
) -> Any:
    """``x`` extended by ``before`` and ``after`` cells along ``axis``.

    The extension of ``a b c d`` to the left, by mode:

    | boundary     | extension             | NumPy pad mode |
    |--------------|-----------------------|----------------|
    | ``reflect``  | ``d c b a | a b c d`` | ``symmetric``  |
    | ``mirror``   | ``d c b | a b c d``   | ``reflect``    |
    | ``nearest``  | ``a a a a | a b c d`` | ``edge``       |
    | ``wrap``     | ``a b c d | a b c d`` | ``wrap``       |
    | ``constant`` | ``k k k k | a b c d`` | ``constant``   |

    A pad wider than the axis repeats the rule, as SciPy does.

    Args:
        xp: The namespace of ``x``.
        x: The array to extend.
        axis: The axis to extend, non-negative.
        before: Cells added before index 0.
        after: Cells added after the last index.
        boundary: One of `BOUNDARIES`.
        cval: The fill value k of ``"constant"``.

    Returns:
        The extended array, longer by ``before + after`` along ``axis``.
    """
    if before == 0 and after == 0:
        return x
    widths = [(0, 0)] * x.ndim
    widths[axis] = (before, after)
    mode = _PAD_MODE[boundary]
    if mode == "constant":
        return xp.pad(x, widths, mode="constant", constant_values=cval)
    return xp.pad(x, widths, mode=mode)


def window_slice(ndim: int, axis: int, start: int, length: int) -> tuple[slice, ...]:
    """The index of ``length`` cells from ``start`` along ``axis``, all of the rest."""
    index = [slice(None)] * ndim
    index[axis] = slice(start, start + length)
    return tuple(index)


def normalised(
    xp: ModuleType,
    x: Any,
    mask: Any,
    apply: Callable[[Any, float], Any],
    *,
    cval: float,
    min_weight: float,
) -> Any:
    """A linear filter that skips invalid cells by normalised convolution.

    With m the validity (``mask`` and not NaN) as 0 or 1 and x̃ = x where valid
    and 0 elsewhere,

        y = k ⋆ x̃ / (k ⋆ m),   NaN where k ⋆ m < min_weight.

    Beyond the grid a ``"constant"`` boundary counts as valid cells of value
    ``cval``, so an all-valid field gives the plain filter. With a mask every
    cell takes the ratio, which assumes non-negative weights. Without a mask
    only the cells whose window holds a NaN take it and the rest keep the
    plain filter, eagerly and under ``jit`` alike, so a kernel whose weights
    do not sum to 1 (a difference) stays exact away from the NaN.

    Args:
        xp: The namespace of ``x``.
        x: The field.
        mask: True where ``x`` is valid, or ``None``.
        apply: The linear filter, ``apply(field, fill)``, with ``fill`` the
            value beyond the grid for a ``"constant"`` boundary.
        cval: The fill value of the field for ``"constant"``.
        min_weight: The smallest k ⋆ m that gives a value; below it, NaN.

    Returns:
        The filtered field, in the dtype of ``x``.

    Raises:
        ValidationError: If ``mask`` does not have the shape of ``x``.
    """
    plain = None
    if mask is None:
        plain = apply(x, cval)
        if not is_tracer(x) and not bool(xp.any(xp.isnan(x))):
            return plain
    valid = ~xp.isnan(x)
    if mask is not None:
        mask = xp.asarray(mask)
        if mask.shape != x.shape:
            msg = f"'mask' must have the shape of 'x' {x.shape}, got {mask.shape}"
            raise ValidationError(msg)
        valid = valid & mask.astype(bool)
    weight = valid.astype(x.dtype)
    filled = xp.where(valid, x, xp.zeros_like(x))
    # numerator k ⋆ x̃ and denominator k ⋆ m, through one and the same filter
    numerator = apply(filled, cval)
    denominator = apply(weight, 1.0)
    enough = denominator >= min_weight
    # a safe denominator keeps 0/0 out of the unused branch and its gradient
    safe = xp.where(enough, denominator, xp.ones_like(denominator))
    nan = xp.full_like(numerator, np.nan)
    gap_filled = xp.where(enough, numerator / safe, nan)
    if plain is None:
        return gap_filled
    # without a mask only the cells whose window holds a NaN take the gap rule,
    # so kernels whose weights do not sum to 1 (differences) stay exact
    return xp.where(xp.isnan(plain), gap_filled, plain)
