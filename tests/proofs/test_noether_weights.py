"""Proofs about interpolation weights at any offset t in a cell, and monotone series.

The slopes are those of 3 knots at any positions; the plans read 4 knots.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import noether

from functax._src.interp._monotone import pchip_slopes, steffen_slopes
from functax.geometry import Axis, Points
from functax.interp import (
    BSplineBasis,
    CubicBasis,
    LinearBasis,
    Pchip,
    Steffen,
    bspline,
)

from ._scalars import claim


OFFSET = {"t": (0.0, 1.0)}

#: x₀ < x₁ < x₂
KNOTS = (lambda x0, x1: noether.lt(x0, x1), lambda x1, x2: noether.lt(x1, x2))
RISING = (lambda y0, y1: noether.lt(y0, y1), lambda y1, y2: noether.lt(y1, y2))
PEAK = (lambda y0, y1: noether.lt(y0, y1), lambda y1, y2: noether.lt(y2, y1))

#: 4 knots, read half way in the middle cell, which is 2 wide
AXIS = Axis(jnp.array([0.0, 1.0, 3.0, 4.0]))
MIDDLE = Points(jnp.array([[2.0]]))
STEFFEN = Steffen().plan(AXIS, MIDDLE)
PCHIP = Pchip().plan(AXIS, MIDDLE)


def _moment(basis: Any, t: Any, power: int) -> Any:
    """∑ₛ wₛ (rₛ − t)ᵖ over the taps rₛ of a target at offset t."""
    taps, weights = basis.stencil(t[None])
    return jnp.sum(weights[0] * (taps[0] - t) ** power)


@claim("t")
def linear_weights_read_a_line(t: Any) -> Any:
    """Linear interpolation reads a straight line where it is."""
    return _moment(LinearBasis(), t, 1)


@claim("t")
def cubic_weights_sum_to_one(t: Any) -> Any:
    """Keys' cubic convolution keeps a constant."""
    return _moment(CubicBasis(), t, 0) - 1.0


@claim("t")
def cubic_weights_read_a_line(t: Any) -> Any:
    """It reads a straight line."""
    return _moment(CubicBasis(), t, 1)


@claim("t")
def cubic_weights_read_a_parabola(t: Any) -> Any:
    """And with a = −½ a parabola."""
    return _moment(CubicBasis(), t, 2)


@claim("t", within=OFFSET, false=True)
def sharper_cubic_reads_a_parabola(t: Any) -> Any:
    """With a = −¾, as in OpenCV and PyTorch, it does not."""
    return _moment(CubicBasis(a=-0.75), t, 2)


@claim("x", within={"x": (-0.5, 0.5)}, given=(lambda x: noether.lt(x, 0.5),))
def quadratic_splines_sum_to_one(x: Any) -> Any:
    """The shifts of the quadratic B-spline sum to one, around the nearest node."""
    return sum(bspline(x - shift, 2) for shift in (-1.0, 0.0, 1.0)) - 1.0


@claim("t", within=OFFSET, given=(lambda t: noether.lt(t, 1.0),))
def cubic_spline_weights_sum_to_one(t: Any) -> Any:
    """So do the cubic B-spline's, anywhere in the cell."""
    return _moment(BSplineBasis(3), t, 0) - 1.0


@claim("t", within=OFFSET, given=(lambda t: noether.lt(t, 1.0),))
def cubic_spline_weights_read_a_line(t: Any) -> Any:
    """The samples of a line are their own coefficients."""
    return _moment(BSplineBasis(3), t, 1)


@claim("sample", positive=("sample",), false=True)
def cubic_spline_reads_its_samples(sample: Any) -> Any:
    """On a node it weighs the node's own sample by ⅔: hence the prefilter."""
    return bspline(jnp.zeros(()), 3) * sample - sample


@claim(shapes={"x": (3,), "y": (3,)}, given=KNOTS, never_positive=True)
def steffen_slope_is_at_most_twice_the_left_secant(x: Any, y: Any) -> Any:
    """|d₁| ≤ 2 |s₀|, one of the bounds that keep the cubic monotone."""
    secant = (y[1] - y[0]) / (x[1] - x[0])
    return jnp.abs(steffen_slopes(x, y)[1]) - 2.0 * jnp.abs(secant)


@claim(
    shapes={"x": (3,), "y": (3,)},
    given=(*KNOTS, *PEAK),
)
def steffen_is_flat_at_a_peak(x: Any, y: Any) -> Any:
    """Where the samples turn, the slope is 0 and the peak stays at its knot."""
    return steffen_slopes(x, y)[1]


@claim(
    shapes={"x": (3,), "y": (3,)},
    given=(*KNOTS, *PEAK),
)
def pchip_is_flat_at_a_peak(x: Any, y: Any) -> Any:
    """The same for PCHIP."""
    return pchip_slopes(x, y)[1]


@claim(
    shapes={"x": (3,), "y": (3,)},
    given=(*KNOTS, *RISING),
    never_positive=True,
)
def pchip_slope_is_at_most_three_times_the_left_secant(x: Any, y: Any) -> Any:
    """d₁ ≤ 3 s₀ on rising samples, the bound of Fritsch and Carlson."""
    return pchip_slopes(x, y)[1] - 3.0 * (y[1] - y[0]) / (x[1] - x[0])


@claim(
    shapes={"x": (3,), "a": (), "b": ()},
    given=(*KNOTS, lambda b: noether.gt(b, 0.0)),
)
def pchip_keeps_a_line(x: Any, a: Any, b: Any) -> Any:
    """On samples of a rising line the slope is the line's."""
    return pchip_slopes(x, a + b * x)[1] - b


@claim("c", positive=("c",), false=True)
def pchip_keeps_a_parabola(c: Any) -> Any:
    """On a parabola it is not the derivative: monotone costs accuracy."""
    x = jnp.array([1.0, 2.0, 3.0])
    return pchip_slopes(x, c * x**2)[1] - 4.0 * c


@claim(
    shapes={"y": (4,)},
    given=(*RISING, lambda y2, y3: noether.lt(y2, y3)),
    never_positive=True,
)
def steffen_never_overshoots(y: Any) -> Any:
    """Half way along the middle cell, on 4 rising samples, Steffen stays below y₂."""
    return STEFFEN(y)[0] - y[2]


@claim(
    shapes={"y": (4,)},
    given=(*RISING, lambda y2, y3: noether.lt(y2, y3)),
    never_positive=True,
)
def pchip_never_overshoots(y: Any) -> Any:
    """So does PCHIP, half way along the same cell."""
    return PCHIP(y)[0] - y[2]
