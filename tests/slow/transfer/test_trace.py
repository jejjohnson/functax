"""trace_plan (#213), the slow tier: the flux of a Gaussian plume column through
a transect at 0° and 30° to the grid (design page §5), and its gradient.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from functax.geometry import Axis, RectilinearGrid
from functax.quad import polyline
from functax.transfer import trace_plan


pytestmark = pytest.mark.slow


# Q = 1,000 kg h⁻¹ in kg s⁻¹, U = 3 m s⁻¹, σ_y(x) = 0.22 x^0.9 m, 20 m pixels
_EMISSION = 1000.0 / 3600.0
_WIND = 3.0
_PIXEL = 20.0


def _plume(angle: float) -> tuple[RectilinearGrid, jax.Array]:
    """The column ΔΩ (kg m⁻²) of a steady Gaussian plume, wind at ``angle``."""
    xs = jnp.arange(-1000.0, 4000.0, _PIXEL) + _PIXEL / 2
    ys = jnp.arange(-1500.0, 1500.0, _PIXEL) + _PIXEL / 2
    x, y = jnp.meshgrid(xs, ys, indexing="ij")
    along = x * np.cos(angle) + y * np.sin(angle)
    cross = -x * np.sin(angle) + y * np.cos(angle)
    sigma = 0.22 * jnp.clip(along, 1e-6, None) ** 0.9
    column = jnp.where(
        along > 0,
        _EMISSION
        / (np.sqrt(2.0 * np.pi) * _WIND * sigma)
        * jnp.exp(-(cross**2) / (2.0 * sigma**2)),
        0.0,
    )
    return RectilinearGrid([Axis(xs), Axis(ys)]), column.ravel()


def _transect(angle: float, distance: float):
    """400 midpoint nodes across the wind, normals along it."""
    direction = jnp.array([np.cos(angle), np.sin(angle)])
    across = jnp.array([np.sin(angle), -np.cos(angle)])
    centre = distance * direction
    # travel along (sin θ, −cos θ), so the left normal is the wind direction
    ends = jnp.stack([centre - 800.0 * across, centre + 800.0 * across])
    return polyline(ends, 400), direction


@pytest.mark.parametrize("degrees", [0.0, 30.0])
@pytest.mark.parametrize("distance", [200.0, 500.0])
def test_the_transect_flux_equals_the_emission_rate(
    degrees: float, distance: float
) -> None:
    angle = np.deg2rad(degrees)
    grid, column = _plume(angle)
    curve, direction = _transect(angle, distance)
    plan = trace_plan(grid, curve)
    # Φ = ∑_q Δs_q ΔΩ_q (u · n_q)
    normal_wind = _WIND * (curve.normals @ direction)
    flux = curve.weights @ (plan(column) * normal_wind)
    assert abs(float(flux) / _EMISSION - 1.0) < 1e-3


def test_the_flux_gradient_is_the_trace_adjoint() -> None:
    grid, column = _plume(np.deg2rad(30.0))
    curve, direction = _transect(np.deg2rad(30.0), 500.0)
    plan = trace_plan(grid, curve)
    normal_wind = _WIND * (curve.normals @ direction)

    def flux(field: jax.Array) -> jax.Array:
        return curve.weights @ (plan(field) * normal_wind)

    gradient = jax.grad(flux)(column)
    np.testing.assert_allclose(
        gradient, plan.adjoint(curve.weights * normal_wind), rtol=1e-12, atol=1e-18
    )
