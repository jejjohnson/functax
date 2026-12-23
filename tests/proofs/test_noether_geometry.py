"""Proofs about rasters, frames on the sphere and the P1 elements of a triangle.

They hold for any transform, point and angle in radians, one point at a time.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import noether

from functax.geometry import (
    cartesian_to_tangent,
    enu_basis,
    from_pixel,
    lonlat_to_ecef,
    lonlat_to_unit,
    p1_matrices,
    rotation_to_pole,
    slice_transform,
    tangent_to_cartesian,
    to_pixel,
)

from ._scalars import claim


@claim(shapes={"transform": (6,), "xy": (2,), "u": (2,)})
def pixels_go_back_to_coordinates(transform: Any, xy: Any, u: Any) -> Any:
    """`from_pixel` undoes `to_pixel` for any transform that has an inverse."""
    return u @ (from_pixel(transform, to_pixel(transform, xy)) - xy)


@claim("row", "col", "step", shapes={"transform": (6,), "start": (2,), "u": (2,)})
def corners_of_a_slice_stay_in_place(
    row: Any, col: Any, step: Any, transform: Any, start: Any, u: Any
) -> Any:
    """The corner of pixel (r, c) of a slice is that of its first full pixel."""
    sliced = slice_transform(transform, start[0], start[1], step, step)
    corner = jnp.stack([row, col])
    here = from_pixel(sliced, corner - 0.5)
    return u @ (here - from_pixel(transform, start + step * corner - 0.5))


@claim("step", positive=("step",), false=True)
def centres_of_a_slice_stay_in_place(step: Any) -> Any:
    """The centres move: a pixel of the slice covers ``step`` pixels."""
    transform = jnp.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    sliced = slice_transform(transform, 0.0, 0.0, 1.0 + step, 1.0 + step)
    return (from_pixel(sliced, jnp.zeros(2)) - from_pixel(transform, jnp.zeros(2)))[0]


@claim(shapes={"lonlat": (2,)})
def unit_vectors_have_length_one(lonlat: Any) -> Any:
    """‖n(λ, φ)‖ = 1."""
    return jnp.sum(lonlat_to_unit(lonlat) ** 2) - 1.0


@claim(shapes={"lonlat": (2,), "u": (3,), "v": (3,)})
def east_north_up_are_orthonormal(lonlat: Any, u: Any, v: Any) -> Any:
    """Q Qᵀ = I for the rows east, north and up."""
    frame = enu_basis(lonlat[None], unit="radians")[0]
    return (u @ frame) @ (v @ frame) - u @ v


@claim(shapes={"lonlat": (2,), "wind": (2,), "u": (2,)})
def wind_goes_to_cartesian_and_back(lonlat: Any, wind: Any, u: Any) -> Any:
    """The east and north components survive the round trip."""
    vector = tangent_to_cartesian(lonlat[None], wind[None], unit="radians")
    back = cartesian_to_tangent(lonlat[None], vector, unit="radians")[0]
    return u @ (back - wind)


@claim(shapes={"lonlat": (2,), "wind": (2,)})
def wind_stays_on_the_sphere(lonlat: Any, wind: Any) -> Any:
    """A tangent vector has no part along the local up."""
    vector = tangent_to_cartesian(lonlat[None], wind[None], unit="radians")[0]
    return vector @ lonlat_to_unit(lonlat)


@claim("lat", false=True)
def tangent_components_give_any_vector_back(lat: Any) -> Any:
    """The round trip the other way loses the vertical part."""
    place = jnp.stack([0.0 * lat, lat])[None]
    vector = jnp.array([[0.0, 0.0, 1.0]])
    wind = cartesian_to_tangent(place, vector, unit="radians")
    return (tangent_to_cartesian(place, wind, unit="radians") - vector)[0, 2]


@claim(shapes={"centre": (2,), "u": (3,)})
def rotation_takes_the_centre_to_the_pole(centre: Any, u: Any) -> Any:
    """Q n(centre) = (0, 0, 1)."""
    turned = rotation_to_pole(centre, unit="radians") @ lonlat_to_unit(centre)
    return u @ turned - u[2]


@claim("radius", "height", shapes={"lonlat": (2,)}, positive=("radius", "height"))
def height_is_the_distance_to_the_centre(radius: Any, height: Any, lonlat: Any) -> Any:
    """On a sphere ‖x‖ = R + h."""
    place = lonlat_to_ecef(
        lonlat[None], height[None], semi_major=radius, unit="radians"
    )[0]
    return jnp.sum(place**2) - (radius + height) ** 2


@claim(
    "axis",
    "flattening",
    shapes={"lonlat": (2,)},
    positive=("axis", "flattening"),
    given=(lambda flattening: noether.lt(flattening, 1.0),),
)
def sea_level_is_the_ellipsoid(axis: Any, flattening: Any, lonlat: Any) -> Any:
    """At height 0, x² + y² + (z / (1 − f))² = a²."""
    place = lonlat_to_ecef(
        lonlat[None], semi_major=axis, flattening=flattening, unit="radians"
    )[0]
    stretched = place[2] / (1.0 - flattening)
    return place[0] ** 2 + place[1] ** 2 + stretched**2 - axis**2


TRIANGLE = jnp.array([[0, 1, 2]])


def _stiffness(corners: Any) -> tuple[Any, Any]:
    """The nodal masses and the 3 × 3 stiffness of one triangle."""
    mass, _, _, values = p1_matrices(corners, TRIANGLE)
    return mass, values.reshape(3, 3)


@claim(shapes={"corners": (3, 2), "u": (3,)})
def stiffness_ignores_a_constant(corners: Any, u: Any) -> Any:
    """The rows of a triangle's stiffness sum to 0: a constant has no gradient."""
    return jnp.sum(u @ _stiffness(corners)[1])


@claim(shapes={"corners": (3, 2), "slope": (2,)})
def stiffness_is_the_energy_of_a_slope(corners: Any, slope: Any) -> Any:
    """fᵀ K f = |T| ‖g‖² for f = g · x, with |T| the sum of the masses."""
    mass, stiffness = _stiffness(corners)
    field = corners @ slope
    return field @ stiffness @ field - jnp.sum(mass) * jnp.sum(slope**2)
