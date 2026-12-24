"""Wave packets: plane waves under a compact cosine-squared taper.

A wave packet a multiplies a plane wave of wavevector k_a by the taper
c(r) = cos²(πr/2) along each axis, which is exactly zero at the half width h_a
of the packet and past it. A Gabor atom is its counterpart under a Gaussian
envelope, which never reaches zero. Only Φ is returned: where the packets sit,
their wavelengths and their weights are the caller's.
"""

from __future__ import annotations

from functax._src._backend import require_jax


require_jax(__name__)

import einx
import jax.numpy as jnp
from jaxtyping import Array, Float


__all__ = [
    "raised_cosine",
    "wave_packets",
]


def raised_cosine(r: Float[Array, "*batch"]) -> Float[Array, "*batch"]:
    """The raised cosine c(r) = cos²(πr/2) for |r| < 1, and zero elsewhere.

    The Hann window on [−1, 1]. It has a continuous slope, integrates to 1, and
    its copies one half width apart sum to 1.

    Args:
        r: Scaled signed distances, any shape.

    Returns:
        c(r), with the shape of ``r``; zero for |r| ≥ 1.

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.basis.local import raised_cosine
        >>> values = raised_cosine(jnp.array([0.0, -0.5, 1.0, 1.5]))
        >>> bool(jnp.allclose(values, jnp.array([1.0, 0.5, 0.0, 0.0])))
        True
        >>> # copies one half width apart sum to 1
        >>> r = jnp.linspace(0.0, 1.0, 5)
        >>> bool(jnp.allclose(raised_cosine(r) + raised_cosine(r - 1.0), 1.0))
        True
    """
    inside = jnp.abs(r) < 1.0
    # c(r) = cos²(πr/2)
    taper = jnp.cos(0.5 * jnp.pi * r) ** 2
    return jnp.where(inside, taper, 0.0)


def wave_packets(
    x: Float[Array, "obs dim"],
    centers: Float[Array, "feature dim"],
    half_widths: Float[Array, " feature"],
    wavevectors: Float[Array, "feature dim"],
    *,
    phases: Float[Array, " feature"] | None = None,
) -> Float[Array, "obs feature"]:
    """A bank of wave packets, plane waves under a compact taper.

    φ_a(x) = cos(k_a · (x − c_a) − ϑ_a) ∏_d c((x_d − c_ad)/h_a), for the
    packets a = 1, …, M, with the taper c(r) of `raised_cosine`. A phase
    ϑ_a = π/2 gives the sine packet, so each centre and wavevector takes two
    columns to hold a wave of any phase.

    Args:
        x: The N evaluation points x ∈ ℝ^D.
        centers: c_a, the centre of each packet.
        half_widths: h_a, the distance along each axis at which the packet
            reaches zero.
        wavevectors: k_a, of length 2π over the wavelength, pointing across
            the crests.
        phases: ϑ_a, the phase of each packet (rad); None is zero, the cosine
            packets.

    Returns:
        Φ ∈ ℝ^{N×M}, each packet at each point.

    References:
        Le Guillou, F., Chapron, B. and Rio, M.-H. (2025). VarDyn: dynamical
        joint reconstructions of sea surface height and temperature. Journal
        of Advances in Modeling Earth Systems, 17(4).

    Examples:
        >>> import jax.numpy as jnp
        >>> from functax.basis.local import wave_packets
        >>> x = jnp.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
        >>> along_x = jnp.array([[jnp.pi, 0.0]])
        >>> packet = wave_packets(x, jnp.zeros((1, 2)), jnp.array([2.0]), along_x)
        >>> # 1 at the centre, ½ halfway out along a crest, 0 at the half width
        >>> bool(jnp.allclose(packet[:, 0], jnp.array([1.0, 0.5, 0.0])))
        True

        The sine packet is zero at its centre:

        >>> sine = wave_packets(
        ...     x,
        ...     jnp.zeros((1, 2)),
        ...     jnp.array([2.0]),
        ...     along_x,
        ...     phases=jnp.array([jnp.pi / 2]),
        ... )
        >>> bool(jnp.allclose(sine[0], 0.0, atol=1e-6))
        True
    """
    # x − c_a
    difference = einx.subtract("obs dim, feature dim -> obs feature dim", x, centers)
    # (x_d − c_ad)/h_a
    scaled = einx.divide(
        "obs feature dim, feature -> obs feature dim", difference, half_widths
    )
    # ∏_d c((x_d − c_ad)/h_a)
    envelope = einx.prod("obs feature [dim]", raised_cosine(scaled))
    # k_a · (x − c_a)
    phase = einx.dot(
        "obs feature dim, feature dim -> obs feature", difference, wavevectors
    )
    if phases is not None:
        # k_a · (x − c_a) − ϑ_a
        phase = einx.subtract("obs feature, feature", phase, phases)
    # φ_a = cos(k_a · (x − c_a) − ϑ_a) ∏_d c((x_d − c_ad)/h_a)
    return envelope * jnp.cos(phase)
