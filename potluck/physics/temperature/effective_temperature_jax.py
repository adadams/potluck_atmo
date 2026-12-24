from jax import Array
from jax import numpy as jnp
from jaxtyping import Float

from potluck.common.constants_and_conversions import STEFAN_BOLTZMANN_CONSTANT_IN_CGS


def calculate_effective_temperature(
    emitted_fluxes: Float[Array, " wavelength"],
    wavelength_differences: Float[Array, " wavelength-1"],
) -> Float[Array, ""]:
    """
    (bolometric flux / sigma_SB)^(1/4), using midpoint integration as
    `calculate_spectrally_integrated_flux` does. The input is the intrinsic emitted
    flux, with the dilution undone.
    """
    midbin_fluxes: Float[Array, " wavelength-1"] = 0.5 * (
        emitted_fluxes[1:] + emitted_fluxes[:-1]
    )

    bolometric_flux: Float[Array, ""] = jnp.maximum(
        0.0, jnp.sum(midbin_fluxes * wavelength_differences)
    )

    effective_temperature: Float[Array, ""] = (
        bolometric_flux / STEFAN_BOLTZMANN_CONSTANT_IN_CGS
    ) ** 0.25

    return effective_temperature
