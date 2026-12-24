import jax
from jax import Array
from jaxtyping import Float


@jax.jit
def calculate_H2_rayleigh_scattering_crosssections_in_cm2(
    wavelengths_in_angstroms: Float[Array, " wavelength"],
) -> Float[Array, " wavelength"]:
    """Dalgarno & Williams (1962)."""
    rayleigh_scattering_crosssections: Float[Array, " wavelength"] = (
        8.14e-13 * wavelengths_in_angstroms ** (-4)
        + 1.28e-6 * wavelengths_in_angstroms ** (-6)
        + 1.61 * wavelengths_in_angstroms ** (-8)
    )

    return rayleigh_scattering_crosssections


@jax.jit
def calculate_two_stream_scattering_components(
    wavelengths_in_cm: Float[Array, " wavelength"],
    filler_number_densities: Float[Array, " layer"],
    h2_filler_fraction: float,
) -> tuple[Float[Array, "wavelength layer"], Float[Array, "wavelength layer"]]:
    """
    H2 Rayleigh scattering (scaled by the filler's H2 fraction) times the filler
    number density, split evenly between forward and backward scattering.
    """
    rayleigh_scattering_crosssections: Float[Array, " wavelength"] = (
        calculate_H2_rayleigh_scattering_crosssections_in_cm2(wavelengths_in_cm * 1e8)
        * h2_filler_fraction
    )

    rayleigh_scattering_attenuation_coefficients: Float[Array, "wavelength layer"] = (
        rayleigh_scattering_crosssections[:, None] * filler_number_densities[None, :]
    )

    forward_scattering_coefficients: Float[Array, "wavelength layer"] = (
        0.5 * rayleigh_scattering_attenuation_coefficients
    )
    backward_scattering_coefficients: Float[Array, "wavelength layer"] = (
        0.5 * rayleigh_scattering_attenuation_coefficients
    )

    return forward_scattering_coefficients, backward_scattering_coefficients
