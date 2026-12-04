import jax
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float


@jax.jit
def crosssections_to_total_absorption_coefficients(
    crosssections_by_layer_interpolated_to_model: Float[
        Array, "species wavelength layer"
    ],
    number_densities_by_layer: Float[Array, "species layer"],
) -> Float[Array, "wavelength layer"]:
    """Cross-sections times number densities, summed over species."""
    absorption_coefficients_by_species: Float[Array, "species wavelength layer"] = (
        crosssections_by_layer_interpolated_to_model
        * number_densities_by_layer[:, None, :]
    )

    total_absorption_coefficients: Float[Array, "wavelength layer"] = jnp.sum(
        absorption_coefficients_by_species, axis=0
    )

    return total_absorption_coefficients


@jax.jit
def compile_two_stream_parameters(
    forward_scattering_coefficients: Float[Array, "wavelength layer"],
    backward_scattering_coefficients: Float[Array, "wavelength layer"],
    absorption_coefficients: Float[Array, "wavelength layer"],
    path_lengths: Float[Array, " layer"],
) -> tuple[
    Float[Array, "wavelength layer"],
    Float[Array, "wavelength layer"],
    Float[Array, "wavelength layer"],
]:
    """
    Optical depth (total extinction times path length), single-scattering albedo, and
    scattering asymmetry parameter ((forward - backward) / total scattering), with zero
    where the denominators vanish.
    """
    total_scattering_coefficients: Float[Array, "wavelength layer"] = (
        forward_scattering_coefficients + backward_scattering_coefficients
    )

    total_extinction_coefficients: Float[Array, "wavelength layer"] = (
        absorption_coefficients + total_scattering_coefficients
    )

    optical_depth: Float[Array, "wavelength layer"] = (
        total_extinction_coefficients * path_lengths[None, :]
    )

    scattering_asymmetry_parameter: Float[Array, "wavelength layer"] = jnp.where(
        total_scattering_coefficients > 0,
        (forward_scattering_coefficients - backward_scattering_coefficients)
        / total_scattering_coefficients,
        0.0,
    )

    single_scattering_albedo: Float[Array, "wavelength layer"] = jnp.where(
        total_extinction_coefficients > 0,
        total_scattering_coefficients / total_extinction_coefficients,
        0.0,
    )

    return optical_depth, single_scattering_albedo, scattering_asymmetry_parameter
