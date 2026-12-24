import jax
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float

from potluck.common.basic_types import PressureDimension, WavelengthDimension
from potluck.common.xarray_functional_wrappers import (
    Dimensionalize,
    set_result_name_and_units,
)


# TODO: docstring (name the source of this chord geometry).
def calculate_chord_path_lengths_through_layers(
    radii_of_layer_bottoms_in_cm: Float[Array, " layer"],
    radii_of_layer_tops_in_cm: Float[Array, " layer"],
    impact_parameters_in_cm: Float[Array, " impact_parameter"],
) -> Float[Array, "impact_parameter layer"]:
    differences_from_shell_tops: Float[Array, "impact_parameter layer"] = (
        radii_of_layer_tops_in_cm[jnp.newaxis, :]
        - impact_parameters_in_cm[:, jnp.newaxis]
    )
    sums_with_shell_tops: Float[Array, "impact_parameter layer"] = (
        radii_of_layer_tops_in_cm[jnp.newaxis, :]
        + impact_parameters_in_cm[:, jnp.newaxis]
    )
    half_chords_to_shell_tops_in_cm: Float[Array, "impact_parameter layer"] = jnp.sqrt(
        jnp.clip(differences_from_shell_tops * sums_with_shell_tops, min=0.0)
    )

    differences_from_shell_bottoms: Float[Array, "impact_parameter layer"] = (
        radii_of_layer_bottoms_in_cm[jnp.newaxis, :]
        - impact_parameters_in_cm[:, jnp.newaxis]
    )
    sums_with_shell_bottoms: Float[Array, "impact_parameter layer"] = (
        radii_of_layer_bottoms_in_cm[jnp.newaxis, :]
        + impact_parameters_in_cm[:, jnp.newaxis]
    )
    half_chords_to_shell_bottoms_in_cm: Float[Array, "impact_parameter layer"] = (
        jnp.sqrt(
            jnp.clip(differences_from_shell_bottoms * sums_with_shell_bottoms, min=0.0)
        )
    )

    chord_path_lengths_in_cm: Float[Array, "impact_parameter layer"] = 2 * (
        half_chords_to_shell_tops_in_cm - half_chords_to_shell_bottoms_in_cm
    )

    return chord_path_lengths_in_cm


@set_result_name_and_units(result_names="transit_depth", units="dimensionless")
@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension, PressureDimension),
        (PressureDimension,),
        None,
        None,
    ),
    result_dimensions=((WavelengthDimension,),),
)
@jax.jit
def calculate_transmission_spectrum(
    optical_depths_by_layer: Float[Array, "wavelength layer"],
    path_lengths_by_layer_in_cm: Float[Array, " layer"],
    stellar_radius_in_cm: float,
    planet_radius_in_cm: float,
) -> Float[Array, " wavelength"]:
    altitudes_of_layer_tops_in_cm: Float[Array, " layer"] = jnp.cumsum(
        path_lengths_by_layer_in_cm[::-1]
    )[::-1]
    altitudes_of_layer_bottoms_in_cm: Float[Array, " layer"] = (
        altitudes_of_layer_tops_in_cm - path_lengths_by_layer_in_cm
    )

    radii_of_layer_tops_in_cm: Float[Array, " layer"] = (
        planet_radius_in_cm + altitudes_of_layer_tops_in_cm
    )
    radii_of_layer_bottoms_in_cm: Float[Array, " layer"] = (
        planet_radius_in_cm + altitudes_of_layer_bottoms_in_cm
    )

    impact_parameters_in_cm: Float[Array, " impact_parameter"] = 0.5 * (
        radii_of_layer_bottoms_in_cm + radii_of_layer_tops_in_cm
    )

    chord_path_lengths_in_cm: Float[Array, "impact_parameter layer"] = (
        calculate_chord_path_lengths_through_layers(
            radii_of_layer_bottoms_in_cm,
            radii_of_layer_tops_in_cm,
            impact_parameters_in_cm,
        )
    )

    attenuation_coefficients_by_layer_in_per_cm: Float[Array, "wavelength layer"] = (
        optical_depths_by_layer / path_lengths_by_layer_in_cm
    )

    slant_optical_depths: Float[Array, "wavelength impact_parameter"] = jnp.einsum(
        "wl,bl->wb",
        attenuation_coefficients_by_layer_in_per_cm,
        chord_path_lengths_in_cm,
    )

    annulus_areas_in_cm2: Float[Array, " layer"] = jnp.pi * (
        radii_of_layer_tops_in_cm**2 - radii_of_layer_bottoms_in_cm**2
    )

    solid_planet_disk_area_in_cm2: float = jnp.pi * planet_radius_in_cm**2
    solid_stellar_disk_area_in_cm2: float = jnp.pi * stellar_radius_in_cm**2

    planet_area_with_atmosphere_in_cm2: Float[Array, " wavelength"] = (
        solid_planet_disk_area_in_cm2
        + jnp.sum(
            (1 - jnp.exp(-slant_optical_depths)) * annulus_areas_in_cm2,
            axis=-1,
        )
    )

    transit_depths: Float[Array, " wavelength"] = (
        planet_area_with_atmosphere_in_cm2 / solid_stellar_disk_area_in_cm2
    )

    return transit_depths
