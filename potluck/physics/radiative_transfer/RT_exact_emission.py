from typing import Final

import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Float

from potluck.common.basic_types import (
    CosineAngleDimension,
    PressureDimension,
    WavelengthDimension,
)
from potluck.common.xarray_functional_wrappers import (
    Dimensionalize,
    set_result_name_and_units,
)

jax.config.update("jax_enable_x64", True)

SMALL_SLANT_OPTICAL_DEPTH_THRESHOLD: Final[float] = 1e-4


def calculate_layer_emission_at_layer_top(
    source_function_at_layer_top: Float[Array, "wavelength layer"],
    change_in_source_function_across_layer: Float[Array, "wavelength layer"],
    slant_optical_depth: Float[Array, "wavelength layer"],
) -> Float[Array, "wavelength layer"]:
    layer_transmission: Float[Array, "wavelength layer"] = jnp.exp(-slant_optical_depth)

    source_gradient_term: Float[Array, "wavelength layer"] = jnp.where(
        slant_optical_depth < SMALL_SLANT_OPTICAL_DEPTH_THRESHOLD,
        0.5 * slant_optical_depth,
        (1.0 - layer_transmission * (1.0 + slant_optical_depth))
        / jnp.maximum(slant_optical_depth, 1e-30),
    )

    layer_emission_at_layer_top: Float[Array, "wavelength layer"] = (
        source_function_at_layer_top * (1.0 - layer_transmission)
        + change_in_source_function_across_layer * source_gradient_term
    )

    return layer_emission_at_layer_top


@set_result_name_and_units(
    result_names="emitted_twostream_flux", units="erg s^-1 cm^-3"
)
@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
        (CosineAngleDimension,),
        (CosineAngleDimension,),
    ),
    result_dimensions=((WavelengthDimension,),),
)
@jax.jit
def exact_emission_flux(
    thermal_intensity: Float[Array, "wavelength layer"],
    delta_thermal_intensity: Float[Array, "wavelength layer"],
    scattering_asymmetry_parameter: Float[Array, "wavelength layer"],
    single_scattering_albedo: Float[Array, "wavelength layer"],
    optical_depth: Float[Array, "wavelength layer"],
    stream_cosine_angles: Float[Array, " cosine_angle"],
    stream_weights: Float[Array, " cosine_angle"],
) -> Float[Array, " wavelength"]:
    # this is done to preserve the same set of arguments for the Toon solver, but here only for emission
    del scattering_asymmetry_parameter, single_scattering_albedo

    source_function_at_layer_top: Float[Array, "wavelength layer"] = (
        thermal_intensity - 0.5 * delta_thermal_intensity
    )
    source_function_at_layer_bottom: Float[Array, "wavelength layer"] = (
        thermal_intensity + 0.5 * delta_thermal_intensity
    )

    cumulative_optical_depth: Float[Array, "wavelength layer"] = jnp.cumsum(
        optical_depth, axis=1
    )
    optical_depth_above_layer: Float[Array, "wavelength layer"] = (
        cumulative_optical_depth - optical_depth
    )
    total_optical_depth: Float[Array, " wavelength"] = cumulative_optical_depth[:, -1]

    intensity_from_below_grid: Float[Array, " wavelength"] = (
        source_function_at_layer_bottom[:, -1]
    )

    flux: Float[Array, " wavelength"] = jnp.zeros(
        thermal_intensity.shape[0], dtype=thermal_intensity.dtype
    )

    for stream_cosine_angle, stream_weight in zip(stream_cosine_angles, stream_weights):
        slant_optical_depth: Float[Array, "wavelength layer"] = (
            optical_depth / stream_cosine_angle
        )

        layer_emission_at_layer_top: Float[Array, "wavelength layer"] = (
            calculate_layer_emission_at_layer_top(
                source_function_at_layer_top,
                delta_thermal_intensity,
                slant_optical_depth,
            )
        )

        attenuation_above_layer: Float[Array, "wavelength layer"] = jnp.exp(
            -optical_depth_above_layer / stream_cosine_angle
        )

        intensity: Float[Array, " wavelength"] = jnp.sum(
            layer_emission_at_layer_top * attenuation_above_layer, axis=1
        ) + intensity_from_below_grid * jnp.exp(
            -total_optical_depth / stream_cosine_angle
        )

        flux: Float[Array, " wavelength"] = flux + stream_weight * intensity

    emitted_flux: Float[Array, " wavelength"] = 2.0 * jnp.pi * flux

    return emitted_flux
