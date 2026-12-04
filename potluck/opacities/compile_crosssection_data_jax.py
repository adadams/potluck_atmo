import jax
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int


@jax.jit
def curate_gas_crosssection_catalog(
    crosssection_catalog: Float[
        Array, "species wavelength catalog_temperature catalog_pressure"
    ],
    catalog_temperatures: Float[Array, " catalog_temperature"],
    catalog_pressures: Float[Array, " catalog_pressure"],
    temperatures_by_layer: Float[Array, " layer"],
    pressures_by_layer: Float[Array, " layer"],
) -> Float[Array, "species wavelength layer"]:
    """
    Bilinear interpolation of the (species, wavelength, temperature, pressure)
    catalog at each layer's temperature and pressure, giving (species, wavelength,
    layer). Fractions are clipped to [0, 1], so values beyond the grid are held at the
    grid edge.
    """
    number_of_catalog_temperatures: int = catalog_temperatures.shape[0]
    number_of_catalog_pressures: int = catalog_pressures.shape[0]

    temperature_indices: Int[Array, " layer"] = jnp.clip(
        jnp.searchsorted(catalog_temperatures, temperatures_by_layer, side="right") - 1,
        0,
        number_of_catalog_temperatures - 2,
    )
    temperature_fractions: Float[Array, " layer"] = jnp.clip(
        (temperatures_by_layer - catalog_temperatures[temperature_indices])
        / (
            catalog_temperatures[temperature_indices + 1]
            - catalog_temperatures[temperature_indices]
        ),
        0.0,
        1.0,
    )

    pressure_indices: Int[Array, " layer"] = jnp.clip(
        jnp.searchsorted(catalog_pressures, pressures_by_layer, side="right") - 1,
        0,
        number_of_catalog_pressures - 2,
    )
    pressure_fractions: Float[Array, " layer"] = jnp.clip(
        (pressures_by_layer - catalog_pressures[pressure_indices])
        / (
            catalog_pressures[pressure_indices + 1]
            - catalog_pressures[pressure_indices]
        ),
        0.0,
        1.0,
    )

    def interpolate_single_layer(
        temperature_index: Int[Array, ""],
        temperature_fraction: Float[Array, ""],
        pressure_index: Int[Array, ""],
        pressure_fraction: Float[Array, ""],
    ) -> Float[Array, "species wavelength"]:
        lower_temperature_lower_pressure: Float[Array, "species wavelength"] = (
            crosssection_catalog[:, :, temperature_index, pressure_index]
        )
        lower_temperature_upper_pressure: Float[Array, "species wavelength"] = (
            crosssection_catalog[:, :, temperature_index, pressure_index + 1]
        )
        upper_temperature_lower_pressure: Float[Array, "species wavelength"] = (
            crosssection_catalog[:, :, temperature_index + 1, pressure_index]
        )
        upper_temperature_upper_pressure: Float[Array, "species wavelength"] = (
            crosssection_catalog[:, :, temperature_index + 1, pressure_index + 1]
        )

        interpolated_crosssections: Float[Array, "species wavelength"] = (
            lower_temperature_lower_pressure
            * (1 - temperature_fraction)
            * (1 - pressure_fraction)
            + upper_temperature_lower_pressure
            * temperature_fraction
            * (1 - pressure_fraction)
            + lower_temperature_upper_pressure
            * (1 - temperature_fraction)
            * pressure_fraction
            + upper_temperature_upper_pressure
            * temperature_fraction
            * pressure_fraction
        )

        return interpolated_crosssections

    crosssections_by_layer_first: Float[Array, "layer species wavelength"] = jax.vmap(
        interpolate_single_layer, in_axes=(0, 0, 0, 0)
    )(temperature_indices, temperature_fractions, pressure_indices, pressure_fractions)

    crosssections_by_layer_interpolated_to_model: Float[
        Array, "species wavelength layer"
    ] = jnp.transpose(crosssections_by_layer_first, (1, 2, 0))

    return crosssections_by_layer_interpolated_to_model
