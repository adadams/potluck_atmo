import jax
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

from potluck.common.constants_and_conversions import c, hc, hc_over_k


@jax.jit
def blackbody_intensity_by_wavelength(
    wavelengths_in_cm: Float[Array, " wavelength"],
    temperatures_in_K: Float[Array, " level"],
) -> Float[Array, "wavelength level"]:
    """The Planck function B_lambda on a (wavelength, temperature) grid."""
    wavelength_grid_in_cm: Float[Array, "wavelength 1"] = wavelengths_in_cm[:, None]
    temperature_grid_in_K: Float[Array, "1 level"] = temperatures_in_K[None, :]

    blackbody_intensities: Float[Array, "wavelength level"] = (
        2 * hc * c / wavelength_grid_in_cm**5
    ) / (jnp.exp(hc_over_k / (wavelength_grid_in_cm * temperature_grid_in_K)) - 1)

    return blackbody_intensities


@jax.jit
def calculate_thermal_intensity_by_layer(
    wavelengths_in_cm: Float[Array, " wavelength"],
    temperatures_by_level_in_K: Float[Array, " level"],
    pressures_by_level: Float[Array, " level"],
) -> tuple[Float[Array, "wavelength layer"], Float[Array, "wavelength layer"]]:
    """
    B_lambda at the levels, interpolated linearly in pressure to the geometric-mean
    midlayer pressures, plus the change across each layer.
    """
    thermal_intensity_by_level: Float[Array, "wavelength level"] = (
        blackbody_intensity_by_wavelength(wavelengths_in_cm, temperatures_by_level_in_K)
    )

    midlayer_pressures: Float[Array, " layer"] = jnp.sqrt(
        pressures_by_level[1:] * pressures_by_level[:-1]
    )

    def interpolate_to_midlayer_pressure(
        intensity_by_level_at_wavelength: Float[Array, " level"],
        level_pressures: Float[Array, " level"],
        midlayer_pressure: Float[Array, ""],
    ) -> Float[Array, ""]:
        level_index: Int[Array, ""] = jnp.clip(
            jnp.searchsorted(level_pressures, midlayer_pressure, side="right") - 1,
            0,
            level_pressures.shape[0] - 2,
        )

        fractional_position: Float[Array, ""] = (
            midlayer_pressure - level_pressures[level_index]
        ) / (level_pressures[level_index + 1] - level_pressures[level_index])

        interpolated_intensity: Float[Array, ""] = (
            intensity_by_level_at_wavelength[level_index] * (1 - fractional_position)
            + intensity_by_level_at_wavelength[level_index + 1] * fractional_position
        )

        return interpolated_intensity

    def interpolate_to_midlayer_pressures(
        intensity_by_level_at_wavelength: Float[Array, " level"],
    ) -> Float[Array, " layer"]:
        return jax.vmap(
            lambda midlayer_pressure: interpolate_to_midlayer_pressure(
                intensity_by_level_at_wavelength, pressures_by_level, midlayer_pressure
            )
        )(midlayer_pressures)

    thermal_intensity: Float[Array, "wavelength layer"] = jax.vmap(
        interpolate_to_midlayer_pressures
    )(thermal_intensity_by_level)

    delta_thermal_intensity: Float[Array, "wavelength layer"] = (
        thermal_intensity_by_level[:, 1:] - thermal_intensity_by_level[:, :-1]
    )

    return thermal_intensity, delta_thermal_intensity
