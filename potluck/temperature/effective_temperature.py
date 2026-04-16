import jax.numpy as jnp
import numpy as np
import xarray as xr

from potluck.basic_types import NonnegativeValue, TemperatureValue
from potluck.constants_and_conversions import STEFAN_BOLTZMANN_CONSTANT_IN_CGS
from potluck.spectrum.wavelength import calculate_spectrally_integrated_flux


def calculate_effective_temperature(
    emission_flux_density: xr.DataArray, minimum_emission_flux: float = 1e-60
):
    emission_flux_density_as_array: np.ndarray = emission_flux_density.to_numpy()

    emission_flux_density_as_array: np.ndarray = np.where(
        emission_flux_density_as_array > minimum_emission_flux,
        emission_flux_density_as_array,
        0.0,
    )

    wavelengths: np.ndarray = emission_flux_density.wavelength.values
    wavelength_bin_widths: np.ndarray = np.diff(wavelengths)

    mid_bin_emission_flux_density: np.ndarray = (
        emission_flux_density_as_array[..., 1:]
        + emission_flux_density_as_array[..., :-1]
    ) / 2

    bolometric_flux: float = np.nansum(
        mid_bin_emission_flux_density * wavelength_bin_widths, axis=-1
    )

    bolometric_flux: NonnegativeValue = max(0.0, bolometric_flux)

    effective_temperature: TemperatureValue = float(
        (bolometric_flux / STEFAN_BOLTZMANN_CONSTANT_IN_CGS) ** 0.25
    )

    return effective_temperature


def calculate_effective_temperature_with_jax(
    emission_flux_density: xr.DataArray, minimum_emission_flux: float = 1e-60
) -> TemperatureValue:
    masked_emission_flux_density: xr.DataArray = emission_flux_density.where(
        emission_flux_density > minimum_emission_flux, 0.0
    )

    spectrally_integrated_flux: xr.DataArray = calculate_spectrally_integrated_flux(
        masked_emission_flux_density
    )

    bolometric_flux: float = float(jnp.sum(spectrally_integrated_flux.data))
    bolometric_flux: NonnegativeValue = max(0.0, bolometric_flux)

    effective_temperature: TemperatureValue = float(
        (bolometric_flux / STEFAN_BOLTZMANN_CONSTANT_IN_CGS) ** 0.25
    )

    return effective_temperature
