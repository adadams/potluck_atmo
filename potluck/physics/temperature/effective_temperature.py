from time import time

import jax.numpy as jnp
import numpy as np
import xarray as xr

from potluck.common.basic_types import (
    DataArrayWithDimensions,
    NonnegativeValue,
    TemperatureValue,
)
from potluck.common.constants_and_conversions import STEFAN_BOLTZMANN_CONSTANT_IN_CGS
from potluck.forward_model.spectrum.wavelength import (
    calculate_spectrally_integrated_flux,
)


def calculate_effective_temperature(
    emitted_fluxes: DataArrayWithDimensions[" wavelength"],
    minimum_emission_flux: float = 1e-60,
):
    start_time: float = time()
    emission_flux_density_as_array: DataArrayWithDimensions[" wavelength"] = (
        emitted_fluxes
    )
    end_time: float = time()
    print(
        f"Time to convert emission flux density to numpy view: {end_time - start_time}"
    )

    start_time: float = time()
    emission_flux_density_as_array: DataArrayWithDimensions[" wavelength"] = xr.where(
        emission_flux_density_as_array > minimum_emission_flux,
        emission_flux_density_as_array,
        0.0,
    )
    end_time: float = time()
    print(f"Time to mask emission flux density: {end_time - start_time}")

    wavelengths: DataArrayWithDimensions[" wavelength"] = emitted_fluxes.wavelength

    start_time: float = time()
    wavelength_bin_widths: DataArrayWithDimensions[" wavelength"] = xr.apply_ufunc(
        np.diff,
        wavelengths,
        input_core_dims=[["wavelength"]],
        output_core_dims=[["wavelength"]],
        vectorize=True,
        dask="parallelized",
        exclude_dims=set(("wavelength",)),
    )

    new_wavelengths: xr.Variable = xr.Variable(
        dims=("wavelength"),
        data=wavelengths[1:] - wavelength_bin_widths / 2,
    )

    wavelength_bin_widths: DataArrayWithDimensions[" wavelength"] = (
        wavelength_bin_widths.assign_coords(wavelength=new_wavelengths)
    )

    mid_bin_emission_flux_density: DataArrayWithDimensions[" wavelength"] = (
        emission_flux_density_as_array.isel(wavelength=slice(1, None)).assign_coords(
            wavelength=new_wavelengths
        )
        + emission_flux_density_as_array.isel(wavelength=slice(0, -1)).assign_coords(
            wavelength=new_wavelengths
        )
    ) / 2
    end_time: float = time()
    print(f"Time to calculate mid bin emission flux density: {end_time - start_time}")

    start_time: float = time()
    bolometric_flux: float = (
        (mid_bin_emission_flux_density * wavelength_bin_widths)
        .sum(dim="wavelength", skipna=True)
        .item()
    )

    end_time: float = time()
    print(f"Time to calculate bolometric flux: {end_time - start_time}")
    print(f"{bolometric_flux=}")

    start_time: float = time()
    bolometric_flux: NonnegativeValue = max(0.0, bolometric_flux)
    end_time: float = time()
    print(f"Time to mask bolometric flux: {end_time - start_time}")

    start_time: float = time()
    effective_temperature: TemperatureValue = float(
        (bolometric_flux / STEFAN_BOLTZMANN_CONSTANT_IN_CGS) ** 0.25
    )
    end_time: float = time()
    print(
        f"Time to calculate last step of effective temperature: {end_time - start_time}"
    )

    return effective_temperature


def calculate_effective_temperature_with_jax(
    emitted_fluxes: DataArrayWithDimensions[" wavelength"],
    minimum_emission_flux: float = 1e-60,
) -> TemperatureValue:
    masked_emission_flux_density: DataArrayWithDimensions[" wavelength"] = (
        emitted_fluxes.where(emitted_fluxes > minimum_emission_flux, 0.0)
    )

    spectrally_integrated_flux: DataArrayWithDimensions[" wavelength"] = (
        calculate_spectrally_integrated_flux(masked_emission_flux_density)
    )

    bolometric_flux: float = float(jnp.sum(spectrally_integrated_flux.data))
    bolometric_flux: NonnegativeValue = max(0.0, bolometric_flux)

    effective_temperature: TemperatureValue = float(
        (bolometric_flux / STEFAN_BOLTZMANN_CONSTANT_IN_CGS) ** 0.25
    )

    return effective_temperature
