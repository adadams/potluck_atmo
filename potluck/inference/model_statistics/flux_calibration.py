import numpy as np
import xarray as xr

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions


def correct_data_for_flux_calibration(
    data: DatasetWithDimensions[" wavelength"],
    flux_calibration_factors: dict[str, float],
) -> DatasetWithDimensions[" wavelength"]:
    for spectral_group, flux_calibration_factor in flux_calibration_factors.items():
        data["emission_flux"] = xr.where(
            data.spectral_group == spectral_group,
            data.emission_flux * (1 + flux_calibration_factor),
            data.emission_flux,
        )

    return data


def generate_flux_scaling_factors(
    data: DatasetWithDimensions[" wavelength"],
    flux_calibration_factors: dict[str, float],
) -> DataArrayWithDimensions[" wavelength"]:
    flux_calibration_factors_as_dataarray: DataArrayWithDimensions[" wavelength"] = (
        xr.DataArray(
            np.ones_like(data.emission_flux.values),
            coords=data.emission_flux.coords,
            dims=data.emission_flux.dims,
        )
    )

    for spectral_group, calibration_factor in flux_calibration_factors.items():
        flux_calibration_factors_as_dataarray: DataArrayWithDimensions[
            " wavelength"
        ] = xr.where(
            data.spectral_group == spectral_group,
            1 + calibration_factor,
            flux_calibration_factors_as_dataarray,
        )

    return flux_calibration_factors_as_dataarray


def adjust_model_for_flux_calibration(
    model_fluxes: DataArrayWithDimensions[" wavelength"],
    flux_calibration_factors: dict[str, float],
) -> DataArrayWithDimensions[" wavelength"]:
    calibrated_model_fluxes: DataArrayWithDimensions[" wavelength"] = (
        model_fluxes.copy()
    )

    for spectral_group, flux_calibration_factor in flux_calibration_factors.items():
        calibrated_model_fluxes: DataArrayWithDimensions[" wavelength"] = xr.where(
            calibrated_model_fluxes.spectral_group == spectral_group,
            calibrated_model_fluxes * (1 + flux_calibration_factor),
            calibrated_model_fluxes,
        )

    return calibrated_model_fluxes
