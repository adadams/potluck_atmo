import numpy as np
import xarray as xr


def correct_data_for_flux_calibration(
    data: xr.Dataset, flux_calibration_factors: dict[str, float]
) -> xr.Dataset:
    for spectral_group, flux_calibration_factor in flux_calibration_factors.items():
        data["emission_flux"] = xr.where(
            data.spectral_group == spectral_group,
            data.emission_flux * (1 + flux_calibration_factor),
            data.emission_flux,
        )

    return data


def generate_flux_scaling_factors(
    data: xr.Dataset, flux_calibration_factors: dict[str, float]
) -> xr.DataArray:
    flux_calibration_factors_as_dataarray: xr.DataArray = xr.DataArray(
        np.ones_like(data.emission_flux.values),
        coords=data.emission_flux.coords,
        dims=data.emission_flux.dims,
    )

    for spectral_group, calibration_factor in flux_calibration_factors.items():
        flux_calibration_factors_as_dataarray: xr.DataArray = xr.where(
            data.spectral_group == spectral_group,
            1 + calibration_factor,
            flux_calibration_factors_as_dataarray,
        )

    return flux_calibration_factors_as_dataarray


def adjust_model_for_flux_calibration(
    model: xr.DataArray, flux_calibration_factors: dict[str, float]
) -> xr.DataArray:
    calibrated_model: xr.DataArray = model.copy()

    for spectral_group, flux_calibration_factor in flux_calibration_factors.items():
        calibrated_model: xr.DataArray = xr.where(
            calibrated_model.spectral_group == spectral_group,
            calibrated_model * (1 + flux_calibration_factor),
            calibrated_model,
        )

    return calibrated_model
