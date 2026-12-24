import numpy as np
import xarray as xr
from jaxtyping import Float

from potluck.common.basic_types import DataArrayWithDimensions, WavelengthDimension
from potluck.common.xarray_functional_wrappers import Dimensionalize


@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension,),
        (WavelengthDimension,),
        None,
        None,
    ),
    result_dimensions=((WavelengthDimension,),),
)
def inflate_errors_by_flux_scaling_by_instrument(
    data_fluxes: Float[np.ndarray, " wavelength"],
    data_errors: Float[np.ndarray, " wavelength"],
    flux_scaled_error_inflation_factor: float,
    log10_constant_error_inflation_term: float,
) -> Float[np.ndarray, " wavelength"]:
    inflated_flux_variances: Float[np.ndarray, " wavelength"] = (
        data_errors**2
        + (flux_scaled_error_inflation_factor * data_fluxes) ** 2
        + 10.0**log10_constant_error_inflation_term
    )

    return inflated_flux_variances**0.5


def inflate_errors_by_flux_scaling(
    data_fluxes: DataArrayWithDimensions[" wavelength"],
    data_errors: DataArrayWithDimensions[" wavelength"],
    error_inflation_factors_by_instrument: dict[str, float],
) -> DataArrayWithDimensions[" wavelength"]:
    for (
        instrument,
        error_inflation_factors,
    ) in error_inflation_factors_by_instrument.items():
        flux_scaled_error_inflation_factor: float = error_inflation_factors[
            "flux_scaled_error_inflation_factor"
        ]
        log10_constant_error_inflation_term: float = error_inflation_factors[
            "log10_constant_error_inflation_term"
        ]

        data_errors: DataArrayWithDimensions[" wavelength"] = xr.where(
            data_fluxes.instrument == instrument,
            inflate_errors_by_flux_scaling_by_instrument(
                data_fluxes,
                data_errors,
                flux_scaled_error_inflation_factor,
                log10_constant_error_inflation_term,
            ),
            data_errors,
        )

    return data_errors
