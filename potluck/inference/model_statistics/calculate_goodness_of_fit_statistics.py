import numpy as np
from jaxtyping import Float

from potluck.common.basic_types import WavelengthDimension
from potluck.common.xarray_functional_wrappers import Dimensionalize


@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension,),
        (WavelengthDimension,),
        (WavelengthDimension,),
    ),
    result_dimensions=(None,),
)
def calculate_log_likelihood(
    model_fluxes: Float[np.ndarray, " wavelength"],
    data_fluxes: Float[np.ndarray, " wavelength"],
    data_errors: Float[np.ndarray, " wavelength"],
) -> float:
    return -0.5 * np.sum(
        ((data_fluxes - model_fluxes) / data_errors) ** 2
        + np.log(2 * np.pi * data_errors**2)
    )


@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension,),
        (WavelengthDimension,),
        (WavelengthDimension,),
        None,
    ),
    result_dimensions=(None,),
)
def calculate_reduced_chi_squared_statistic(
    model_fluxes: Float[np.ndarray, " wavelength"],
    data_fluxes: Float[np.ndarray, " wavelength"],
    data_errors: Float[np.ndarray, " wavelength"],
    number_of_free_parameters: int,
):
    return np.sum((data_fluxes - model_fluxes) ** 2 / data_errors**2) / (
        len(data_fluxes) - number_of_free_parameters
    )
