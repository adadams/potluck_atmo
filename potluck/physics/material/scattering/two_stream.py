from dataclasses import astuple

import numpy as np
from jaxtyping import Float

from potluck.common.basic_types import PressureDimension, WavelengthDimension
from potluck.common.xarray_functional_wrappers import (
    Dimensionalize,
    set_result_name_and_units,
)
from potluck.physics.material.types import TwoStreamScatteringParameters


@set_result_name_and_units(
    result_names=("scattering_asymmetry_parameter", "single_scattering_albedo"),
    units=("dimensionless", "dimensionless"),
)
@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
    ),
    result_dimensions=(
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
    ),
)
def calculate_two_stream_scattering_parameters(
    forward_scattering_coefficients: Float[np.ndarray, "wavelength layer"],
    backward_scattering_coefficients: Float[np.ndarray, "wavelength layer"],
    absorption_coefficients: Float[np.ndarray, "wavelength layer"],
) -> tuple[
    Float[np.ndarray, "wavelength layer"],
    Float[np.ndarray, "wavelength layer"],
]:
    total_scattering_coefficient: Float[np.ndarray, "wavelength layer"] = (
        forward_scattering_coefficients + backward_scattering_coefficients
    )

    total_extinction_coefficient: Float[np.ndarray, "wavelength layer"] = (
        absorption_coefficients + total_scattering_coefficient
    )

    scattering_asymmetry_parameter: Float[np.ndarray, "wavelength layer"] = (
        forward_scattering_coefficients - backward_scattering_coefficients
    ) / total_scattering_coefficient

    single_scattering_albedo: Float[np.ndarray, "wavelength layer"] = (
        total_scattering_coefficient / total_extinction_coefficient
    )

    return astuple(
        TwoStreamScatteringParameters(
            scattering_asymmetry_parameter=scattering_asymmetry_parameter,
            single_scattering_albedo=single_scattering_albedo,
        )
    )
