from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from jax import Array
from jaxtyping import Float

FluxCalibrationFunction = Callable[
    [
        Float[Array, " flux_calibration_parameter"],
        Float[Array, " data_point"],
        Float[Array, " data_point"],
    ],
    Float[Array, " data_point"],
]


# TODO: docstring (no description yet).
def calculate_constant_flux_calibration(
    flux_calibration_parameters: Float[Array, " flux_calibration_parameter"],
    flux_calibration_mask: Float[Array, " data_point"],
    band_wavelength_coordinates: Float[Array, " data_point"],
) -> Float[Array, " data_point"]:
    (flux_calibration_factor,) = flux_calibration_parameters

    flux_calibration_multipliers: Float[Array, " data_point"] = (
        1.0 + flux_calibration_factor * flux_calibration_mask
    )

    return flux_calibration_multipliers


# TODO: docstring (no description yet).
def calculate_linear_slope_flux_calibration(
    flux_calibration_parameters: Float[Array, " flux_calibration_parameter"],
    flux_calibration_mask: Float[Array, " data_point"],
    band_wavelength_coordinates: Float[Array, " data_point"],
) -> Float[Array, " data_point"]:
    flux_calibration_factor, flux_calibration_slope = flux_calibration_parameters

    # The band coordinates run from -0.5 at the band's blue edge to +0.5 at its red
    # edge, so the slope is the fractional change in calibration across the band.
    flux_calibration_multipliers: Float[Array, " data_point"] = (
        1.0
        + (
            flux_calibration_factor
            + flux_calibration_slope * band_wavelength_coordinates
        )
        * flux_calibration_mask
    )

    return flux_calibration_multipliers


FluxCalibrationForm = Literal["constant", "linear_slope"]

FLUX_CALIBRATION_FUNCTIONS_BY_FORM: Final[
    dict[FluxCalibrationForm, FluxCalibrationFunction]
] = {
    "constant": calculate_constant_flux_calibration,
    "linear_slope": calculate_linear_slope_flux_calibration,
}


# TODO: docstring (no description yet).
@dataclass(frozen=True)
class BandFluxCalibrationInputs:
    flux_calibration_mask: Float[Array, " data_point"]
    band_wavelength_coordinates: Float[Array, " data_point"]
    flux_calibration_function: FluxCalibrationFunction
    flux_calibration_parameter_slice: slice


# TODO: docstring (no description yet).
def adjust_model_for_flux_calibration(
    model_fluxes: Float[Array, " data_point"],
    flux_calibration_parameters: Float[Array, " flux_calibration_parameter"],
    band_flux_calibration_inputs: Sequence[BandFluxCalibrationInputs],
) -> Float[Array, " data_point"]:
    calibrated_model_fluxes: Float[Array, " data_point"] = model_fluxes

    for band_inputs in band_flux_calibration_inputs:
        calibrated_model_fluxes: Float[Array, " data_point"] = (
            calibrated_model_fluxes
            * band_inputs.flux_calibration_function(
                flux_calibration_parameters[
                    band_inputs.flux_calibration_parameter_slice
                ],
                band_inputs.flux_calibration_mask,
                band_inputs.band_wavelength_coordinates,
            )
        )

    return calibrated_model_fluxes
