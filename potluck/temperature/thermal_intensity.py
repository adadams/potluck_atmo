import numpy as np
import xarray as xr
from jaxtyping import Float

from potluck.basic_types import (
    DataArrayWithDimensions,
    DatasetWithDimensions,
    PressureDimension,
    WavelengthDimension,
)
from potluck.constants_and_conversions import c, hc, hc_over_k
from potluck.vertical.altitude import (
    calculate_change_across_pressure_layer,
    convert_dataarray_by_pressure_levels_to_pressure_layers,
)
from potluck.xarray_functional_wrappers import Dimensionalize, set_result_name_and_units


@set_result_name_and_units(
    result_names="thermal_intensity_by_level", units="erg s^-1 cm^-3"
)
@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
    ),
    result_dimensions=((WavelengthDimension, PressureDimension),),
)
def blackbody_intensity_by_wavelength(
    wavelengths_in_cm: Float[np.ndarray, "wavelength level"],
    temperatures_in_K: Float[np.ndarray, "wavelength level"],
) -> Float[np.ndarray, "wavelength level"]:
    return (2 * hc * c / wavelengths_in_cm**5) / (
        np.exp(hc_over_k / (wavelengths_in_cm * temperatures_in_K)) - 1
    )


def calculate_thermal_intensity_by_layer(
    wavelength_grid_in_cm: DataArrayWithDimensions["wavelength pressure"],
    temperature_grid_in_K: DataArrayWithDimensions["wavelength pressure"],
) -> DatasetWithDimensions["wavelength pressure"]:
    thermal_intensity_by_level: DataArrayWithDimensions["wavelength pressure"] = (
        blackbody_intensity_by_wavelength(wavelength_grid_in_cm, temperature_grid_in_K)
    )

    # TODO: check comment. mean across each layer bin
    thermal_intensity: DataArrayWithDimensions["wavelength pressure"] = (
        convert_dataarray_by_pressure_levels_to_pressure_layers(
            thermal_intensity_by_level
        )
    )

    # TODO: check comment. change across each layer bin
    delta_thermal_intensity: DataArrayWithDimensions["wavelength pressure"] = (
        calculate_change_across_pressure_layer(thermal_intensity_by_level)
    )

    return xr.merge((thermal_intensity, delta_thermal_intensity))
