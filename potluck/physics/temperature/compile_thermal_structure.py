from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.xarray_functional_wrappers import call_meshgrid_on_xarray
from potluck.physics.temperature.thermal_intensity import (
    calculate_thermal_intensity_by_layer,
)


def compile_thermal_structure_for_forward_model(
    temperatures_by_level: DataArrayWithDimensions[" pressure"],
    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"],
) -> DatasetWithDimensions["wavelength pressure"]:
    temperature_grid, wavelength_grid = call_meshgrid_on_xarray(
        temperatures_by_level, model_wavelengths_in_cm
    )

    return calculate_thermal_intensity_by_layer(wavelength_grid, temperature_grid)


if __name__ == "__main__":
    pass
