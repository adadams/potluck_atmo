from pathlib import Path

import numpy as np
import xarray as xr

from potluck.compile_thermal_structure import (
    compile_thermal_structure_for_forward_model,
)
from potluck.material.absorbing.from_crosssections import (
    attenuation_coefficients_to_optical_depths,
)
from potluck.material.two_stream import compile_gas_two_stream_inputs_by_species
from potluck.spectrum.bin import resample_spectral_quantity_to_new_wavelengths
from potluck.xarray_functional_wrappers import convert_units, set_result_name_and_units

current_directory: Path = Path(__file__).parent


# TODO: in the eventual consolidation of xarray datatree unpacking, the actual calculation with this decorator can be isolated to remove xarray dependence
@set_result_name_and_units("contribution_function", "erg s^-1 cm^-3")
def calculate_contribution_function(forward_model_inputs: xr.DataTree) -> xr.Dataset:
    # pull data wavelengths, spectral groups from observable parameters
    data_wavelengths_in_cm: xr.DataArray = convert_units(
        forward_model_inputs["observable_parameters"].wavelength,
        {"wavelength": "centimeters"},
    )

    temperatures_by_level: xr.DataArray = forward_model_inputs[
        "temperature_profile_by_level"
    ].temperature

    atmospheric_structure_by_layer: xr.DataArray = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]

    vertical_structure_by_layer: xr.DataArray = atmospheric_structure_by_layer[
        "vertical_structure"
    ]

    number_densities_by_layer: xr.DataArray = (
        atmospheric_structure_by_layer["gas_number_densities"]
        .to_dataset()
        .to_dataarray(dim="species")
    )

    gas_crosssection_catalog: xr.Dataset = forward_model_inputs["reference_data"][
        "gas_crosssection_catalog"
    ].to_dataset()

    gas_crosssection_catalog_as_dataarray: xr.DataArray = (
        gas_crosssection_catalog.to_array(dim="species", name="crosssections")
    ).fillna(0.0)

    gas_crosssection_catalog_at_data_wavelengths: xr.DataArray = (
        resample_spectral_quantity_to_new_wavelengths(
            new_wavelengths=data_wavelengths_in_cm,
            model_wavelengths=convert_units(
                gas_crosssection_catalog.wavelength, {"wavelength": "centimeters"}
            ),
            model_spectral_quantity=gas_crosssection_catalog_as_dataarray,
        )
    )

    thermal_intensities: xr.Dataset = compile_thermal_structure_for_forward_model(
        temperatures_by_level=temperatures_by_level,
        model_wavelengths_in_cm=data_wavelengths_in_cm,
    )

    thermal_intensity_by_layer: xr.DataArray = (
        thermal_intensities.thermal_intensity_by_layer
    )

    path_lengths_in_cm: xr.DataArray = vertical_structure_by_layer.path_lengths

    gas_two_stream_inputs_by_species: xr.Dataset = (
        compile_gas_two_stream_inputs_by_species(
            wavelengths_in_cm=data_wavelengths_in_cm,
            crosssections=gas_crosssection_catalog_at_data_wavelengths,
            number_density=number_densities_by_layer,
        )
    )

    absorption_coefficients_by_species: xr.DataArray = (
        gas_two_stream_inputs_by_species.absorption_coefficients
    )

    optical_depths_by_species: xr.DataArray = (
        attenuation_coefficients_to_optical_depths(
            absorption_coefficients_by_species, path_lengths_in_cm
        )
    )

    cumulative_optical_depth_at_pressure: xr.DataArray = optical_depths_by_species.sum(
        "species"
    ).cumsum("pressure")

    total_extinction_in_vertical_column: xr.DataArray = np.exp(
        -cumulative_optical_depth_at_pressure
    )

    contribution_function_by_species: xr.DataArray = (
        thermal_intensity_by_layer
        * optical_depths_by_species
        * total_extinction_in_vertical_column
    )

    return contribution_function_by_species
