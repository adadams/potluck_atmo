from pathlib import Path

import numpy as np
import xarray as xr

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.xarray_functional_wrappers import (
    convert_units,
    set_result_name_and_units,
)
from potluck.forward_model.spectrum.bin import (
    resample_spectral_quantity_to_new_wavelengths,
)
from potluck.physics.material.absorbing.from_crosssections import (
    attenuation_coefficients_to_optical_depths,
)
from potluck.physics.material.clouds.cloud_metrics import (
    compute_cloud_log_normal_particle_distribution_opacities,
)
from potluck.physics.material.two_stream import compile_gas_two_stream_inputs_by_species
from potluck.physics.temperature.compile_thermal_structure import (
    compile_thermal_structure_for_forward_model,
)

current_directory: Path = Path(__file__).parent


# TODO: in the eventual consolidation of xarray datatree unpacking, the actual calculation with this decorator can be isolated to remove xarray dependence
@set_result_name_and_units("contribution_function", "erg s^-1 cm^-3")
def calculate_contribution_function(
    forward_model_inputs: xr.DataTree,
) -> DataArrayWithDimensions["wavelength pressure species"]:
    data_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = convert_units(
        forward_model_inputs["observable_parameters"].wavelength,
        {"wavelength": "centimeters"},
    )

    temperatures_by_level: DataArrayWithDimensions[" pressure"] = forward_model_inputs[
        "temperature_profile_by_level"
    ].temperature

    atmospheric_structure_by_layer: xr.DataTree = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]

    vertical_structure_by_layer: xr.DataTree = atmospheric_structure_by_layer[
        "vertical_structure"
    ]

    number_densities_by_layer: DataArrayWithDimensions["species pressure"] = (
        atmospheric_structure_by_layer["gas_number_densities"]
        .to_dataset()
        .to_dataarray(dim="species")
    )

    gas_crosssection_catalog: DatasetWithDimensions["wavelength pressure"] = (
        forward_model_inputs["reference_data"]["gas_crosssection_catalog"].to_dataset()
    )

    gas_crosssection_catalog_as_dataarray: DataArrayWithDimensions[
        "species wavelength pressure"
    ] = (gas_crosssection_catalog.to_array(dim="species", name="crosssections")).fillna(
        0.0
    )

    gas_crosssection_catalog_at_data_wavelengths: DataArrayWithDimensions[
        "species wavelength pressure"
    ] = resample_spectral_quantity_to_new_wavelengths(
        new_wavelengths=data_wavelengths_in_cm,
        model_wavelengths=convert_units(
            gas_crosssection_catalog.wavelength, {"wavelength": "centimeters"}
        ),
        model_spectral_quantity=gas_crosssection_catalog_as_dataarray,
    )

    thermal_intensities: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            model_wavelengths_in_cm=data_wavelengths_in_cm,
        )
    )

    thermal_intensity_by_layer: DataArrayWithDimensions["wavelength pressure"] = (
        thermal_intensities.thermal_intensity_by_layer
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

    gas_two_stream_inputs_by_species: DatasetWithDimensions[
        "species wavelength pressure"
    ] = compile_gas_two_stream_inputs_by_species(
        wavelengths_in_cm=data_wavelengths_in_cm,
        crosssections=gas_crosssection_catalog_at_data_wavelengths,
        number_density=number_densities_by_layer,
    )

    absorption_coefficients_by_species: DataArrayWithDimensions[
        "species wavelength pressure"
    ] = gas_two_stream_inputs_by_species.absorption_coefficients

    gas_optical_depths_by_species: DataArrayWithDimensions[
        "species wavelength pressure"
    ] = attenuation_coefficients_to_optical_depths(
        absorption_coefficients_by_species, path_lengths_in_cm
    )

    forward_model_has_clouds: bool = (
        "cloud_crosssection_catalog" in forward_model_inputs["reference_data"]
        and "cloud_number_densities"
        in forward_model_inputs["atmospheric_structure_by_layer"]
    )

    cloud_optical_depths_by_species_list: list[
        DataArrayWithDimensions["wavelength pressure species"]
    ] = []
    cloud_species_names: list[str] = []

    if forward_model_has_clouds:
        cloud_crosssection_catalog: xr.DataTree = forward_model_inputs[
            "reference_data"
        ]["cloud_crosssection_catalog"]

        cloud_number_densities: DatasetWithDimensions[" pressure"] = (
            forward_model_inputs["atmospheric_structure_by_layer"][
                "cloud_number_densities"
            ].to_dataset()
        )

        for cloud_species in cloud_crosssection_catalog.children:
            cloud_crosssections_for_species: xr.DataTree = cloud_crosssection_catalog[
                cloud_species
            ]

            cloud_number_densities_for_species: DataArrayWithDimensions[" pressure"] = (
                cloud_number_densities[cloud_species]
            )

            (
                _,
                _,
                cloud_absorption_coefficients,
            ) = compute_cloud_log_normal_particle_distribution_opacities(
                cloud_particle_number_densities=cloud_number_densities_for_species.to_numpy(),
                cloud_particles_mean_radii=cloud_number_densities_for_species.attrs[
                    "mean_particle_radius"
                ],
                log_cloud_particles_distribution_std=cloud_number_densities_for_species.attrs[
                    "log10_particle_distribution_standard_deviation"
                ],
                cloud_particles_radii_bin_widths=cloud_crosssections_for_species.particle_radius_bin_widths.to_numpy(),
                cloud_particles_radii=cloud_crosssections_for_species.particle_radius.to_numpy(),
                clouds_absorption_opacities=cloud_crosssections_for_species.cloud_absorption_opacities.to_numpy(),
                clouds_scattering_opacities=cloud_crosssections_for_species.cloud_scattering_opacities.to_numpy(),
                clouds_particles_asymmetry_parameters=cloud_crosssections_for_species.cloud_scattering_asymmetry_parameters.to_numpy(),
            )

            cloud_absorption_dataarray: DataArrayWithDimensions[
                "pressure wavelength"
            ] = xr.DataArray(
                data=np.array(cloud_absorption_coefficients),
                dims=("pressure", "wavelength"),
                coords={
                    "pressure": cloud_number_densities_for_species.pressure,
                    "wavelength": cloud_crosssections_for_species.wavelength,
                },
            ).interp(wavelength=data_wavelengths_in_cm)

            cloud_optical_depths: DataArrayWithDimensions["pressure wavelength"] = (
                attenuation_coefficients_to_optical_depths(
                    cloud_absorption_dataarray, path_lengths_in_cm
                )
            )

            cloud_optical_depths_by_species_list.append(
                cloud_optical_depths.expand_dims(species=[cloud_species]).transpose(
                    "wavelength", "pressure", "species"
                )
            )
            cloud_species_names.append(cloud_species)

    if forward_model_has_clouds and len(cloud_optical_depths_by_species_list) > 0:
        cloud_optical_depths_by_species: DataArrayWithDimensions[
            "wavelength pressure species"
        ] = xr.concat(cloud_optical_depths_by_species_list, dim="species")

        all_optical_depths_by_species: DataArrayWithDimensions[
            "species wavelength pressure"
        ] = xr.concat(
            [gas_optical_depths_by_species, cloud_optical_depths_by_species],
            dim="species",
        )
    else:
        all_optical_depths_by_species: DataArrayWithDimensions[
            "species wavelength pressure"
        ] = gas_optical_depths_by_species

    cumulative_optical_depth_at_pressure: DataArrayWithDimensions[
        "wavelength pressure"
    ] = all_optical_depths_by_species.sum("species").cumsum("pressure")

    total_extinction_in_vertical_column: DataArrayWithDimensions[
        "wavelength pressure"
    ] = np.exp(-cumulative_optical_depth_at_pressure)

    contribution_function_by_species: DataArrayWithDimensions[
        "wavelength pressure species"
    ] = (
        thermal_intensity_by_layer
        * all_optical_depths_by_species
        * total_extinction_in_vertical_column
    )

    return contribution_function_by_species
