from collections.abc import Callable
from dataclasses import asdict, astuple
from pathlib import Path
from time import time
from typing import Final

import numpy as np
import xarray as xr
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float

from potluck.basic_types import (
    DataArrayWithDimensions,
    DatasetWithDimensions,
    NonnegativeValue,
    NormalizedValue,
    TemperatureValue,
)
from potluck.opacities.compile_crosssection_data import curate_gas_crosssection_catalog
from potluck.temperature.compile_thermal_structure import (
    compile_thermal_structure_for_forward_model,
)
from potluck.vertical.compile_vertical_structure import (
    ForwardModelXarrayInputs,
    compile_vertical_structure_for_forward_model,
)
from potluck.constants_and_conversions import MICRONS_TO_CM
from potluck.input_structs import UserForwardModelInputs
from potluck.material.absorbing.from_crosssections import (
    attenuation_coefficients_to_optical_depths,
    crosssections_to_attenuation_coefficients,
)
from potluck.material.scattering.rayleigh import (
    calculate_rayleigh_scattering_crosssections_by_species,
)
from potluck.material.two_stream import (
    compile_composite_two_stream_parameters,
    compile_composite_two_stream_parameters_with_gas_and_material_clouds,
    compile_composite_two_stream_parameters_with_gas_and_power_law_clouds,
    compile_composite_two_stream_parameters_with_gas_only,
    compile_composite_two_stream_parameters_with_gas_power_law_and_grey_clouds,
    compile_composite_two_stream_parameters_with_gas_power_law_and_grey_clouds_with_wavelength_dependent_scattering,
)
from potluck.material.types import TwoStreamParameters
from potluck.radiative_transfer.RT_exact_emission import exact_emission_flux
from potluck.radiative_transfer.RT_in_transmission import (
    calculate_transmission_spectrum,
)
from potluck.radiative_transfer.RT_one_stream import (
    OneStreamRTInputs,
    calculate_spectral_intensity_at_surface,
)
from potluck.radiative_transfer.RT_Rooney2024_jax import RT_Rooney2024_SH2
from potluck.radiative_transfer.RT_Toon1989_jax import RT_Toon1989, RTToon1989Inputs
from potluck.spectrum.bin import resample_spectral_quantity_to_new_wavelengths
from potluck.temperature.effective_temperature import calculate_effective_temperature
from potluck.xarray_functional_wrappers import XarrayOutputs

current_directory: Path = Path(__file__).parent

# TODO: This module (calculate_RT.py) should probably be resorted into the model_builders directory.

STREAM_COSINE_ANGLES: Final[Float[Array, " cosine_angle"]] = jnp.array(
    [
        0.0446339553,
        0.1443662570,
        0.2868247571,
        0.4548133152,
        0.6280678354,
        0.7856915206,
        0.9086763921,
        0.9822200849,
    ],
    dtype=jnp.float64,
)

STREAM_WEIGHTS: Final[Float[Array, " cosine_angle"]] = jnp.array(
    [
        0.0032951914,
        0.0178429027,
        0.0454393195,
        0.0791995995,
        0.1060473494,
        0.1125057995,
        0.0911190236,
        0.0445508044,
    ],
    dtype=jnp.float64,
)

EMISSION_SOLVER: str = "toon1989"

# The scattering solvers a forward model can choose by its "emission_solver"
# attribute. The exact non-scattering solver selected by EMISSION_SOLVER takes
# precedence.
DEFAULT_EMISSION_SOLVER_NAME: str = "Toon1989"
EMISSION_SOLVERS: dict[str, Callable] = {
    "Toon1989": RT_Toon1989,
    "Rooney2024_SH2": RT_Rooney2024_SH2,
}

EXACT_SOLVER_SSA_THRESHOLD: float = 0.5


def should_use_exact_solver(
    single_scattering_albedo: Float[Array | np.ndarray, "wavelength layer"]
    | DataArrayWithDimensions["wavelength pressure"],
) -> bool:
    if EMISSION_SOLVER == "exact_all":
        return True

    if EMISSION_SOLVER != "exact":
        return False

    column_is_non_scattering: bool = bool(
        float(jnp.max(jnp.asarray(single_scattering_albedo)))
        < EXACT_SOLVER_SSA_THRESHOLD
    )

    return column_is_non_scattering


def run_emission_solver(
    *RT_Toon1989_arguments,
    emission_solver_name: str = DEFAULT_EMISSION_SOLVER_NAME,
) -> DataArrayWithDimensions[" wavelength"]:
    single_scattering_albedo: DataArrayWithDimensions["wavelength pressure"] = (
        RT_Toon1989_arguments[3]
    )

    emitted_flux: DataArrayWithDimensions[" wavelength"] = (
        exact_emission_flux(*RT_Toon1989_arguments)
        if should_use_exact_solver(single_scattering_albedo)
        else EMISSION_SOLVERS[emission_solver_name](*RT_Toon1989_arguments)
    )

    return emitted_flux


def run_emission_solver_over_columns(
    thermal_intensity: Float[Array | np.ndarray, "wavelength layer"],
    delta_thermal_intensity: Float[Array | np.ndarray, "wavelength layer"],
    scattering_asymmetry_parameter_by_column: Float[Array, "column wavelength layer"],
    single_scattering_albedo_by_column: Float[Array, "column wavelength layer"],
    optical_depth_by_column: Float[Array, "column wavelength layer"],
    stream_cosine_angles: Float[Array, " cosine_angle"],
    stream_weights: Float[Array, " cosine_angle"],
    emission_solver_name: str = DEFAULT_EMISSION_SOLVER_NAME,
) -> Float[Array, "column wavelength"]:
    emitted_fluxes_by_column: list[Float[Array, " wavelength"]] = []

    for (
        scattering_asymmetry_parameter,
        single_scattering_albedo,
        optical_depth,
    ) in zip(
        scattering_asymmetry_parameter_by_column,
        single_scattering_albedo_by_column,
        optical_depth_by_column,
    ):
        emission_solver: Callable = (
            exact_emission_flux
            if should_use_exact_solver(single_scattering_albedo)
            else EMISSION_SOLVERS[emission_solver_name]
        )

        emitted_fluxes_by_column.append(
            jnp.asarray(
                emission_solver(
                    thermal_intensity,
                    delta_thermal_intensity,
                    scattering_asymmetry_parameter,
                    single_scattering_albedo,
                    optical_depth,
                    stream_cosine_angles,
                    stream_weights,
                )
            )
        )

    return jnp.stack(emitted_fluxes_by_column)


# TODO: update with datatree input approach
def calculate_observed_fluxes(
    user_forward_model_inputs: UserForwardModelInputs,
    precalculated_crosssection_catalog: DatasetWithDimensions["wavelength pressure"]
    | None = None,
) -> XarrayOutputs:
    compiled_vertical_dataset: ForwardModelXarrayInputs = (
        compile_vertical_structure_for_forward_model(
            user_vertical_inputs=user_forward_model_inputs.vertical_inputs
        )
    )
    vertical_structure_dataset_by_level: DatasetWithDimensions["species pressure"] = (
        compiled_vertical_dataset.by_level
    )
    vertical_structure_dataset_by_layer: DatasetWithDimensions["species pressure"] = (
        compiled_vertical_dataset.by_layer
    )

    temperatures_by_level: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_dataset_by_level.temperature
    )

    pressures_by_layer: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_dataset_by_layer.pressure
    )

    number_densities_by_layer: DataArrayWithDimensions["species pressure"] = (
        vertical_structure_dataset_by_layer.number_density
    )

    if precalculated_crosssection_catalog is None:
        temperatures_by_layer: DataArrayWithDimensions[" pressure"] = (
            vertical_structure_dataset_by_layer.temperature
        )

        species_present_in_model: list[str] = number_densities_by_layer.species.values

        gas_crosssection_catalog_interpolated_to_model: DatasetWithDimensions[
            "wavelength pressure"
        ] = curate_gas_crosssection_catalog(
            crosssection_catalog=user_forward_model_inputs.gas_crosssection_catalog,
            temperatures_by_layer=temperatures_by_layer,
            pressures_by_layer=pressures_by_layer,
            species_present_in_model=species_present_in_model,
        )

    else:
        gas_crosssection_catalog_interpolated_to_model: DatasetWithDimensions[
            "wavelength pressure"
        ] = precalculated_crosssection_catalog

    model_wavelengths_in_microns: DataArrayWithDimensions[" wavelength"] = (
        gas_crosssection_catalog_interpolated_to_model.wavelength
    )
    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = (
        model_wavelengths_in_microns * MICRONS_TO_CM
    )

    thermal_intensities_by_layer: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            pressures_by_layer=pressures_by_layer,
            model_wavelengths_in_microns=model_wavelengths_in_microns,
        )
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        user_forward_model_inputs.path_lengths_by_layer
    )

    two_stream_parameters: TwoStreamParameters = (
        compile_composite_two_stream_parameters(
            wavelengths_in_cm=model_wavelengths_in_cm,
            crosssections=gas_crosssection_catalog_interpolated_to_model,
            number_density=number_densities_by_layer,
            path_lengths=path_lengths_in_cm,
        )
    )

    RT_Toon1989_inputs: RTToon1989Inputs = RTToon1989Inputs(
        thermal_intensity=thermal_intensities_by_layer.thermal_intensity,
        delta_thermal_intensity=thermal_intensities_by_layer.delta_thermal_intensity,
        **asdict(two_stream_parameters),
    )

    emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        run_emission_solver(*astuple(RT_Toon1989_inputs))
    )

    cumulative_optical_depth: DataArrayWithDimensions["wavelength pressure"] = (
        RT_Toon1989_inputs.optical_depth.cumulative("pressure").sum()
    )

    onestream_inputs: OneStreamRTInputs = OneStreamRTInputs(
        thermal_intensity=thermal_intensities_by_layer.thermal_intensity,
        cumulative_optical_depth_by_layer=cumulative_optical_depth,
    )

    emitted_onestream_flux: DataArrayWithDimensions[" wavelength"] = (
        calculate_spectral_intensity_at_surface(*astuple(onestream_inputs))
    )

    transmission_flux: DataArrayWithDimensions[" wavelength"] = (
        calculate_transmission_spectrum(
            RT_Toon1989_inputs.optical_depth,
            path_lengths_in_cm,
            user_forward_model_inputs.stellar_radius_in_cm,
            user_forward_model_inputs.vertical_inputs.planet_radius_in_cm,
        )
    )

    observed_onestream_flux: DataArrayWithDimensions[" wavelength"] = (
        emitted_onestream_flux
        * (
            user_forward_model_inputs.vertical_inputs.planet_radius_in_cm
            / user_forward_model_inputs.distance_to_system_in_cm
        )
        ** 2
    ).rename("observed_onestream_flux")

    observed_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        emitted_twostream_flux
        * (
            user_forward_model_inputs.vertical_inputs.planet_radius_in_cm
            / user_forward_model_inputs.distance_to_system_in_cm
        )
        ** 2
    ).rename("observed_twostream_flux")

    return {
        "observed_onestream_flux": observed_onestream_flux,
        "observed_twostream_flux": observed_twostream_flux,
        "transmission_flux": transmission_flux,
    }


def calculate_observed_transmission_spectrum(
    forward_model_inputs: xr.DataTree,
) -> XarrayOutputs:
    atmospheric_structure_by_layer: xr.DataTree = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]

    vertical_structure_by_layer: xr.DataTree = atmospheric_structure_by_layer[
        "vertical_structure"
    ]

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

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
    ] = gas_crosssection_catalog.to_array(dim="species", name="crosssections")

    absorption_coefficients: DataArrayWithDimensions["wavelength pressure species"] = (
        crosssections_to_attenuation_coefficients(
            gas_crosssection_catalog_as_dataarray, number_densities_by_layer
        )
    )

    optical_depth: DataArrayWithDimensions["species wavelength pressure"] = (
        attenuation_coefficients_to_optical_depths(
            absorption_coefficients, path_lengths_in_cm
        )
    )

    rayleigh_scattering_crosssections: DataArrayWithDimensions["species wavelength"] = (
        calculate_rayleigh_scattering_crosssections_by_species(
            gas_crosssection_catalog.wavelength,
            list(number_densities_by_layer.species.values),
        )
    )

    rayleigh_scattering_optical_depth_by_layer: DataArrayWithDimensions[
        "wavelength pressure"
    ] = (rayleigh_scattering_crosssections * number_densities_by_layer).sum(
        "species"
    ) * path_lengths_in_cm

    optical_depth_by_layer: DataArrayWithDimensions["wavelength pressure"] = (
        optical_depth.sum("species") + rayleigh_scattering_optical_depth_by_layer
    )

    transmission_flux: DataArrayWithDimensions[" wavelength"] = (
        calculate_transmission_spectrum(
            optical_depth_by_layer,
            path_lengths_in_cm,
            forward_model_inputs["observable_parameters"].stellar_radius,
            vertical_structure_by_layer.planet_radius,
        )
    )

    return transmission_flux


def compile_custom_model_metrics(
    forward_model_inputs: xr.DataTree,
    emission_flux: DataArrayWithDimensions[" wavelength"],
) -> dict[str, float]:

    # TODO: check comment. here we'll pull the C/O ratio, metallicity, and effective temperature
    atmospheric_structure_by_layer: xr.DataTree = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]

    gas_number_densities_by_layer: xr.DataTree = atmospheric_structure_by_layer[
        "gas_number_densities"
    ]

    # TODO: check comment. C/O ratio and metallicity are stored as attributes on the gas number densities dataset
    C_to_O_ratio: NonnegativeValue = gas_number_densities_by_layer.attrs["c_to_o"]
    metallicity: float = gas_number_densities_by_layer.attrs["metallicity"]

    start_time: float = time()
    effective_temperature_in_K: TemperatureValue = calculate_effective_temperature(
        emitted_fluxes=emission_flux
    )
    end_time: float = time()
    print(f"Time to calculate effective temperature: {end_time - start_time}")

    return {
        "C_to_O_ratio": C_to_O_ratio,
        "metallicity": metallicity,
        "effective_temperature_in_K": effective_temperature_in_K,
    }


def calculate_observed_fluxes_with_material_clouds_via_two_stream(
    forward_model_inputs: xr.DataTree,
) -> DataArrayWithDimensions[" wavelength"]:
    start_time: float = time()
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
    ] = gas_crosssection_catalog.to_array(dim="species", name="crosssections")

    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = (
        gas_crosssection_catalog.wavelength
    )
    end_time: float = time()
    print(
        f"Calculate_observed_fluxes... Crosssection compilation took {end_time - start_time} seconds"
    )

    start_time: float = time()
    thermal_intensities: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            model_wavelengths_in_cm=model_wavelengths_in_cm,
        )
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

    material_cloud_profiles: DatasetWithDimensions[" pressure"] = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]["cloud_number_densities"].to_dataset()

    areal_filling_fractions: list[NonnegativeValue] = [
        cloud_profile.attrs["areal_filling_fraction"]
        for cloud_profile in material_cloud_profiles.data_vars.values()
    ]

    assumed_uniform_areal_filling_fraction: NormalizedValue = areal_filling_fractions[0]
    end_time: float = time()
    print(
        f"Calculate_observed_fluxes... Thermal structure compilation and cloud fraction unpacking took {end_time - start_time} seconds"
    )

    start_time: float = time()
    # TODO: this sort of logic could be isolated to facilitate a more general "multi-column" model.
    clear_two_stream_parameters, cloudy_two_stream_parameters = (
        compile_composite_two_stream_parameters_with_gas_and_material_clouds(
            wavelengths_in_cm=model_wavelengths_in_cm,
            gas_crosssections=gas_crosssection_catalog_as_dataarray,
            gas_number_density=number_densities_by_layer,
            cloud_crosssections=forward_model_inputs["reference_data"][
                "cloud_crosssection_catalog"
            ],
            cloud_number_densities=atmospheric_structure_by_layer[
                "cloud_number_densities"
            ],
            path_lengths=path_lengths_in_cm,
        )
    )
    end_time: float = time()
    print(
        f"Calculate_observed_fluxes... Two-stream parameter compilation took {end_time - start_time} seconds"
    )

    start_time: float = time()
    batched_scattering_asymmetry_parameters: Float[Array, "column wavelength layer"] = (
        jnp.stack(
            [
                clear_two_stream_parameters.scattering_asymmetry_parameter.values,
                cloudy_two_stream_parameters.scattering_asymmetry_parameter.values,
            ]
        )
    )
    batched_single_scattering_albedo: Float[Array, "column wavelength layer"] = (
        jnp.stack(
            [
                clear_two_stream_parameters.single_scattering_albedo.values,
                cloudy_two_stream_parameters.single_scattering_albedo.values,
            ]
        )
    )
    batched_optical_depth: Float[Array, "column wavelength layer"] = jnp.stack(
        [
            clear_two_stream_parameters.optical_depth.values,
            cloudy_two_stream_parameters.optical_depth.values,
        ]
    )

    batched_RT_function: Callable = run_emission_solver_over_columns
    end_time: float = time()
    print(f"RT pre-setup took {end_time - start_time} seconds")

    start_time: float = time()
    clear_emitted_twostream_flux, cloudy_emitted_twostream_flux = batched_RT_function(
        thermal_intensities.thermal_intensity_by_layer.values,
        thermal_intensities.delta_thermal_intensity_by_layer.values,
        batched_scattering_asymmetry_parameters,
        batched_single_scattering_albedo,
        batched_optical_depth,
        STREAM_COSINE_ANGLES,
        STREAM_WEIGHTS,
        emission_solver_name=forward_model_inputs.attrs.get(
            "emission_solver", DEFAULT_EMISSION_SOLVER_NAME
        ),
    )
    end_time: float = time()
    print(f"RT calculation took {end_time - start_time} seconds")

    start_time: float = time()
    combined_emitted_flux: Float[Array, " wavelength"] = (
        assumed_uniform_areal_filling_fraction * cloudy_emitted_twostream_flux
    ) + ((1.0 - assumed_uniform_areal_filling_fraction) * clear_emitted_twostream_flux)

    emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = xr.DataArray(
        data=combined_emitted_flux,
        dims=("wavelength",),
        coords={"wavelength": model_wavelengths_in_cm},
        attrs={
            "units": "erg/s/cm^2/cm",
            "areal_filling_fraction": assumed_uniform_areal_filling_fraction,
        },
        name="emitted_twostream_flux",
    )

    custom_model_metrics = compile_custom_model_metrics(
        forward_model_inputs=forward_model_inputs, emission_flux=emitted_twostream_flux
    )

    observed_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        (
            emitted_twostream_flux
            * (
                vertical_structure_by_layer.planet_radius
                / forward_model_inputs["observable_parameters"].distance_to_system
            )
            ** 2
        )
        .rename("observed_twostream_flux")
        .assign_attrs(**custom_model_metrics)
    )

    end_time: float = time()
    print(f"Rest of calculated_observed_fluxes... took {end_time - start_time} seconds")

    return observed_twostream_flux


def calculate_observed_fluxes_with_full_and_patchy_material_clouds_via_two_stream(
    forward_model_inputs: xr.DataTree,
) -> DataArrayWithDimensions[" wavelength"]:
    start_time: float = time()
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
    ] = gas_crosssection_catalog.to_array(dim="species", name="crosssections")

    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = (
        gas_crosssection_catalog.wavelength
    )
    end_time: float = time()
    print(
        f"Calculate_observed_fluxes... Crosssection compilation took {end_time - start_time} seconds"
    )

    start_time: float = time()
    thermal_intensities: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            model_wavelengths_in_cm=model_wavelengths_in_cm,
        )
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

    all_cloud_number_densities: DatasetWithDimensions[" pressure"] = (
        atmospheric_structure_by_layer["cloud_number_densities"].to_dataset()
    )

    all_cloud_crosssection_catalog: xr.DataTree = forward_model_inputs[
        "reference_data"
    ]["cloud_crosssection_catalog"]

    full_coverage_species: list[str] = []
    patchy_species: list[str] = []
    patchy_filling_fraction: NormalizedValue = 0.0

    for (
        cloud_species_name,
        cloud_profile,
    ) in all_cloud_number_densities.data_vars.items():
        filling_fraction: float = cloud_profile.attrs["areal_filling_fraction"]
        if filling_fraction >= 1.0:
            full_coverage_species.append(cloud_species_name)
        else:
            patchy_species.append(cloud_species_name)
            patchy_filling_fraction = filling_fraction

    end_time: float = time()
    print(
        f"Calculate_observed_fluxes... Thermal structure compilation and cloud fraction unpacking took {end_time - start_time} seconds"
    )

    start_time: float = time()
    full_coverage_cloud_number_densities: DatasetWithDimensions[" pressure"] = (
        all_cloud_number_densities[full_coverage_species]
    )
    full_coverage_cloud_crosssections: xr.DataTree = xr.DataTree(
        name="cloud_crosssection_catalog",
        children={
            species: all_cloud_crosssection_catalog[species]
            for species in full_coverage_species
        },
    )

    _, partly_cloudy_two_stream_parameters = (
        compile_composite_two_stream_parameters_with_gas_and_material_clouds(
            wavelengths_in_cm=model_wavelengths_in_cm,
            gas_crosssections=gas_crosssection_catalog_as_dataarray,
            gas_number_density=number_densities_by_layer,
            cloud_crosssections=full_coverage_cloud_crosssections,
            cloud_number_densities=full_coverage_cloud_number_densities,
            path_lengths=path_lengths_in_cm,
        )
    )

    _, fully_cloudy_two_stream_parameters = (
        compile_composite_two_stream_parameters_with_gas_and_material_clouds(
            wavelengths_in_cm=model_wavelengths_in_cm,
            gas_crosssections=gas_crosssection_catalog_as_dataarray,
            gas_number_density=number_densities_by_layer,
            cloud_crosssections=all_cloud_crosssection_catalog,
            cloud_number_densities=all_cloud_number_densities,
            path_lengths=path_lengths_in_cm,
        )
    )
    end_time: float = time()
    print(
        f"Calculate_observed_fluxes... Two-stream parameter compilation took {end_time - start_time} seconds"
    )

    start_time: float = time()
    batched_scattering_asymmetry_parameters: Float[Array, "column wavelength layer"] = (
        jnp.stack(
            [
                partly_cloudy_two_stream_parameters.scattering_asymmetry_parameter.values,
                fully_cloudy_two_stream_parameters.scattering_asymmetry_parameter.values,
            ]
        )
    )
    batched_single_scattering_albedo: Float[Array, "column wavelength layer"] = (
        jnp.stack(
            [
                partly_cloudy_two_stream_parameters.single_scattering_albedo.values,
                fully_cloudy_two_stream_parameters.single_scattering_albedo.values,
            ]
        )
    )
    batched_optical_depth: Float[Array, "column wavelength layer"] = jnp.stack(
        [
            partly_cloudy_two_stream_parameters.optical_depth.values,
            fully_cloudy_two_stream_parameters.optical_depth.values,
        ]
    )

    batched_RT_function: Callable = run_emission_solver_over_columns
    end_time: float = time()
    print(f"RT pre-setup took {end_time - start_time} seconds")

    start_time: float = time()
    partly_cloudy_emitted_flux, fully_cloudy_emitted_flux = batched_RT_function(
        thermal_intensities.thermal_intensity_by_layer.values,
        thermal_intensities.delta_thermal_intensity_by_layer.values,
        batched_scattering_asymmetry_parameters,
        batched_single_scattering_albedo,
        batched_optical_depth,
        STREAM_COSINE_ANGLES,
        STREAM_WEIGHTS,
        emission_solver_name=forward_model_inputs.attrs.get(
            "emission_solver", DEFAULT_EMISSION_SOLVER_NAME
        ),
    )
    end_time: float = time()
    print(f"RT calculation took {end_time - start_time} seconds")

    start_time: float = time()
    combined_emitted_flux: Float[Array, " wavelength"] = (
        patchy_filling_fraction * fully_cloudy_emitted_flux
    ) + ((1.0 - patchy_filling_fraction) * partly_cloudy_emitted_flux)

    emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = xr.DataArray(
        data=combined_emitted_flux,
        dims=("wavelength",),
        coords={"wavelength": model_wavelengths_in_cm},
        attrs={
            "units": "erg/s/cm^2/cm",
            "areal_filling_fraction": patchy_filling_fraction,
        },
        name="emitted_twostream_flux",
    )

    custom_model_metrics = compile_custom_model_metrics(
        forward_model_inputs=forward_model_inputs, emission_flux=emitted_twostream_flux
    )

    observed_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        (
            emitted_twostream_flux
            * (
                vertical_structure_by_layer.planet_radius
                / forward_model_inputs["observable_parameters"].distance_to_system
            )
            ** 2
        )
        .rename("observed_twostream_flux")
        .assign_attrs(**custom_model_metrics)
    )

    end_time: float = time()
    print(f"Rest of calculated_observed_fluxes... took {end_time - start_time} seconds")

    return observed_twostream_flux


def calculate_observed_fluxes_with_power_law_clouds_via_two_stream_previous(
    forward_model_inputs: xr.DataTree,
) -> DataArrayWithDimensions[" wavelength"]:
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
    ] = gas_crosssection_catalog.to_array(dim="species", name="crosssections")

    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = (
        gas_crosssection_catalog.wavelength
    )

    thermal_intensities: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            model_wavelengths_in_cm=model_wavelengths_in_cm,
        )
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

    power_law_cloud_profiles: DatasetWithDimensions[" pressure"] = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]["cloud_reference_optical_depths"].to_dataset()

    areal_filling_fractions: list[NonnegativeValue] = [
        cloud_profile.attrs["areal_filling_fraction"]
        for cloud_profile in power_law_cloud_profiles.data_vars.values()
    ]

    # for now, areal_filling_fractions must be the same for all clouds
    # number_of_distinct_filling_fractions: int = len(set(areal_filling_fractions))

    # if number_of_distinct_filling_fractions > 1:
    #    raise NotImplementedError(
    #        "areal_filling_fraction must be the same for all clouds ",
    #        "(the code to handle this is not yet implemented)",
    #    )

    assumed_uniform_areal_filling_fraction: NormalizedValue = areal_filling_fractions[0]

    # TODO: there is probably a way to extend "set_result_name_and_units" so we can remove the tuple/class-like return structures
    clear_two_stream_parameters, cloudy_two_stream_parameters = (
        compile_composite_two_stream_parameters_with_gas_and_power_law_clouds(
            wavelengths_in_cm=model_wavelengths_in_cm,
            gas_crosssections=gas_crosssection_catalog_as_dataarray,
            gas_number_density=number_densities_by_layer,
            path_lengths=path_lengths_in_cm,
            power_law_cloud_profiles=power_law_cloud_profiles,
            return_clear_two_stream_parameters=True,
        )
    )

    cloudy_RT_Toon1989_inputs: RTToon1989Inputs = RTToon1989Inputs(
        thermal_intensity=thermal_intensities.thermal_intensity_by_layer,
        delta_thermal_intensity=thermal_intensities.delta_thermal_intensity_by_layer,
        **asdict(cloudy_two_stream_parameters),
    )

    cloudy_emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        run_emission_solver(
            *astuple(cloudy_RT_Toon1989_inputs),
            emission_solver_name=forward_model_inputs.attrs.get(
                "emission_solver", DEFAULT_EMISSION_SOLVER_NAME
            ),
        )
    )

    clear_RT_Toon1989_inputs: RTToon1989Inputs = RTToon1989Inputs(
        thermal_intensity=thermal_intensities.thermal_intensity_by_layer,
        delta_thermal_intensity=thermal_intensities.delta_thermal_intensity_by_layer,
        **asdict(clear_two_stream_parameters),
    )

    clear_emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        run_emission_solver(
            *astuple(clear_RT_Toon1989_inputs),
            emission_solver_name=forward_model_inputs.attrs.get(
                "emission_solver", DEFAULT_EMISSION_SOLVER_NAME
            ),
        )
    )

    emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        assumed_uniform_areal_filling_fraction * cloudy_emitted_twostream_flux
        + (1 - assumed_uniform_areal_filling_fraction) * clear_emitted_twostream_flux
    ).rename("emitted_twostream_flux")

    custom_model_metrics: dict[str, float] = compile_custom_model_metrics(
        forward_model_inputs=forward_model_inputs, emission_flux=emitted_twostream_flux
    )

    observed_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        (
            emitted_twostream_flux
            * (
                vertical_structure_by_layer.planet_radius
                / forward_model_inputs["observable_parameters"].distance_to_system
            )
            ** 2
        )
        .rename("observed_twostream_flux")
        .assign_attrs(**custom_model_metrics)
    )

    return observed_twostream_flux


def calculate_observed_fluxes_with_power_law_clouds_via_two_stream(
    forward_model_inputs: xr.DataTree,
) -> DataArrayWithDimensions[" wavelength"]:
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
    ] = gas_crosssection_catalog.to_array(dim="species", name="crosssections")

    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = (
        gas_crosssection_catalog.wavelength
    )

    thermal_intensities: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            model_wavelengths_in_cm=model_wavelengths_in_cm,
        )
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

    power_law_cloud_profiles: DatasetWithDimensions[" pressure"] = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]["cloud_reference_optical_depths"].to_dataset()

    areal_filling_fractions: list[NonnegativeValue] = [
        cloud_profile.attrs["areal_filling_fraction"]
        for cloud_profile in power_law_cloud_profiles.data_vars.values()
    ]

    assumed_uniform_areal_filling_fraction: NormalizedValue = areal_filling_fractions[0]

    # TODO: this sort of logic could be isolated to facilitate a more general "multi-column" model.
    clear_two_stream_parameters, cloudy_two_stream_parameters = (
        compile_composite_two_stream_parameters_with_gas_power_law_and_grey_clouds(
            wavelengths_in_cm=model_wavelengths_in_cm,
            gas_crosssections=gas_crosssection_catalog_as_dataarray,
            gas_number_density=number_densities_by_layer,
            path_lengths=path_lengths_in_cm,
            power_law_cloud_profiles=power_law_cloud_profiles,
            # return_clear_two_stream_parameters=True,
        )
    )

    batched_scattering_asymmetry_parameters: Float[Array, "column wavelength layer"] = (
        jnp.stack(
            [
                clear_two_stream_parameters.scattering_asymmetry_parameter.values,
                cloudy_two_stream_parameters.scattering_asymmetry_parameter.values,
            ]
        )
    )
    batched_single_scattering_albedo: Float[Array, "column wavelength layer"] = (
        jnp.stack(
            [
                clear_two_stream_parameters.single_scattering_albedo.values,
                cloudy_two_stream_parameters.single_scattering_albedo.values,
            ]
        )
    )
    batched_optical_depth: Float[Array, "column wavelength layer"] = jnp.stack(
        [
            clear_two_stream_parameters.optical_depth.values,
            cloudy_two_stream_parameters.optical_depth.values,
        ]
    )

    batched_RT_function: Callable = run_emission_solver_over_columns

    clear_emitted_twostream_flux, cloudy_emitted_twostream_flux = batched_RT_function(
        thermal_intensities.thermal_intensity_by_layer.values,
        thermal_intensities.delta_thermal_intensity_by_layer.values,
        batched_scattering_asymmetry_parameters,
        batched_single_scattering_albedo,
        batched_optical_depth,
        STREAM_COSINE_ANGLES,
        STREAM_WEIGHTS,
        emission_solver_name=forward_model_inputs.attrs.get(
            "emission_solver", DEFAULT_EMISSION_SOLVER_NAME
        ),
    )

    combined_emitted_flux: Float[Array, " wavelength"] = (
        assumed_uniform_areal_filling_fraction * cloudy_emitted_twostream_flux
    ) + ((1.0 - assumed_uniform_areal_filling_fraction) * clear_emitted_twostream_flux)

    emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = xr.DataArray(
        data=combined_emitted_flux,
        dims=("wavelength",),
        coords={"wavelength": model_wavelengths_in_cm},
        attrs={
            "units": "erg/s/cm^2/cm",
            "areal_filling_fraction": assumed_uniform_areal_filling_fraction,
        },
        name="emitted_twostream_flux",
    )

    custom_model_metrics = compile_custom_model_metrics(
        forward_model_inputs=forward_model_inputs, emission_flux=emitted_twostream_flux
    )

    observed_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        (
            emitted_twostream_flux
            * (
                vertical_structure_by_layer.planet_radius
                / forward_model_inputs["observable_parameters"].distance_to_system
            )
            ** 2
        )
        .rename("observed_twostream_flux")
        .assign_attrs(**custom_model_metrics)
    )

    return observed_twostream_flux


def calculate_emitted_fluxes_without_clouds_via_two_stream(
    forward_model_inputs: xr.DataTree,
) -> DataArrayWithDimensions[" wavelength"]:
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
    ] = gas_crosssection_catalog.to_array(dim="species", name="crosssections")

    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = (
        gas_crosssection_catalog.wavelength
    )

    thermal_intensities: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            model_wavelengths_in_cm=model_wavelengths_in_cm,
        )
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

    # TODO: there is probably a way to extend "set_result_name_and_units" so we can remove the tuple/class-like return structures
    two_stream_parameters: TwoStreamParameters = (
        compile_composite_two_stream_parameters_with_gas_only(
            wavelengths_in_cm=model_wavelengths_in_cm,
            gas_crosssections=gas_crosssection_catalog_as_dataarray,
            gas_number_density=number_densities_by_layer,
            path_lengths=path_lengths_in_cm,
        )
    )

    RT_Toon1989_inputs: RTToon1989Inputs = RTToon1989Inputs(
        thermal_intensity=thermal_intensities.thermal_intensity_by_layer,
        delta_thermal_intensity=thermal_intensities.delta_thermal_intensity_by_layer,
        **asdict(two_stream_parameters),
    )

    emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        run_emission_solver(
            *astuple(RT_Toon1989_inputs),
            emission_solver_name=forward_model_inputs.attrs.get(
                "emission_solver", DEFAULT_EMISSION_SOLVER_NAME
            ),
        ).rename("emitted_twostream_flux")
    )

    return emitted_twostream_flux


def calculate_observed_fluxes_without_clouds_via_two_stream(
    forward_model_inputs: xr.DataTree,
) -> DataArrayWithDimensions[" wavelength"]:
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
    ] = gas_crosssection_catalog.to_array(dim="species", name="crosssections")

    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = (
        gas_crosssection_catalog.wavelength
    )

    thermal_intensities: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            model_wavelengths_in_cm=model_wavelengths_in_cm,
        )
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

    # TODO: there is probably a way to extend "set_result_name_and_units" so we can remove the tuple/class-like return structures
    two_stream_parameters: TwoStreamParameters = (
        compile_composite_two_stream_parameters_with_gas_only(
            wavelengths_in_cm=model_wavelengths_in_cm,
            gas_crosssections=gas_crosssection_catalog_as_dataarray,
            gas_number_density=number_densities_by_layer,
            path_lengths=path_lengths_in_cm,
        )
    )

    # two_stream_parameters_as_dataset: xr.Dataset = xr.merge(
    #    [
    #        two_stream_parameters.scattering_asymmetry_parameter,
    #        two_stream_parameters.single_scattering_albedo,
    #        two_stream_parameters.optical_depth,
    #    ]
    # )

    # two_stream_parameters_as_dataset.to_netcdf(path="two_stream_parameters.nc")

    RT_Toon1989_inputs: RTToon1989Inputs = RTToon1989Inputs(
        thermal_intensity=thermal_intensities.thermal_intensity_by_layer,
        delta_thermal_intensity=thermal_intensities.delta_thermal_intensity_by_layer,
        **asdict(two_stream_parameters),
    )

    print(f"{RT_Toon1989_inputs=}")

    emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        run_emission_solver(
            *astuple(RT_Toon1989_inputs),
            emission_solver_name=forward_model_inputs.attrs.get(
                "emission_solver", DEFAULT_EMISSION_SOLVER_NAME
            ),
        )
    )

    custom_model_metrics = compile_custom_model_metrics(
        forward_model_inputs=forward_model_inputs, emission_flux=emitted_twostream_flux
    )
    observed_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        (
            emitted_twostream_flux
            * (
                vertical_structure_by_layer.planet_radius
                / forward_model_inputs["observable_parameters"].distance_to_system
            )
            ** 2
        )
        .rename("observed_twostream_flux")
        .assign_attrs(**custom_model_metrics)
    )

    return observed_twostream_flux


def calculate_observed_fluxes_without_clouds_via_one_stream(
    forward_model_inputs: xr.DataTree,
) -> DataArrayWithDimensions[" wavelength"]:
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
    ] = gas_crosssection_catalog.to_array(dim="species", name="crosssections")

    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = (
        gas_crosssection_catalog.wavelength
    )

    thermal_intensities: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            model_wavelengths_in_cm=model_wavelengths_in_cm,
        )
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

    absorption_coefficients: DataArrayWithDimensions["wavelength pressure species"] = (
        crosssections_to_attenuation_coefficients(
            gas_crosssection_catalog_as_dataarray, number_densities_by_layer
        )
    )

    optical_depth: DataArrayWithDimensions["species wavelength pressure"] = (
        attenuation_coefficients_to_optical_depths(
            absorption_coefficients, path_lengths_in_cm
        )
    )

    cumulative_optical_depth_by_layer: DataArrayWithDimensions[
        "wavelength pressure"
    ] = optical_depth.cumulative("pressure").sum().sum("species")

    onestream_inputs: OneStreamRTInputs = OneStreamRTInputs(
        thermal_intensity=thermal_intensities.thermal_intensity_by_layer,
        cumulative_optical_depth_by_layer=cumulative_optical_depth_by_layer,
    )

    emitted_onestream_flux: DataArrayWithDimensions[" wavelength"] = (
        calculate_spectral_intensity_at_surface(*astuple(onestream_inputs))
    )

    observed_onestream_flux: DataArrayWithDimensions[" wavelength"] = (
        emitted_onestream_flux
        * (
            vertical_structure_by_layer.planet_radius
            / forward_model_inputs["observable_parameters"].distance_to_system
        )
        ** 2
    ).rename("observed_onestream_flux")

    return observed_onestream_flux


def resample_observed_fluxes(
    observed_fluxes: dict[str, DataArrayWithDimensions[" wavelength"]],
    reference_model_wavelengths: DataArrayWithDimensions[" wavelength"],
    **resampling_kwargs,
) -> dict[str, DataArrayWithDimensions[" wavelength"]]:
    return {
        observed_flux_name.replace(
            "observed", "resampled"
        ): resample_spectral_quantity_to_new_wavelengths(
            reference_model_wavelengths,
            observed_flux.wavelength,
            observed_flux,
            **resampling_kwargs,
        )
        for observed_flux_name, observed_flux in observed_fluxes.items()
    }


def calculate_observed_fluxes_with_constant_number_density_clouds_via_two_stream(
    forward_model_inputs: xr.DataTree,
) -> DataArrayWithDimensions[" wavelength"]:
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
    ] = gas_crosssection_catalog.to_array(dim="species", name="crosssections")

    model_wavelengths_in_cm: DataArrayWithDimensions[" wavelength"] = (
        gas_crosssection_catalog.wavelength
    )

    thermal_intensities: DatasetWithDimensions["wavelength pressure"] = (
        compile_thermal_structure_for_forward_model(
            temperatures_by_level=temperatures_by_level,
            model_wavelengths_in_cm=model_wavelengths_in_cm,
        )
    )

    path_lengths_in_cm: DataArrayWithDimensions[" pressure"] = (
        vertical_structure_by_layer.path_lengths
    )

    power_law_cloud_profiles: DatasetWithDimensions[" pressure"] = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]["cloud_reference_optical_depths"].to_dataset()

    areal_filling_fractions: list[NonnegativeValue] = [
        cloud_profile.attrs["areal_filling_fraction"]
        for cloud_profile in power_law_cloud_profiles.data_vars.values()
    ]

    assumed_uniform_areal_filling_fraction: NormalizedValue = areal_filling_fractions[0]

    clear_two_stream_parameters, cloudy_two_stream_parameters = (
        compile_composite_two_stream_parameters_with_gas_power_law_and_grey_clouds_with_wavelength_dependent_scattering(
            wavelengths_in_cm=model_wavelengths_in_cm,
            gas_crosssections=gas_crosssection_catalog_as_dataarray,
            gas_number_density=number_densities_by_layer,
            path_lengths=path_lengths_in_cm,
            power_law_cloud_profiles=power_law_cloud_profiles,
        )
    )

    batched_scattering_asymmetry_parameters: Float[Array, "column wavelength layer"] = (
        jnp.stack(
            [
                clear_two_stream_parameters.scattering_asymmetry_parameter.values,
                cloudy_two_stream_parameters.scattering_asymmetry_parameter.values,
            ]
        )
    )
    batched_single_scattering_albedo: Float[Array, "column wavelength layer"] = (
        jnp.stack(
            [
                clear_two_stream_parameters.single_scattering_albedo.values,
                cloudy_two_stream_parameters.single_scattering_albedo.values,
            ]
        )
    )
    batched_optical_depth: Float[Array, "column wavelength layer"] = jnp.stack(
        [
            clear_two_stream_parameters.optical_depth.values,
            cloudy_two_stream_parameters.optical_depth.values,
        ]
    )

    batched_RT_function: Callable = run_emission_solver_over_columns

    clear_emitted_twostream_flux, cloudy_emitted_twostream_flux = batched_RT_function(
        thermal_intensities.thermal_intensity_by_layer.values,
        thermal_intensities.delta_thermal_intensity_by_layer.values,
        batched_scattering_asymmetry_parameters,
        batched_single_scattering_albedo,
        batched_optical_depth,
        STREAM_COSINE_ANGLES,
        STREAM_WEIGHTS,
        emission_solver_name=forward_model_inputs.attrs.get(
            "emission_solver", DEFAULT_EMISSION_SOLVER_NAME
        ),
    )

    combined_emitted_flux: Float[Array, " wavelength"] = (
        assumed_uniform_areal_filling_fraction * cloudy_emitted_twostream_flux
    ) + ((1.0 - assumed_uniform_areal_filling_fraction) * clear_emitted_twostream_flux)

    emitted_twostream_flux: DataArrayWithDimensions[" wavelength"] = xr.DataArray(
        data=combined_emitted_flux,
        dims=("wavelength",),
        coords={"wavelength": model_wavelengths_in_cm},
        attrs={
            "units": "erg/s/cm^2/cm",
            "areal_filling_fraction": assumed_uniform_areal_filling_fraction,
        },
        name="emitted_twostream_flux",
    )

    custom_model_metrics = compile_custom_model_metrics(
        forward_model_inputs=forward_model_inputs, emission_flux=emitted_twostream_flux
    )

    observed_twostream_flux: DataArrayWithDimensions[" wavelength"] = (
        (
            emitted_twostream_flux
            * (
                vertical_structure_by_layer.planet_radius
                / forward_model_inputs["observable_parameters"].distance_to_system
            )
            ** 2
        )
        .rename("observed_twostream_flux")
        .assign_attrs(**custom_model_metrics)
    )

    return observed_twostream_flux
