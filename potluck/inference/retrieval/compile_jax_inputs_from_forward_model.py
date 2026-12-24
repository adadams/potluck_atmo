from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import xarray as xr
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.constants_and_conversions import (
    BAR_TO_BARYE,
    MICRONS_TO_CM,
    PARSEC_TO_CM,
)
from potluck.physics.material.absorbing.collision_induced_absorption_jax import (
    H2CollisionInducedAbsorptionTables,
    load_H2_collision_induced_absorption_tables,
)
from potluck.physics.material.gases.molecular_metrics import H2HE_FILLER_H2_FRACTION
from potluck.physics.radiative_transfer.calculate_RT_jax import (
    JAXCloudStaticInputs,
    JAXDynamicInputs,
    JAXStaticInputs,
)
from potluck.physics.radiative_transfer.RT_Toon1989_jax import (
    STREAM_COSINE_ANGLES,
    STREAM_WEIGHTS,
)


def extract_static_inputs_from_catalog(
    crosssection_catalog: DatasetWithDimensions["pressure temperature wavelength"],
    species_order: Sequence[str],
    filler_species: str = "h2he",
    h2_filler_fraction: float | None = None,
) -> JAXStaticInputs:
    """
    The catalog as a (species, wavelength, temperature, pressure) array, in cm and
    barye, with sorted grids and NaN set to 0 (matching xarray's `skipna`).
    """
    if h2_filler_fraction is None:
        h2_filler_fraction: float = (
            H2HE_FILLER_H2_FRACTION if filler_species == "h2he" else 1.0
        )

    crosssection_catalog_as_dataarray: DataArrayWithDimensions[
        "species wavelength temperature pressure"
    ] = crosssection_catalog[species_order].to_array(
        dim="species", name="crosssections"
    )

    wavelength_units: str = crosssection_catalog_as_dataarray.wavelength.attrs.get(
        "units", ""
    )
    pressure_units: str = crosssection_catalog_as_dataarray.pressure.attrs.get(
        "units", ""
    )

    wavelengths_in_cm: Float[np.ndarray, " wavelength"] = (
        crosssection_catalog_as_dataarray.wavelength.values.astype(np.float64)
    )
    if "micron" in wavelength_units or "um" in wavelength_units.lower():
        wavelengths_in_cm: Float[np.ndarray, " wavelength"] = (
            wavelengths_in_cm * MICRONS_TO_CM
        )

    catalog_pressures: Float[np.ndarray, " catalog_pressure"] = (
        crosssection_catalog_as_dataarray.pressure.values.astype(np.float64)
    )
    if pressure_units.lower().strip() == "bar":
        catalog_pressures: Float[np.ndarray, " catalog_pressure"] = (
            catalog_pressures * BAR_TO_BARYE
        )

    catalog_temperatures: Float[np.ndarray, " catalog_temperature"] = (
        crosssection_catalog_as_dataarray.temperature.values.astype(np.float64)
    )

    temperature_sort_order: Int[np.ndarray, " catalog_temperature"] = np.argsort(
        catalog_temperatures
    )
    pressure_sort_order: Int[np.ndarray, " catalog_pressure"] = np.argsort(
        catalog_pressures
    )

    sorted_crosssection_catalog: Float[
        np.ndarray, "species wavelength catalog_temperature catalog_pressure"
    ] = crosssection_catalog_as_dataarray.transpose(
        "species", "wavelength", "temperature", "pressure"
    ).values.astype(np.float64)
    sorted_crosssection_catalog: Float[
        np.ndarray, "species wavelength catalog_temperature catalog_pressure"
    ] = sorted_crosssection_catalog[:, :, temperature_sort_order, :][
        :, :, :, pressure_sort_order
    ]

    sorted_crosssection_catalog: Float[
        np.ndarray, "species wavelength catalog_temperature catalog_pressure"
    ] = np.nan_to_num(sorted_crosssection_catalog, nan=0.0)

    filler_species_mask: Float[np.ndarray, " species"] = np.zeros(
        len(species_order), dtype=np.float64
    )
    if filler_species in species_order:
        filler_species_mask[species_order.index(filler_species)] = 1.0

    static_inputs: JAXStaticInputs = JAXStaticInputs(
        crosssection_catalog=jnp.array(sorted_crosssection_catalog),
        catalog_temperatures=jnp.array(catalog_temperatures[temperature_sort_order]),
        catalog_pressures=jnp.array(catalog_pressures[pressure_sort_order]),
        wavelengths_in_cm=jnp.array(wavelengths_in_cm),
        stream_cosine_angles=STREAM_COSINE_ANGLES,
        stream_weights=STREAM_WEIGHTS,
        species_order=species_order,
        filler_species=filler_species,
        h2_filler_fraction=h2_filler_fraction,
        filler_species_mask=jnp.array(filler_species_mask),
    )

    return static_inputs


# TODO: docstring (no description yet).
def replace_catalog_filler_with_H2_collision_induced_absorption_tables(
    static_inputs: JAXStaticInputs,
    collision_induced_absorption_reference_filepath: Path,
) -> JAXStaticInputs:
    filler_species_index: int = static_inputs.species_order.index(
        static_inputs.filler_species
    )
    crosssection_catalog_without_filler: Float[
        Array, "species wavelength catalog_temperature catalog_pressure"
    ] = static_inputs.crosssection_catalog.at[filler_species_index].set(0.0)

    H2_collision_induced_absorption_tables: H2CollisionInducedAbsorptionTables = (
        load_H2_collision_induced_absorption_tables(
            collision_induced_absorption_reference_filepath,
            np.asarray(static_inputs.wavelengths_in_cm) / MICRONS_TO_CM,
        )
    )

    static_inputs_with_tables: JAXStaticInputs = replace(
        static_inputs,
        crosssection_catalog=crosssection_catalog_without_filler,
        H2_collision_induced_absorption_tables=H2_collision_induced_absorption_tables,
    )

    return static_inputs_with_tables


def extract_dynamic_inputs_from_datatree(
    forward_model_inputs: xr.DataTree,
    species_order: Sequence[str],
    filler_species: str = "h2he",
) -> JAXDynamicInputs:
    """
    The reference forward model's TP profile, layer pressures, number densities, H-
    product densities, path lengths, radius, and distance.
    """
    temperature_profile: xr.DataTree = forward_model_inputs[
        "temperature_profile_by_level"
    ]

    temperatures_by_level: Float[np.ndarray, " level"] = (
        temperature_profile.temperature.values.astype(np.float64)
    )

    pressures_by_level: Float[np.ndarray, " level"] = (
        temperature_profile.pressure.values.astype(np.float64)
    )
    if temperature_profile.pressure.attrs.get("units", "").lower().strip() == "bar":
        pressures_by_level: Float[np.ndarray, " level"] = (
            pressures_by_level * BAR_TO_BARYE
        )

    vertical_structure: xr.DataTree = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]["vertical_structure"]

    temperatures_by_layer: Float[np.ndarray, " layer"] = (
        vertical_structure.temperatures_by_layer.values.astype(np.float64)
    )

    pressures_by_layer: Float[np.ndarray, " layer"] = (
        vertical_structure.pressures_by_layer.values.astype(np.float64)
    )
    if (
        vertical_structure.pressures_by_layer.attrs.get("units", "").lower().strip()
        == "bar"
    ):
        pressures_by_layer: Float[np.ndarray, " layer"] = (
            pressures_by_layer * BAR_TO_BARYE
        )

    gas_number_densities: DatasetWithDimensions[" pressure"] = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]["gas_number_densities"].to_dataset()

    number_densities_as_dataarray: DataArrayWithDimensions["species pressure"] = (
        gas_number_densities[species_order].to_array(dim="species")
    )
    if (
        "species" in number_densities_as_dataarray.dims
        and number_densities_as_dataarray.dims.index("species") != 0
    ):
        number_densities_as_dataarray: DataArrayWithDimensions["species pressure"] = (
            number_densities_as_dataarray.transpose("species", ...)
        )

    h_minus_number_densities: Float[np.ndarray, "3 layer"] = (
        forward_model_inputs["atmospheric_structure_by_layer"][
            "hminus_number_densities"
        ]
        .to_dataset()[["h", "h-", "e-"]]
        .to_array(dim="species")
        .values.astype(np.float64)
    )

    distance_to_system: DataArrayWithDimensions[""] = forward_model_inputs[
        "observable_parameters"
    ].distance_to_system

    distance_to_system_in_cm: float = float(distance_to_system.values)
    if "parsec" in distance_to_system.attrs.get("units", "").lower():
        distance_to_system_in_cm: float = distance_to_system_in_cm * PARSEC_TO_CM

    dynamic_inputs: JAXDynamicInputs = JAXDynamicInputs(
        temperatures_by_level=jnp.array(temperatures_by_level),
        pressures_by_level=jnp.array(pressures_by_level),
        temperatures_by_layer=jnp.array(temperatures_by_layer),
        pressures_by_layer=jnp.array(pressures_by_layer),
        number_densities=jnp.array(
            number_densities_as_dataarray.values.astype(np.float64)
        ),
        filler_number_densities_by_layer=jnp.array(
            gas_number_densities[filler_species].values.astype(np.float64)
        ),
        path_lengths=jnp.array(
            vertical_structure.path_lengths.values.astype(np.float64)
        ),
        planet_radius_in_cm=jnp.array(float(vertical_structure.planet_radius.values)),
        distance_to_system_in_cm=jnp.array(distance_to_system_in_cm),
        h_minus_number_densities=jnp.array(h_minus_number_densities),
    )

    return dynamic_inputs


def extract_cloud_static_inputs_from_datatree(
    forward_model_inputs: xr.DataTree,
    cloud_species_order: Sequence[str],
) -> JAXCloudStaticInputs:
    """The cloud opacity tables, stacked over species."""
    cloud_static_inputs: JAXCloudStaticInputs = (
        extract_cloud_static_inputs_from_catalog(
            forward_model_inputs["reference_data/cloud_crosssection_catalog"],
            cloud_species_order,
        )
    )

    return cloud_static_inputs


# TODO: docstring
def extract_cloud_static_inputs_from_catalog(
    cloud_crosssection_catalog: xr.DataTree,
    cloud_species_order: Sequence[str],
) -> JAXCloudStaticInputs:
    first_cloud_species_catalog: xr.DataTree = cloud_crosssection_catalog[
        cloud_species_order[0]
    ]

    cloud_wavelengths_in_cm: Float[np.ndarray, " cloud_wavelength"] = (
        first_cloud_species_catalog.wavelength.values.astype(np.float64)
    )
    if (
        "micron"
        in first_cloud_species_catalog.wavelength.attrs.get("units", "").lower()
    ):
        cloud_wavelengths_in_cm: Float[np.ndarray, " cloud_wavelength"] = (
            cloud_wavelengths_in_cm * MICRONS_TO_CM
        )

    def stack_over_cloud_species(
        variable_name: str,
    ) -> Float[Array, "cloud_species particle_radius cloud_wavelength"]:
        return jnp.array(
            np.stack(
                [
                    cloud_crosssection_catalog[cloud_species][
                        variable_name
                    ].values.astype(np.float64)
                    for cloud_species in cloud_species_order
                ],
                axis=0,
            )
        )

    cloud_static_inputs: JAXCloudStaticInputs = JAXCloudStaticInputs(
        cloud_wavelengths_in_cm=jnp.array(cloud_wavelengths_in_cm),
        particle_radii=jnp.array(
            first_cloud_species_catalog.particle_radius.values.astype(np.float64)
        ),
        particle_radius_bin_widths=jnp.array(
            first_cloud_species_catalog.particle_radius_bin_widths.values.astype(
                np.float64
            )
        ),
        cloud_absorption_opacities=stack_over_cloud_species(
            "cloud_absorption_opacities"
        ),
        cloud_scattering_opacities=stack_over_cloud_species(
            "cloud_scattering_opacities"
        ),
        cloud_scattering_asymmetry_parameters=stack_over_cloud_species(
            "cloud_scattering_asymmetry_parameters"
        ),
        cloud_species_order=cloud_species_order,
    )

    return cloud_static_inputs


# TODO: docstring (no description yet).
def extract_temperatures_by_level_from_datatree(
    forward_model_inputs: xr.DataTree,
) -> Float[Array, " level"]:
    temperatures_by_level: Float[Array, " level"] = jnp.array(
        forward_model_inputs["temperature_profile_by_level"].temperature.values.astype(
            np.float64
        )
    )

    return temperatures_by_level


# TODO: docstring (no description yet).
def extract_pressures_by_level_from_datatree(
    forward_model_inputs: xr.DataTree,
) -> Float[Array, " level"]:
    vertical_structure: xr.DataTree = forward_model_inputs[
        "atmospheric_structure_by_layer"
    ]["vertical_structure"]

    pressures_by_level: Float[np.ndarray, " level"] = (
        vertical_structure.pressures_by_level.values.astype(np.float64)
    )
    if "bar" in vertical_structure["pressures_by_level"].attrs.get("units", "").lower():
        pressures_by_level: Float[np.ndarray, " level"] = (
            pressures_by_level * BAR_TO_BARYE
        )

    return jnp.array(pressures_by_level)
