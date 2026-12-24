import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import jax
import msgspec
import numpy as np
import xarray as xr
from jaxtyping import Float

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.constants_and_conversions import (
    BAR_TO_BARYE,
    BOLTZMANN_CONSTANT_IN_CGS,
)
from potluck.physics.material.absorbing.collision_induced_absorption_jax import (
    H2CollisionInducedAbsorptionTables,
    interpolate_binary_absorption_coefficients_to_layers,
    load_H2_collision_induced_absorption_tables,
)

jax.config.update("jax_enable_x64", True)

CATALOG_DIMENSIONS: tuple[str, str, str] = ("pressure", "temperature", "wavelength")


class ReferenceCatalogGridInputs(
    msgspec.Struct, kw_only=True, forbid_unknown_fields=True
):
    reference_filepath: str
    wavelength_range_in_microns: tuple[float, float] | None = None


class LogUniformCatalogGridInputs(
    msgspec.Struct, kw_only=True, forbid_unknown_fields=True
):
    log10_pressure_range_in_bar: tuple[float, float]
    number_of_pressures: int
    temperature_range_in_K: tuple[float, float]
    number_of_temperatures: int
    wavelength_range_in_microns: tuple[float, float]
    resolving_power: float


class CrosssectionComponentInputs(
    msgspec.Struct, kw_only=True, forbid_unknown_fields=True
):
    filepath: str
    variable_name: str | None = None
    selection: dict[str, str] = msgspec.field(default_factory=dict)
    weight: float = 1.0


class SpeciesInputs(msgspec.Struct, kw_only=True, forbid_unknown_fields=True):
    name: str
    components: list[CrosssectionComponentInputs]


class H2FillerCollisionInducedAbsorptionInputs(
    msgspec.Struct, kw_only=True, forbid_unknown_fields=True
):
    reference_filepath: str
    H2_volume_mixing_ratio: float
    species_name: str = "h2he"


class OpacityCatalogAssemblyInputs(
    msgspec.Struct, kw_only=True, forbid_unknown_fields=True
):
    output_filepath: str
    reference_grid: ReferenceCatalogGridInputs | None = None
    log_uniform_grid: LogUniformCatalogGridInputs | None = None
    base_catalog_filepath: str | None = None
    species: list[SpeciesInputs] = msgspec.field(default_factory=list)
    filler_collision_induced_absorption: (
        H2FillerCollisionInducedAbsorptionInputs | None
    ) = None


@dataclass(frozen=True)
class CatalogGrid:
    pressures_in_bar: Float[np.ndarray, " pressure"]
    temperatures_in_K: Float[np.ndarray, " temperature"]
    wavelengths_in_microns: Float[np.ndarray, " wavelength"]


# TODO: docstring
def load_opacity_catalog_assembly_inputs(
    specification_filepath: Path,
) -> OpacityCatalogAssemblyInputs:
    with open(specification_filepath, "rb") as specification_file:
        assembly_inputs: OpacityCatalogAssemblyInputs = msgspec.toml.decode(
            specification_file.read(), type=OpacityCatalogAssemblyInputs
        )

    return assembly_inputs


# TODO: docstring
def resolve_filepath(filepath: str, specification_directory: Path) -> Path:
    resolved_filepath: Path = specification_directory / Path(filepath).expanduser()

    return resolved_filepath


# TODO: docstring
def build_reference_catalog_grid(
    grid_inputs: ReferenceCatalogGridInputs, specification_directory: Path
) -> CatalogGrid:
    with xr.open_dataset(
        resolve_filepath(grid_inputs.reference_filepath, specification_directory)
    ) as reference_catalog:
        wavelengths_in_microns: Float[np.ndarray, " wavelength"] = np.sort(
            reference_catalog.wavelength.to_numpy()
        )
        pressures_in_bar: Float[np.ndarray, " pressure"] = np.sort(
            reference_catalog.pressure.to_numpy()
        )
        temperatures_in_K: Float[np.ndarray, " temperature"] = np.sort(
            reference_catalog.temperature.to_numpy()
        )

    if grid_inputs.wavelength_range_in_microns is not None:
        minimum_wavelength_in_microns, maximum_wavelength_in_microns = (
            grid_inputs.wavelength_range_in_microns
        )
        wavelengths_in_microns: Float[np.ndarray, " wavelength"] = (
            wavelengths_in_microns[
                (wavelengths_in_microns >= minimum_wavelength_in_microns)
                & (wavelengths_in_microns <= maximum_wavelength_in_microns)
            ]
        )

    catalog_grid: CatalogGrid = CatalogGrid(
        pressures_in_bar=pressures_in_bar,
        temperatures_in_K=temperatures_in_K,
        wavelengths_in_microns=wavelengths_in_microns,
    )

    return catalog_grid


# TODO: docstring
def build_log_uniform_catalog_grid(
    grid_inputs: LogUniformCatalogGridInputs,
) -> CatalogGrid:
    minimum_wavelength_in_microns, maximum_wavelength_in_microns = (
        grid_inputs.wavelength_range_in_microns
    )
    number_of_wavelengths: int = (
        int(
            grid_inputs.resolving_power
            * np.log(maximum_wavelength_in_microns / minimum_wavelength_in_microns)
        )
        + 1
    )

    catalog_grid: CatalogGrid = CatalogGrid(
        pressures_in_bar=np.logspace(
            *grid_inputs.log10_pressure_range_in_bar, grid_inputs.number_of_pressures
        ),
        temperatures_in_K=np.geomspace(
            *grid_inputs.temperature_range_in_K, grid_inputs.number_of_temperatures
        ),
        wavelengths_in_microns=minimum_wavelength_in_microns
        * np.exp(np.arange(number_of_wavelengths) / grid_inputs.resolving_power),
    )

    return catalog_grid


# TODO: docstring
def load_component_crosssections(
    component_inputs: CrosssectionComponentInputs, specification_directory: Path
) -> DataArrayWithDimensions["wavelength pressure temperature"]:
    with xr.open_dataset(
        resolve_filepath(component_inputs.filepath, specification_directory)
    ) as source_file:
        variable_name: str = (
            component_inputs.variable_name
            if component_inputs.variable_name is not None
            else next(iter(source_file.data_vars))
        )
        crosssections: DataArrayWithDimensions["wavelength pressure temperature"] = (
            source_file[variable_name]
        )

        if component_inputs.selection:
            crosssections: DataArrayWithDimensions[
                "wavelength pressure temperature"
            ] = crosssections.sel(component_inputs.selection, drop=True)

        crosssections: DataArrayWithDimensions["wavelength pressure temperature"] = (
            crosssections.load()
        )

    for dimension in ["wavelength", "pressure", "temperature"]:
        if not np.all(np.diff(crosssections[dimension].to_numpy()) > 0):
            crosssections: DataArrayWithDimensions[
                "wavelength pressure temperature"
            ] = crosssections.sortby(dimension)

    return crosssections


# TODO: docstring
def interpolate_crosssections_onto_grid(
    crosssections: DataArrayWithDimensions["wavelength pressure temperature"],
    catalog_grid: CatalogGrid,
) -> DataArrayWithDimensions["pressure temperature wavelength"]:
    source_wavelengths_in_microns: Float[np.ndarray, " source_wavelength"] = (
        crosssections.wavelength.to_numpy()
    )

    first_source_index: int = max(
        0,
        int(
            np.searchsorted(
                source_wavelengths_in_microns, catalog_grid.wavelengths_in_microns[0]
            )
        )
        - 1,
    )
    last_source_index: int = min(
        source_wavelengths_in_microns.size,
        int(
            np.searchsorted(
                source_wavelengths_in_microns,
                catalog_grid.wavelengths_in_microns[-1],
                side="right",
            )
        )
        + 1,
    )
    crosssections: DataArrayWithDimensions["wavelength pressure temperature"] = (
        crosssections.isel(wavelength=slice(first_source_index, last_source_index))
    )

    is_outside_source: np.ndarray = (
        catalog_grid.wavelengths_in_microns < source_wavelengths_in_microns[0]
    ) | (catalog_grid.wavelengths_in_microns > source_wavelengths_in_microns[-1])
    if is_outside_source.any():
        print(
            f"  {is_outside_source.sum()} grid wavelengths are outside this source "
            f"({source_wavelengths_in_microns[0]:.4g} to "
            f"{source_wavelengths_in_microns[-1]:.4g} microns); set to zero."
        )

    held_pressures_in_bar: Float[np.ndarray, " pressure"] = np.clip(
        catalog_grid.pressures_in_bar,
        crosssections.pressure.min().item(),
        crosssections.pressure.max().item(),
    )
    held_temperatures_in_K: Float[np.ndarray, " temperature"] = np.clip(
        catalog_grid.temperatures_in_K,
        crosssections.temperature.min().item(),
        crosssections.temperature.max().item(),
    )

    interpolated_crosssections: DataArrayWithDimensions[
        "pressure temperature wavelength"
    ] = (
        crosssections.interp(
            wavelength=catalog_grid.wavelengths_in_microns, kwargs={"fill_value": 0.0}
        )
        .interp(pressure=held_pressures_in_bar, temperature=held_temperatures_in_K)
        .assign_coords(
            pressure=catalog_grid.pressures_in_bar,
            temperature=catalog_grid.temperatures_in_K,
        )
        .transpose(*CATALOG_DIMENSIONS)
    )

    number_of_missing_values: int = int(np.isnan(interpolated_crosssections).sum())
    if number_of_missing_values:
        print(f"  Setting {number_of_missing_values} NaN values (no data) to zero.")
        interpolated_crosssections: DataArrayWithDimensions[
            "pressure temperature wavelength"
        ] = interpolated_crosssections.fillna(0.0)

    number_of_negative_values: int = int((interpolated_crosssections < 0).sum())
    if number_of_negative_values:
        print(f"  Setting {number_of_negative_values} negative values to zero.")
        interpolated_crosssections: DataArrayWithDimensions[
            "pressure temperature wavelength"
        ] = interpolated_crosssections.clip(min=0.0)

    return interpolated_crosssections


# TODO: docstring
def combine_species_components(
    species_inputs: SpeciesInputs,
    catalog_grid: CatalogGrid,
    specification_directory: Path,
) -> DataArrayWithDimensions["pressure temperature wavelength"]:
    weighted_crosssections: list[
        DataArrayWithDimensions["pressure temperature wavelength"]
    ] = []
    for component_inputs in species_inputs.components:
        print(
            f"  {component_inputs.filepath} "
            f"({component_inputs.variable_name or 'its variable'}"
            f"{', ' + str(component_inputs.selection) if component_inputs.selection else ''}"
            f"), weight {component_inputs.weight:g}"
        )
        component_crosssections: DataArrayWithDimensions[
            "pressure temperature wavelength"
        ] = interpolate_crosssections_onto_grid(
            load_component_crosssections(component_inputs, specification_directory),
            catalog_grid,
        )
        weighted_crosssections.append(component_inputs.weight * component_crosssections)

    species_crosssections: DataArrayWithDimensions[
        "pressure temperature wavelength"
    ] = weighted_crosssections[0]
    for component_crosssections in weighted_crosssections[1:]:
        species_crosssections: DataArrayWithDimensions[
            "pressure temperature wavelength"
        ] = species_crosssections + component_crosssections

    species_crosssections: DataArrayWithDimensions[
        "pressure temperature wavelength"
    ] = species_crosssections.rename(species_inputs.name).assign_attrs(
        units="cm^2",
        components="; ".join(
            f"{component_inputs.weight:g} x {component_inputs.filepath}"
            f"{':' + component_inputs.variable_name if component_inputs.variable_name else ''}"
            f"{' ' + str(component_inputs.selection) if component_inputs.selection else ''}"
            for component_inputs in species_inputs.components
        ),
    )

    return species_crosssections


# TODO: docstring
def calculate_H2_filler_collision_induced_absorption_crosssections(
    collision_induced_absorption_inputs: H2FillerCollisionInducedAbsorptionInputs,
    catalog_grid: CatalogGrid,
    specification_directory: Path,
) -> DataArrayWithDimensions["pressure temperature wavelength"]:
    # The cross-section per filler molecule is
    # n_filler (x_H2^2 k_H2H2 + x_H2 x_He k_H2He).
    H2_collision_induced_absorption_tables: H2CollisionInducedAbsorptionTables = (
        load_H2_collision_induced_absorption_tables(
            resolve_filepath(
                collision_induced_absorption_inputs.reference_filepath,
                specification_directory,
            ),
            catalog_grid.wavelengths_in_microns,
        )
    )

    H2_H2_coefficients_in_cm5: Float[np.ndarray, "wavelength temperature"] = np.asarray(
        interpolate_binary_absorption_coefficients_to_layers(
            H2_collision_induced_absorption_tables.H2_H2, catalog_grid.temperatures_in_K
        )
    )
    H2_He_coefficients_in_cm5: Float[np.ndarray, "wavelength temperature"] = np.asarray(
        interpolate_binary_absorption_coefficients_to_layers(
            H2_collision_induced_absorption_tables.H2_He, catalog_grid.temperatures_in_K
        )
    )

    H2_fraction: float = collision_induced_absorption_inputs.H2_volume_mixing_ratio
    pair_weighted_coefficients_in_cm5: Float[np.ndarray, "wavelength temperature"] = (
        H2_fraction**2 * H2_H2_coefficients_in_cm5
        + H2_fraction * (1.0 - H2_fraction) * H2_He_coefficients_in_cm5
    )

    filler_number_densities_in_per_cm3: Float[np.ndarray, "pressure temperature"] = (
        catalog_grid.pressures_in_bar[:, None]
        * BAR_TO_BARYE
        / (BOLTZMANN_CONSTANT_IN_CGS * catalog_grid.temperatures_in_K[None, :])
    )

    crosssections_in_cm2: Float[np.ndarray, "pressure temperature wavelength"] = (
        filler_number_densities_in_per_cm3[:, :, None]
        * pair_weighted_coefficients_in_cm5.T[None, :, :]
    )

    filler_crosssections: DataArrayWithDimensions["pressure temperature wavelength"] = (
        xr.DataArray(
            crosssections_in_cm2,
            dims=CATALOG_DIMENSIONS,
            coords={
                "pressure": catalog_grid.pressures_in_bar,
                "temperature": catalog_grid.temperatures_in_K,
                "wavelength": catalog_grid.wavelengths_in_microns,
            },
            name=collision_induced_absorption_inputs.species_name,
            attrs={
                "units": "cm^2",
                "H2_volume_mixing_ratio": H2_fraction,
                "description": (
                    "H2-H2 + H2-He collision-induced absorption per filler molecule, "
                    "n_filler (x_H2^2 k_H2H2 + x_H2 x_He k_H2He)"
                ),
                "components": collision_induced_absorption_inputs.reference_filepath,
            },
        )
    )

    return filler_crosssections


# TODO: docstring
def assemble_opacity_catalog(
    assembly_inputs: OpacityCatalogAssemblyInputs, specification_directory: Path
) -> DatasetWithDimensions["pressure temperature wavelength"]:
    has_reference_grid: bool = assembly_inputs.reference_grid is not None
    if has_reference_grid == (assembly_inputs.log_uniform_grid is not None):
        raise ValueError("Give exactly one of reference_grid and log_uniform_grid.")

    catalog_grid: CatalogGrid = (
        build_reference_catalog_grid(
            assembly_inputs.reference_grid, specification_directory
        )
        if has_reference_grid
        else build_log_uniform_catalog_grid(assembly_inputs.log_uniform_grid)
    )
    print(
        f"Grid: {catalog_grid.pressures_in_bar.size} pressures, "
        f"{catalog_grid.temperatures_in_K.size} temperatures, "
        f"{catalog_grid.wavelengths_in_microns.size} wavelengths from "
        f"{catalog_grid.wavelengths_in_microns[0]:.5g} to "
        f"{catalog_grid.wavelengths_in_microns[-1]:.5g} microns."
    )

    crosssections_by_species: dict[
        str, DataArrayWithDimensions["pressure temperature wavelength"]
    ] = {}

    listed_species_names: list[str] = [
        species_inputs.name for species_inputs in assembly_inputs.species
    ]
    if assembly_inputs.filler_collision_induced_absorption is not None:
        listed_species_names.append(
            assembly_inputs.filler_collision_induced_absorption.species_name
        )

    if assembly_inputs.base_catalog_filepath is not None:
        with xr.open_dataset(
            resolve_filepath(
                assembly_inputs.base_catalog_filepath, specification_directory
            )
        ) as base_catalog:
            base_species_names: list[str] = list(base_catalog.data_vars)

        for species_name in base_species_names:
            if species_name in listed_species_names:
                continue

            print(f"{species_name} from the base catalog")
            crosssections_by_species[species_name] = (
                interpolate_crosssections_onto_grid(
                    load_component_crosssections(
                        CrosssectionComponentInputs(
                            filepath=assembly_inputs.base_catalog_filepath,
                            variable_name=species_name,
                        ),
                        specification_directory,
                    ),
                    catalog_grid,
                ).assign_attrs(units="cm^2")
            )

    for species_inputs in assembly_inputs.species:
        print(f"{species_inputs.name}:")
        crosssections_by_species[species_inputs.name] = combine_species_components(
            species_inputs, catalog_grid, specification_directory
        )

    if assembly_inputs.filler_collision_induced_absorption is not None:
        filler_species_name: str = (
            assembly_inputs.filler_collision_induced_absorption.species_name
        )
        print(f"{filler_species_name} from the H2-H2 and H2-He coefficients")
        crosssections_by_species[filler_species_name] = (
            calculate_H2_filler_collision_induced_absorption_crosssections(
                assembly_inputs.filler_collision_induced_absorption,
                catalog_grid,
                specification_directory,
            )
        )

    opacity_catalog: DatasetWithDimensions["pressure temperature wavelength"] = (
        xr.Dataset(crosssections_by_species)
    )
    opacity_catalog["pressure"].attrs["units"] = "bar"
    opacity_catalog["temperature"].attrs["units"] = "K"
    opacity_catalog["wavelength"].attrs["units"] = "micron"

    return opacity_catalog


# TODO: docstring
def write_opacity_catalog(
    opacity_catalog: DatasetWithDimensions["pressure temperature wavelength"],
    output_filepath: Path,
) -> None:
    opacity_catalog.to_netcdf(output_filepath)
    print(f"Saved {output_filepath}.")


# TODO: docstring
def main(argument_list: Sequence[str] | None = None) -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("specification_filepath", type=Path)
    arguments: argparse.Namespace = parser.parse_args(argument_list)

    assembly_inputs: OpacityCatalogAssemblyInputs = (
        load_opacity_catalog_assembly_inputs(arguments.specification_filepath)
    )
    specification_directory: Path = arguments.specification_filepath.resolve().parent

    opacity_catalog: DatasetWithDimensions["pressure temperature wavelength"] = (
        assemble_opacity_catalog(assembly_inputs, specification_directory)
    )

    write_opacity_catalog(
        opacity_catalog,
        resolve_filepath(assembly_inputs.output_filepath, specification_directory),
    )


if __name__ == "__main__":
    main()
