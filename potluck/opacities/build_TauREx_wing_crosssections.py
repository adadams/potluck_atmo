import argparse
from pathlib import Path

import msgspec
import numpy as np
import xarray as xr
from jaxtyping import Float

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions

# Puts the TauREx cross-section tables (one per species directory, by wavenumber bin
# edges) onto the wavelengths of an H2/He collision-induced absorption table, adds that
# table's h2 and he and their h2he mixture, and keeps every n-th wavelength beyond a
# minimum, as a low-resolution catalog for the wings beyond the data.
#   python -m potluck.opacities.build_TauREx_wing_crosssections SPECIFICATION.toml


class TauRExWingCrosssectionSpecification(msgspec.Struct, kw_only=True):
    TauREx_directory: str
    collision_induced_absorption_filename: str
    output_filepath: str
    minimum_wavelength_in_microns: float
    wavelength_thinning_factor: int
    h2_fraction_in_h2he: float
    he_fraction_in_h2he: float
    minimum_pressure_by_species: dict[str, float] = msgspec.field(default_factory=dict)


# TODO: docstring (no description yet).
def collect_TauREx_species_filepaths(TauREx_directory: Path) -> dict[str, Path]:
    species_filepaths: dict[str, Path] = {}

    for species_directory in sorted(TauREx_directory.iterdir()):
        if not species_directory.is_dir():
            continue

        for filepath in sorted(species_directory.iterdir()):
            if filepath.is_file():
                species_filepaths[species_directory.name] = filepath

    return species_filepaths


# TODO: docstring (no description yet).
def convert_TauREx_table_to_wavelengths(
    species_dataset: DatasetWithDimensions[
        "phony_dim_0 phony_dim_1 pressure temperature"
    ],
    wavelengths_in_microns: DataArrayWithDimensions[" wavelength"],
    minimum_pressure_by_species: dict[str, float],
) -> DataArrayWithDimensions["pressure temperature wavelength"]:
    bin_edges_in_inverse_cm: Float[np.ndarray, " wavelength+1"] = species_dataset[
        "bin_edges"
    ].to_numpy()

    wavelength_coordinate: xr.Variable = xr.Variable(
        data=(1e4 / ((bin_edges_in_inverse_cm[:-1] + bin_edges_in_inverse_cm[1:]) / 2))[
            ::-1
        ],
        dims="wavelength",
        attrs={"units": "microns"},
    )

    crosssections_by_bin_edge: Float[
        np.ndarray, "pressure temperature wavelength+1"
    ] = species_dataset["xsecarr"].to_numpy()
    crosssections_by_wavelength: Float[
        np.ndarray, "pressure temperature wavelength"
    ] = (
        (crosssections_by_bin_edge[:, :, :-1] + crosssections_by_bin_edge[:, :, 1:]) / 2
    )[:, :, ::-1]

    full_resolution_crosssections: DataArrayWithDimensions[
        "pressure temperature wavelength"
    ] = xr.DataArray(
        data=crosssections_by_wavelength,
        dims=("pressure", "temperature", "wavelength"),
        coords={
            "pressure": species_dataset["p"],
            "temperature": species_dataset["t"],
            "wavelength": wavelength_coordinate,
        },
    )

    species_name: str = species_dataset.mol_name.item()
    if species_name in minimum_pressure_by_species:
        full_resolution_crosssections = full_resolution_crosssections.sel(
            pressure=slice(minimum_pressure_by_species[species_name], None)
        )

    crosssections_at_wavelengths: DataArrayWithDimensions[
        "pressure temperature wavelength"
    ] = full_resolution_crosssections.interp(wavelength=wavelengths_in_microns)

    return crosssections_at_wavelengths


# TODO: docstring (no description yet).
def build_TauREx_wing_crosssections(
    specification: TauRExWingCrosssectionSpecification,
) -> DatasetWithDimensions["pressure temperature wavelength"]:
    TauREx_directory: Path = Path(specification.TauREx_directory)

    collision_induced_absorption: DatasetWithDimensions[
        "pressure temperature wavelength"
    ] = xr.open_dataset(
        TauREx_directory / specification.collision_induced_absorption_filename
    )

    crosssections: DatasetWithDimensions["pressure temperature wavelength"] = (
        xr.Dataset(
            data_vars={
                species: convert_TauREx_table_to_wavelengths(
                    xr.open_dataset(filepath).rename_dims(
                        {"phony_dim_2": "pressure", "phony_dim_3": "temperature"}
                    ),
                    collision_induced_absorption["wavelength"],
                    specification.minimum_pressure_by_species,
                )
                for species, filepath in collect_TauREx_species_filepaths(
                    TauREx_directory
                ).items()
            }
        )
    )

    crosssections = crosssections.merge(
        {
            gas_name: collision_induced_absorption[gas_name].interp(
                pressure=crosssections.pressure,
                temperature=crosssections.temperature,
                kwargs={"fill_value": "extrapolate"},
            )
            for gas_name in ("h2", "he")
        }
    )

    crosssections["h2he"] = (
        specification.h2_fraction_in_h2he * crosssections["h2"]
        + specification.he_fraction_in_h2he * crosssections["he"]
    )

    wing_crosssections: DatasetWithDimensions["pressure temperature wavelength"] = (
        crosssections.thin(wavelength=specification.wavelength_thinning_factor).sel(
            wavelength=slice(specification.minimum_wavelength_in_microns, None)
        )
    )

    return wing_crosssections


if __name__ == "__main__":
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser()
    argument_parser.add_argument("specification_filepath", type=Path)
    argument_parser.add_argument("--output-filepath", type=Path, default=None)
    arguments: argparse.Namespace = argument_parser.parse_args()

    specification: TauRExWingCrosssectionSpecification = msgspec.toml.decode(
        arguments.specification_filepath.read_bytes(),
        type=TauRExWingCrosssectionSpecification,
    )
    output_filepath: Path = arguments.output_filepath or Path(
        specification.output_filepath
    )

    build_TauREx_wing_crosssections(specification).to_netcdf(output_filepath)
    print(f"Wrote {output_filepath}")
