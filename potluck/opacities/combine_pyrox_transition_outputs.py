import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import h5py
import numpy as np
import xarray as xr
from jaxtyping import Bool, Float, Int

from potluck.common.basic_types import DataArrayWithDimensions

# pyROX writes cross-sections as log10(xsec) [m^2], and uses this value for "no
# opacity" in its temporary files.
LOG10_CROSSSECTION_FLOOR: Final[float] = -250.0


@dataclass(frozen=True)
class CrossSectionGrid:
    wavelengths_in_m: Float[np.ndarray, " wavelength"]
    pressures_in_Pa: Float[np.ndarray, " pressure"]
    temperatures_in_K: Float[np.ndarray, " temperature"]
    log10_crosssections_in_m2: Float[np.ndarray, "wavelength pressure temperature"]


# TODO: docstring
def read_pyROX_output(filepath: Path) -> CrossSectionGrid:
    with h5py.File(filepath) as pyROX_file:
        wavelengths_in_m: Float[np.ndarray, " wavelength"] = pyROX_file["wave"][()]
        log10_crosssections_in_m2: Float[
            np.ndarray, "wavelength pressure temperature"
        ] = pyROX_file["log10(xsec)"][()]

        cross_section_grid: CrossSectionGrid = CrossSectionGrid(
            wavelengths_in_m=wavelengths_in_m,
            pressures_in_Pa=pyROX_file["P"][()],
            temperatures_in_K=pyROX_file["T"][()],
            log10_crosssections_in_m2=log10_crosssections_in_m2,
        )

    if wavelengths_in_m[1] < wavelengths_in_m[0]:
        cross_section_grid: CrossSectionGrid = replace(
            cross_section_grid,
            wavelengths_in_m=wavelengths_in_m[::-1],
            log10_crosssections_in_m2=log10_crosssections_in_m2[::-1],
        )

    return cross_section_grid


# TODO: docstring
def read_pyROX_pressures_and_temperatures(
    filepath: Path,
) -> tuple[Float[np.ndarray, " pressure"], Float[np.ndarray, " temperature"]]:
    with h5py.File(filepath) as pyROX_file:
        pressures_in_Pa: Float[np.ndarray, " pressure"] = pyROX_file["P"][()]
        temperatures_in_K: Float[np.ndarray, " temperature"] = pyROX_file["T"][()]

    return pressures_in_Pa, temperatures_in_K


# TODO: docstring
def find_common_pressures_and_temperatures(
    filepaths: list[Path],
) -> tuple[Float[np.ndarray, " pressure"], Float[np.ndarray, " temperature"]]:
    common_pressures_in_Pa, common_temperatures_in_K = (
        read_pyROX_pressures_and_temperatures(filepaths[0])
    )

    for filepath in filepaths[1:]:
        pressures_in_Pa, temperatures_in_K = read_pyROX_pressures_and_temperatures(
            filepath
        )
        common_pressures_in_Pa: Float[np.ndarray, " pressure"] = common_pressures_in_Pa[
            np.isclose(common_pressures_in_Pa[:, None], pressures_in_Pa, rtol=1e-5).any(
                axis=1
            )
        ]
        common_temperatures_in_K: Float[np.ndarray, " temperature"] = (
            common_temperatures_in_K[
                np.isclose(
                    common_temperatures_in_K[:, None], temperatures_in_K, rtol=1e-5
                ).any(axis=1)
            ]
        )

    return common_pressures_in_Pa, common_temperatures_in_K


# TODO: docstring
def cut_to_pressures_and_temperatures(
    cross_section_grid: CrossSectionGrid,
    pressures_in_Pa: Float[np.ndarray, " pressure"],
    temperatures_in_K: Float[np.ndarray, " temperature"],
) -> CrossSectionGrid:
    pressure_indices: Int[np.ndarray, " pressure"] = np.array(
        [
            np.flatnonzero(
                np.isclose(cross_section_grid.pressures_in_Pa, pressure, rtol=1e-5)
            )[0]
            for pressure in pressures_in_Pa
        ]
    )
    temperature_indices: Int[np.ndarray, " temperature"] = np.array(
        [
            np.flatnonzero(
                np.isclose(cross_section_grid.temperatures_in_K, temperature, rtol=1e-5)
            )[0]
            for temperature in temperatures_in_K
        ]
    )

    cut_grid: CrossSectionGrid = replace(
        cross_section_grid,
        pressures_in_Pa=cross_section_grid.pressures_in_Pa[pressure_indices],
        temperatures_in_K=cross_section_grid.temperatures_in_K[temperature_indices],
        log10_crosssections_in_m2=cross_section_grid.log10_crosssections_in_m2[
            :, pressure_indices
        ][:, :, temperature_indices],
    )

    return cut_grid


# TODO: docstring
def sum_transition_file_outputs(
    filepaths: list[Path], cut_to_common_grid: bool = False
) -> CrossSectionGrid:
    if cut_to_common_grid:
        common_pressures_in_Pa, common_temperatures_in_K = (
            find_common_pressures_and_temperatures(filepaths)
        )
        print(
            f"Cutting to {len(common_pressures_in_Pa)} pressures and "
            f"{len(common_temperatures_in_K)} temperatures common to all files."
        )

    def read_transition_file_output(filepath: Path) -> CrossSectionGrid:
        grid: CrossSectionGrid = read_pyROX_output(filepath)
        if cut_to_common_grid:
            grid: CrossSectionGrid = cut_to_pressures_and_temperatures(
                grid, common_pressures_in_Pa, common_temperatures_in_K
            )

        return grid

    first_grid: CrossSectionGrid = read_transition_file_output(filepaths[0])
    summed_crosssections_in_m2: Float[np.ndarray, "wavelength pressure temperature"] = (
        10**first_grid.log10_crosssections_in_m2
    )

    for file_number, filepath in enumerate(filepaths[1:], start=2):
        grid: CrossSectionGrid = read_transition_file_output(filepath)

        grids_match: bool = (
            np.allclose(grid.wavelengths_in_m, first_grid.wavelengths_in_m, rtol=1e-5)
            and np.allclose(grid.pressures_in_Pa, first_grid.pressures_in_Pa, rtol=1e-5)
            and np.allclose(
                grid.temperatures_in_K, first_grid.temperatures_in_K, rtol=1e-5
            )
        )
        if not grids_match:
            raise ValueError(f"{filepath.name} is not on the same grid as the others.")

        summed_crosssections_in_m2 += 10**grid.log10_crosssections_in_m2
        print(f"Summed {file_number} of {len(filepaths)}: {filepath.name}")

    summed_grid: CrossSectionGrid = replace(
        first_grid, log10_crosssections_in_m2=np.log10(summed_crosssections_in_m2)
    )

    return summed_grid


# TODO: docstring
def merge_pressure_grids(
    cross_section_grids: list[CrossSectionGrid],
) -> CrossSectionGrid:
    merged_pressures_in_Pa: Float[np.ndarray, " pressure"] = np.concatenate(
        [grid.pressures_in_Pa for grid in cross_section_grids]
    )
    merged_log10_crosssections_in_m2: Float[
        np.ndarray, "wavelength pressure temperature"
    ] = np.concatenate(
        [grid.log10_crosssections_in_m2 for grid in cross_section_grids], axis=1
    )

    if len(np.unique(merged_pressures_in_Pa)) != len(merged_pressures_in_Pa):
        raise ValueError("The pressure grids to merge overlap.")

    pressure_order: Int[np.ndarray, " pressure"] = np.argsort(merged_pressures_in_Pa)

    merged_grid: CrossSectionGrid = replace(
        cross_section_grids[0],
        pressures_in_Pa=merged_pressures_in_Pa[pressure_order],
        log10_crosssections_in_m2=merged_log10_crosssections_in_m2[:, pressure_order],
    )

    return merged_grid


# TODO: docstring
def remove_crosssections_above_valid_temperature(
    cross_section_grid: CrossSectionGrid, maximum_valid_temperature_in_K: float
) -> CrossSectionGrid:
    invalid_temperatures: Bool[np.ndarray, " temperature"] = (
        cross_section_grid.temperatures_in_K > maximum_valid_temperature_in_K
    )

    log10_crosssections_in_m2: Float[np.ndarray, "wavelength pressure temperature"] = (
        cross_section_grid.log10_crosssections_in_m2.copy()
    )
    log10_crosssections_in_m2[:, :, invalid_temperatures] = LOG10_CROSSSECTION_FLOOR

    print(
        f"Set {invalid_temperatures.sum()} temperatures above "
        f"{maximum_valid_temperature_in_K} K to the floor."
    )

    return replace(
        cross_section_grid, log10_crosssections_in_m2=log10_crosssections_in_m2
    )


# TODO: docstring
def write_pyROX_output(cross_section_grid: CrossSectionGrid, filepath: Path) -> None:
    with h5py.File(filepath, "w") as pyROX_file:
        pyROX_file.create_dataset("wave", data=cross_section_grid.wavelengths_in_m)
        pyROX_file.create_dataset("P", data=cross_section_grid.pressures_in_Pa)
        pyROX_file.create_dataset("T", data=cross_section_grid.temperatures_in_K)
        pyROX_file.create_dataset(
            "log10(xsec)",
            data=cross_section_grid.log10_crosssections_in_m2,
            compression="gzip",
        )


# TODO: docstring
def convert_pyROX_grid_to_dataarray(
    cross_section_grid: CrossSectionGrid, species_name: str
) -> DataArrayWithDimensions["wavelength pressure temperature"]:
    crosssections_in_cm2: DataArrayWithDimensions["wavelength pressure temperature"] = (
        xr.DataArray(
            data=10 ** (cross_section_grid.log10_crosssections_in_m2 + 4.0),
            dims=("wavelength", "pressure", "temperature"),
            coords={
                "wavelength": (
                    "wavelength",
                    cross_section_grid.wavelengths_in_m * 1e6,
                    {"units": "micron"},
                ),
                "pressure": (
                    "pressure",
                    cross_section_grid.pressures_in_Pa * 1e-5,
                    {"units": "bar"},
                ),
                "temperature": ("temperature", cross_section_grid.temperatures_in_K),
            },
            name=species_name,
        )
    )

    return crosssections_in_cm2


# TODO: docstring
def combine_transition_split_outputs(
    temporary_output_directory: Path,
    temporary_file_prefixes: tuple[str, ...],
    maximum_valid_temperature_in_K: float | None = None,
    cut_to_common_grid: bool = False,
) -> CrossSectionGrid:
    summed_grids: list[CrossSectionGrid] = []

    for temporary_file_prefix in temporary_file_prefixes:
        filepaths: list[Path] = sorted(
            temporary_output_directory.glob(f"{temporary_file_prefix}*.hdf5")
        )
        print(f"Summing {len(filepaths)} files starting with {temporary_file_prefix}.")

        summed_grids.append(sum_transition_file_outputs(filepaths, cut_to_common_grid))

    combined_grid: CrossSectionGrid = merge_pressure_grids(summed_grids)

    if maximum_valid_temperature_in_K is not None:
        combined_grid: CrossSectionGrid = remove_crosssections_above_valid_temperature(
            combined_grid, maximum_valid_temperature_in_K
        )

    return combined_grid


# TODO: docstring
def main(argument_list: Sequence[str] | None = None) -> None:
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser()
    argument_parser.add_argument(
        "temporary_output_directory",
        type=Path,
        help="The directory of pyROX's temporary files (its output directory's tmp/).",
    )
    argument_parser.add_argument(
        "--temporary-file-prefixes",
        nargs="+",
        required=True,
        help="One prefix per set of temporary files; each set is summed separately.",
    )
    argument_parser.add_argument(
        "--maximum-valid-temperature-in-K", type=float, default=None
    )
    argument_parser.add_argument(
        "--cut-to-common-grid",
        action="store_true",
        help="Cut files on different P-T grids to the points they all share.",
    )
    argument_parser.add_argument("--raw-output-filepath", type=Path, required=True)
    argument_parser.add_argument("--species-name", required=True)
    argument_parser.add_argument(
        "--crosssection-output-filepath", type=Path, required=True
    )
    arguments: argparse.Namespace = argument_parser.parse_args(argument_list)

    combined_grid: CrossSectionGrid = combine_transition_split_outputs(
        temporary_output_directory=arguments.temporary_output_directory,
        temporary_file_prefixes=tuple(arguments.temporary_file_prefixes),
        maximum_valid_temperature_in_K=arguments.maximum_valid_temperature_in_K,
        cut_to_common_grid=arguments.cut_to_common_grid,
    )

    write_pyROX_output(combined_grid, arguments.raw_output_filepath)

    convert_pyROX_grid_to_dataarray(combined_grid, arguments.species_name).to_netcdf(
        arguments.crosssection_output_filepath
    )
    print(f"Saved {arguments.crosssection_output_filepath}.")


if __name__ == "__main__":
    main()
