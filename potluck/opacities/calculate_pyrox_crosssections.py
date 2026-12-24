import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import msgspec
import numpy as np
from jaxtyping import Float
from pyROX import cross_sections, utils
from pyROX.utils import Broaden_Gharib_Nezhad_ea_2021

from potluck.inference.retrieval.machine_specification import (
    MachineSpecification,
    load_machine_specification,
)


class PyROXGridInputs(msgspec.Struct, kw_only=True, forbid_unknown_fields=True):
    log10_pressure_range_in_bar: tuple[float, float]
    number_of_pressures: int
    temperature_range_in_K: tuple[float, float]
    number_of_temperatures: int
    wavelength_range_in_microns: tuple[float, float]
    resolving_power: float | None = None
    wavenumber_spacing_in_per_cm: float | None = None
    adaptive_wavenumber_grid: bool = False


class LineStrengthCutoffInputs(
    msgspec.Struct, kw_only=True, forbid_unknown_fields=True
):
    global_cutoff_in_cm_per_molecule: float
    local_cutoff_fraction: float


class GharibNezhad2024WingCutoffInputs(
    msgspec.Struct,
    kw_only=True,
    forbid_unknown_fields=True,
    tag_field="scheme",
    tag="gharib_nezhad_2024",
):
    below_200_bar_in_per_cm: float = 25.0
    above_200_bar_in_per_cm: float = 100.0


class VoigtWidthMultipleWingCutoffInputs(
    msgspec.Struct,
    kw_only=True,
    forbid_unknown_fields=True,
    tag_field="scheme",
    tag="voigt_width_multiple",
):
    multiple_of_voigt_width: float
    minimum_in_per_cm: float
    maximum_in_per_cm: float


class ExoMolFileBroadeningInputs(
    msgspec.Struct,
    kw_only=True,
    forbid_unknown_fields=True,
    tag_field="scheme",
    tag="exomol_files",
):
    filenames_by_perturber: dict[str, str]


class GharibNezhad2021BroadeningInputs(
    msgspec.Struct,
    kw_only=True,
    forbid_unknown_fields=True,
    tag_field="scheme",
    tag="gharib_nezhad_2021",
):
    molecule: str
    temperature_exponent: float = 0.5


class ConstantBroadeningInputs(
    msgspec.Struct,
    kw_only=True,
    forbid_unknown_fields=True,
    tag_field="scheme",
    tag="constant",
):
    width_in_per_cm_per_atm: float
    temperature_exponent: float = 0.5


class CollisionInducedAbsorptionFileInputs(
    msgspec.Struct, kw_only=True, forbid_unknown_fields=True
):
    filename: str
    temperature_range_in_K: tuple[float, float]
    wavenumber_range_in_per_cm: tuple[float, float]


class PyROXSpeciesInputs(msgspec.Struct, kw_only=True, forbid_unknown_fields=True):
    name: str
    database: str
    pyrox_species: str
    input_subdirectory: str
    mass_in_amu: float | None = None
    output_subdirectory: str | None = None
    urls: list[str] = msgspec.field(default_factory=list)
    transition_filenames: list[str] = msgspec.field(default_factory=list)
    split_transition_filename_pattern: str | None = None
    split_transition_wavenumber_range_in_per_cm: tuple[int, int] | None = None
    split_transition_wavenumber_step_in_per_cm: int = 100
    split_transition_url_pattern: str | None = None
    states_filename: str | None = None
    partition_function_filename: str | None = None
    broadening: (
        ExoMolFileBroadeningInputs
        | GharibNezhad2021BroadeningInputs
        | ConstantBroadeningInputs
        | None
    ) = None
    perturber_volume_mixing_ratios: dict[str, float] | None = None
    grid: PyROXGridInputs | None = None
    wing_cutoff: (
        GharibNezhad2024WingCutoffInputs | VoigtWidthMultipleWingCutoffInputs | None
    ) = None
    collision_induced_absorption_files: list[CollisionInducedAbsorptionFileInputs] = (
        msgspec.field(default_factory=list)
    )
    additional_settings: dict[str, Any] = msgspec.field(default_factory=dict)


class PyROXClusterInputs(msgspec.Struct, kw_only=True, forbid_unknown_fields=True):
    partition: str = "standard"
    cpus_per_task: int = 4
    memory_per_cpu: str = "15g"
    time_limit: str = "3-00:00:00"
    maximum_concurrent_tasks: int = 50


class PyROXCrosssectionInputs(msgspec.Struct, kw_only=True, forbid_unknown_fields=True):
    grid: PyROXGridInputs
    line_strength_cutoffs: LineStrengthCutoffInputs
    wing_cutoff: GharibNezhad2024WingCutoffInputs | VoigtWidthMultipleWingCutoffInputs
    perturber_volume_mixing_ratios: dict[str, float]
    species: list[PyROXSpeciesInputs]
    cluster: PyROXClusterInputs = msgspec.field(default_factory=PyROXClusterInputs)


# TODO: docstring
def load_pyrox_crosssection_inputs(
    specification_filepath: Path,
) -> PyROXCrosssectionInputs:
    with open(specification_filepath, "rb") as specification_file:
        crosssection_inputs: PyROXCrosssectionInputs = msgspec.toml.decode(
            specification_file.read(), type=PyROXCrosssectionInputs
        )

    return crosssection_inputs


# TODO: docstring
def find_species_inputs(
    crosssection_inputs: PyROXCrosssectionInputs, species_name: str
) -> PyROXSpeciesInputs:
    species_by_name: dict[str, PyROXSpeciesInputs] = {
        species_inputs.name: species_inputs
        for species_inputs in crosssection_inputs.species
    }
    if species_name not in species_by_name:
        raise ValueError(
            f"Species {species_name!r} is not in the specification; it has "
            f"{sorted(species_by_name)}."
        )

    return species_by_name[species_name]


# TODO: docstring
def format_split_transition_names(
    species_inputs: PyROXSpeciesInputs, name_pattern: str
) -> list[str]:
    if species_inputs.split_transition_wavenumber_range_in_per_cm is None:
        raise ValueError(
            f"{species_inputs.name}: a split-transition pattern needs "
            "split_transition_wavenumber_range_in_per_cm."
        )
    first_wavenumber_in_per_cm, last_wavenumber_in_per_cm = (
        species_inputs.split_transition_wavenumber_range_in_per_cm
    )
    step_in_per_cm: int = species_inputs.split_transition_wavenumber_step_in_per_cm

    split_transition_names: list[str] = [
        name_pattern.format(start=start_in_per_cm, end=start_in_per_cm + step_in_per_cm)
        for start_in_per_cm in range(
            first_wavenumber_in_per_cm, last_wavenumber_in_per_cm, step_in_per_cm
        )
    ]

    return split_transition_names


# TODO: docstring
def list_transition_filepaths(
    species_inputs: PyROXSpeciesInputs, input_directory: Path
) -> list[Path]:
    transition_filenames: list[str] = list(species_inputs.transition_filenames)

    if species_inputs.split_transition_filename_pattern is not None:
        transition_filenames.extend(
            format_split_transition_names(
                species_inputs, species_inputs.split_transition_filename_pattern
            )
        )

    transition_filepaths: list[Path] = [
        input_directory / transition_filename
        for transition_filename in transition_filenames
    ]

    return transition_filepaths


# TODO: docstring
def generate_wing_cutoff_function(
    wing_cutoff_inputs: GharibNezhad2024WingCutoffInputs
    | VoigtWidthMultipleWingCutoffInputs,
) -> Callable[[float, float], float]:
    # pyROX calls the function with the Voigt width gamma_V [cm^-1] and the pressure
    # P [bar], and takes the cutoff distance from the line centre [cm^-1].
    if isinstance(wing_cutoff_inputs, GharibNezhad2024WingCutoffInputs):

        def calculate_wing_cutoff(voigt_width: float, pressure_in_bar: float) -> float:
            wing_cutoff_in_per_cm: float = (
                wing_cutoff_inputs.below_200_bar_in_per_cm
                if pressure_in_bar <= 200
                else wing_cutoff_inputs.above_200_bar_in_per_cm
            )

            return wing_cutoff_in_per_cm

    else:

        def calculate_wing_cutoff(voigt_width: float, pressure_in_bar: float) -> float:
            wing_cutoff_in_per_cm: float = max(
                wing_cutoff_inputs.multiple_of_voigt_width * float(voigt_width),
                wing_cutoff_inputs.minimum_in_per_cm,
            )

            return wing_cutoff_in_per_cm

    return calculate_wing_cutoff


# TODO: docstring
def build_perturber_information(
    species_inputs: PyROXSpeciesInputs,
    perturber_volume_mixing_ratios: dict[str, float],
    input_directory: Path,
) -> dict[str, dict[str, Any]] | None:
    # A constant width is in cm^-1 atm^-1, like the .broad files; pyROX converts both
    # to s^-1. The Gharib-Nezhad et al. (2021) functions already return s^-1.
    broadening_inputs = species_inputs.broadening
    if broadening_inputs is None:
        return None

    perturber_information: dict[str, dict[str, Any]] = {}
    for perturber, volume_mixing_ratio in perturber_volume_mixing_ratios.items():
        if isinstance(broadening_inputs, ExoMolFileBroadeningInputs):
            perturber_information[perturber] = {
                "VMR": volume_mixing_ratio,
                "file": str(
                    input_directory
                    / broadening_inputs.filenames_by_perturber[perturber]
                ),
            }
        elif isinstance(broadening_inputs, GharibNezhad2021BroadeningInputs):
            parameterization = Broaden_Gharib_Nezhad_ea_2021(broadening_inputs.molecule)
            perturber_information[perturber] = {
                "VMR": volume_mixing_ratio,
                "gamma": getattr(parameterization, f"gamma_{perturber}"),
                "n": broadening_inputs.temperature_exponent,
            }
        else:
            perturber_information[perturber] = {
                "VMR": volume_mixing_ratio,
                "gamma": broadening_inputs.width_in_per_cm_per_atm,
                "n": broadening_inputs.temperature_exponent,
            }

    return perturber_information


# TODO: docstring
def build_collision_induced_absorption_files(
    species_inputs: PyROXSpeciesInputs, input_directory: Path
) -> list[tuple[str, Callable, Callable]]:
    collision_induced_absorption_files: list[tuple[str, Callable, Callable]] = []
    for file_inputs in species_inputs.collision_induced_absorption_files:
        minimum_temperature_in_K, maximum_temperature_in_K = (
            file_inputs.temperature_range_in_K
        )
        minimum_wavenumber_in_per_cm, maximum_wavenumber_in_per_cm = (
            file_inputs.wavenumber_range_in_per_cm
        )

        collision_induced_absorption_files.append(
            (
                str(input_directory / file_inputs.filename),
                lambda temperature, low=minimum_temperature_in_K, high=maximum_temperature_in_K: (
                    (temperature >= low) & (temperature <= high)
                ),
                lambda wavenumber, low=minimum_wavenumber_in_per_cm, high=maximum_wavenumber_in_per_cm: (
                    (wavenumber >= low) & (wavenumber <= high)
                ),
            )
        )

    return collision_induced_absorption_files


# TODO: docstring
def build_pyrox_settings(
    crosssection_inputs: PyROXCrosssectionInputs,
    species_inputs: PyROXSpeciesInputs,
    line_list_directory: Path,
    crosssection_directory: Path,
) -> dict[str, Any]:
    grid_inputs: PyROXGridInputs = species_inputs.grid or crosssection_inputs.grid
    wing_cutoff_inputs: (
        GharibNezhad2024WingCutoffInputs | VoigtWidthMultipleWingCutoffInputs
    ) = species_inputs.wing_cutoff or crosssection_inputs.wing_cutoff
    input_directory: Path = line_list_directory / species_inputs.input_subdirectory
    output_directory: Path = crosssection_directory / (
        species_inputs.output_subdirectory or species_inputs.name
    )

    pressures_in_bar: Float[np.ndarray, " pressure"] = np.logspace(
        *grid_inputs.log10_pressure_range_in_bar, grid_inputs.number_of_pressures
    )
    minimum_temperature_in_K, maximum_temperature_in_K = (
        grid_inputs.temperature_range_in_K
    )
    temperatures_in_K: Float[np.ndarray, " temperature"] = np.logspace(
        np.log10(minimum_temperature_in_K),
        np.log10(maximum_temperature_in_K),
        grid_inputs.number_of_temperatures,
    )

    files: dict[str, Any] = {}
    transition_filepaths: list[Path] = list_transition_filepaths(
        species_inputs, input_directory
    )
    if transition_filepaths:
        files["transitions"] = [str(filepath) for filepath in transition_filepaths]
    if species_inputs.states_filename is not None:
        files["states"] = str(input_directory / species_inputs.states_filename)
    if species_inputs.partition_function_filename is not None:
        files["partition_function"] = str(
            input_directory / species_inputs.partition_function_filename
        )
    if species_inputs.collision_induced_absorption_files:
        files["cia"] = build_collision_induced_absorption_files(
            species_inputs, input_directory
        )

    minimum_wavelength_in_microns, maximum_wavelength_in_microns = (
        grid_inputs.wavelength_range_in_microns
    )

    pyrox_settings: dict[str, Any] = {
        "database": species_inputs.database,
        "species": species_inputs.pyrox_species,
        "input_data_dir": str(input_directory),
        "output_data_dir": str(output_directory),
        "urls": list(species_inputs.urls)
        + (
            format_split_transition_names(
                species_inputs, species_inputs.split_transition_url_pattern
            )
            if species_inputs.split_transition_url_pattern is not None
            else []
        ),
        "files": files,
        "P_grid": pressures_in_bar,
        "T_grid": temperatures_in_K,
        "wave_min": minimum_wavelength_in_microns,
        "wave_max": maximum_wavelength_in_microns,
        "global_cutoff": crosssection_inputs.line_strength_cutoffs.global_cutoff_in_cm_per_molecule,
        "local_cutoff": crosssection_inputs.line_strength_cutoffs.local_cutoff_fraction,
        "wing_cutoff": generate_wing_cutoff_function(wing_cutoff_inputs),
    }
    if species_inputs.mass_in_amu is not None:
        pyrox_settings["mass"] = species_inputs.mass_in_amu
    if grid_inputs.resolving_power is not None:
        pyrox_settings["resolution"] = grid_inputs.resolving_power
    if grid_inputs.wavenumber_spacing_in_per_cm is not None:
        pyrox_settings["delta_nu"] = grid_inputs.wavenumber_spacing_in_per_cm
    if grid_inputs.adaptive_wavenumber_grid:
        pyrox_settings["adaptive_nu_grid"] = True
    if isinstance(wing_cutoff_inputs, VoigtWidthMultipleWingCutoffInputs):
        pyrox_settings["wing_cutoff_max"] = wing_cutoff_inputs.maximum_in_per_cm

    perturber_information: dict[str, dict[str, Any]] | None = (
        build_perturber_information(
            species_inputs,
            species_inputs.perturber_volume_mixing_ratios
            or crosssection_inputs.perturber_volume_mixing_ratios,
            input_directory,
        )
    )
    if perturber_information is not None:
        pyrox_settings["perturber_info"] = perturber_information

    pyrox_settings |= species_inputs.additional_settings

    return pyrox_settings


# TODO: docstring
def write_slurm_array_script(
    crosssection_inputs: PyROXCrosssectionInputs,
    species_inputs: PyROXSpeciesInputs,
    machine_specification: MachineSpecification,
    specification_filepath: Path,
    machine_arguments: str,
    script_filepath: Path,
) -> None:
    if machine_specification.line_list_directory is None:
        raise ValueError("The machine needs a line_list_directory for pyROX runs.")

    number_of_transition_files: int = len(
        list_transition_filepaths(
            species_inputs,
            Path(machine_specification.line_list_directory)
            / species_inputs.input_subdirectory,
        )
    )
    cluster_inputs: PyROXClusterInputs = crosssection_inputs.cluster
    log_directory: str = f"{machine_specification.scratch_directory_base}/joblogs/pyrox"
    mail_lines: str = (
        f"#SBATCH --mail-user={machine_specification.mail_user}\n"
        "#SBATCH --mail-type=END,FAIL\n"
        if machine_specification.mail_user is not None
        else ""
    )

    script_text: str = f"""#!/bin/bash

#SBATCH --job-name=pyrox_{species_inputs.name}
#SBATCH --output={log_directory}/%x_%A_%a.out
#SBATCH --error={log_directory}/%x_%A_%a.err
{mail_lines}#SBATCH --account={machine_specification.slurm_account}
#SBATCH --partition={cluster_inputs.partition}
#SBATCH --time={cluster_inputs.time_limit}
#SBATCH --cpus-per-task={cluster_inputs.cpus_per_task}
#SBATCH --mem-per-cpu={cluster_inputs.memory_per_cpu}
#SBATCH --array=0-{number_of_transition_files - 1}%{cluster_inputs.maximum_concurrent_tasks}

# One transition file per task; submit from the repository root, which the paths
# below are relative to. Combine afterwards with
# python -m potluck.opacities.combine_pyrox_transition_outputs (a sum over files).
{machine_specification.environment_setup.strip()}

file_index=$SLURM_ARRAY_TASK_ID
python -m potluck.opacities.calculate_pyrox_crosssections {specification_filepath} \\
    --species {species_inputs.name} {machine_arguments} --calculate \\
    --files-range ${{file_index}} $((file_index + 1))
"""
    script_filepath.write_text(script_text)
    print(f"Wrote {script_filepath} ({number_of_transition_files} array tasks).")


# TODO: docstring
def main(argument_list: Sequence[str] | None = None) -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("specification_filepath", type=Path)
    parser.add_argument("--species", required=True)
    parser.add_argument("--machines-file", type=Path, default=None)
    parser.add_argument("--machine", default=None)
    parser.add_argument("--line-list-directory", type=Path, default=None)
    parser.add_argument("--crosssection-directory", type=Path, default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--calculate", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress-bar", action="store_true")
    parser.add_argument("--files-range", type=int, nargs=2, default=None)
    parser.add_argument("--write-slurm-array-script", type=Path, default=None)
    arguments: argparse.Namespace = parser.parse_args(argument_list)

    crosssection_inputs: PyROXCrosssectionInputs = load_pyrox_crosssection_inputs(
        arguments.specification_filepath
    )
    species_inputs: PyROXSpeciesInputs = find_species_inputs(
        crosssection_inputs, arguments.species
    )

    machine_specification: MachineSpecification | None = (
        load_machine_specification(arguments.machines_file, arguments.machine)
        if arguments.machines_file is not None
        else None
    )

    if arguments.write_slurm_array_script is not None:
        if machine_specification is None:
            raise ValueError(
                "Writing a Slurm script needs --machines-file and --machine."
            )
        write_slurm_array_script(
            crosssection_inputs,
            species_inputs,
            machine_specification,
            specification_filepath=arguments.specification_filepath,
            machine_arguments=(
                f"--machines-file {arguments.machines_file} --machine {arguments.machine}"
            ),
            script_filepath=arguments.write_slurm_array_script,
        )
        return

    line_list_directory: Path | None = arguments.line_list_directory or (
        Path(machine_specification.line_list_directory)
        if machine_specification is not None
        and machine_specification.line_list_directory is not None
        else None
    )
    crosssection_directory: Path | None = arguments.crosssection_directory or (
        Path(machine_specification.crosssection_directory)
        if machine_specification is not None
        and machine_specification.crosssection_directory is not None
        else None
    )
    if line_list_directory is None or crosssection_directory is None:
        raise ValueError(
            "Give the line-list and cross-section directories, either in the machines "
            "file or as --line-list-directory and --crosssection-directory."
        )

    pyrox_configuration = utils.update_config_with_args(
        None,
        **build_pyrox_settings(
            crosssection_inputs,
            species_inputs,
            line_list_directory,
            crosssection_directory,
        ),
    )

    pyrox_data = cross_sections.load_data_object(
        pyrox_configuration, download=arguments.download
    )
    if arguments.calculate:
        pyrox_data.calculate_temporary_outputs(
            progress_bar=arguments.progress_bar,
            files_range=arguments.files_range,
            overwrite=arguments.overwrite,
        )
    if arguments.save:
        pyrox_data.save_combined_outputs(
            progress_bar=arguments.progress_bar, overwrite=arguments.overwrite
        )


if __name__ == "__main__":
    main()
