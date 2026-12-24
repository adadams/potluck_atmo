import argparse
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import msgspec
import numpy as np
import xarray as xr
from jaxtyping import Float
from matplotlib.colors import to_hex

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.forward_model.model_builders.build_model_with_uniform_chemistry_jax import (
    TEMPERATURE_BUMP_PARAMETER_NAMES,
)
from potluck.forward_model.model_builders.build_model_with_uniform_chemistry_with_material_slab_clouds import (
    EvenlyLogSpacedPressureProfileInputs,
    ureg,
)
from potluck.inference.retrieval.case_reference_model import (
    find_model_inputs_filepath,
    load_model_inputs,
)
from potluck.inference.retrieval.case_setup_jax import CASE_TEMPERATURE_PROFILE_NODES
from potluck.inference.retrieval.case_specification import (
    CASE_SPECIFICATION_FILENAME,
    CaseSpecification,
    load_case_specification,
)
from potluck.physics.material.clouds.cloud_metrics import (
    convert_cloud_remaining_fraction_to_thickness,
)
from potluck.plotting.merged_figure import (
    ContributionSpeciesConfig,
    HistogramInsetConfig,
    MergedFigureConfig,
    create_merged_figure,
)
from potluck.plotting.model_versus_data import (
    concatenate_spectral_groups_by_wavelength,
    order_spectral_groups_by_wavelength,
    plot_model_versus_data_by_spectral_group,
)
from potluck.plotting.temperature_profiles import (
    calculate_temperature_profile_percentiles,
    plot_temperature_profile_ranges,
)

PLOTTING_STYLE_FILEPATH: Final[Path] = Path(__file__).parent / "arthur.mplstyle"

SPECTRAL_GROUP_COLORMAP_RANGE: Final[tuple[float, float]] = (0.95, 0.45)

FIGURE_NAMES: Final[tuple[str, ...]] = (
    "temperature_profiles",
    "model_versus_data",
    "merged_figure",
)


class ContributionSpeciesSpecification(msgspec.Struct, kw_only=True):
    species_name: str
    rgb_color: tuple[float, float, float]
    colormap: str
    label: str
    label_position: tuple[float, float] | None = None
    max_alpha: float = 1.0
    zorder: int = 1
    is_cloud: bool = False


class HistogramSpecification(msgspec.Struct, kw_only=True):
    variable_name: str
    label: str
    unit: str = ""
    integer_format: bool = False
    position: tuple[float, float] = (0.0, 0.0)


class CasePlottingSpecification(msgspec.Struct, kw_only=True):
    model_label: str = "Calibrated emission model"
    data_label: str = "Calibrated data"
    unit_scale_factor: int = 9
    model_spectral_group_colors: dict[str, str] = msgspec.field(default_factory=dict)
    data_spectral_group_colors: dict[str, str] = msgspec.field(default_factory=dict)
    model_colormap: str = "Blues"
    data_colormap: str = "Oranges"
    spectral_group_wavelength_ranges_in_microns: dict[str, tuple[float, float]] = (
        msgspec.field(default_factory=dict)
    )
    temperature_profile_color: str = "firebrick"
    zoomed_wavelength_ranges_in_microns: dict[str, tuple[float, float]] = msgspec.field(
        default_factory=dict
    )
    zoomed_flux_ranges: dict[str, tuple[float, float]] = msgspec.field(
        default_factory=dict
    )
    contribution_species: list[ContributionSpeciesSpecification] = msgspec.field(
        default_factory=list
    )
    cloud_label_wavelength_in_microns: float | None = None
    upper_left_histograms: list[HistogramSpecification] = msgspec.field(
        default_factory=lambda: [
            HistogramSpecification(variable_name="c_to_o", label="C/O"),
            HistogramSpecification(variable_name="metallicity", label="[M/H]"),
            HistogramSpecification(
                variable_name="Teff",
                label=r"$T_\mathrm{eff}$",
                unit="K",
                integer_format=True,
            ),
        ]
    )
    inset_histograms: list[HistogramSpecification] = msgspec.field(default_factory=list)


# TODO: docstring
def load_case_plotting_specification(
    plotting_specification_filepath: Path | None,
) -> CasePlottingSpecification:
    plotting_specification: CasePlottingSpecification = (
        msgspec.toml.decode(
            plotting_specification_filepath.read_bytes(),
            type=CasePlottingSpecification,
        )
        if plotting_specification_filepath is not None
        else CasePlottingSpecification()
    )

    return plotting_specification


# TODO: docstring
def assign_spectral_group_colors(
    spectral_groups: list[str],
    chosen_colors: dict[str, str],
    colormap_name: str,
) -> dict[str, str]:
    colormap_positions: Float[np.ndarray, " spectral_group"] = np.linspace(
        *SPECTRAL_GROUP_COLORMAP_RANGE, len(spectral_groups)
    )
    shades_by_group: list[str] = [
        to_hex(color) for color in plt.get_cmap(colormap_name)(colormap_positions)
    ]

    spectral_group_colors: dict[str, str] = {
        spectral_group: chosen_colors.get(spectral_group, shade)
        for spectral_group, shade in zip(spectral_groups, shades_by_group)
    }

    return spectral_group_colors


# TODO: docstring
def convert_pressure_profile_inputs_to_log10_pressures_in_bar(
    pressure_profile_inputs: EvenlyLogSpacedPressureProfileInputs,
) -> Float[np.ndarray, " level"]:
    log10_pressures_in_given_units: Float[np.ndarray, " level"] = np.linspace(
        pressure_profile_inputs.shallowest_log10_pressure,
        pressure_profile_inputs.deepest_log10_pressure,
        pressure_profile_inputs.number_of_levels,
    )

    log10_pressures_in_bar: Float[np.ndarray, " level"] = (
        log10_pressures_in_given_units
        + np.log10(ureg(pressure_profile_inputs.units).to("bar").magnitude)
    )

    return log10_pressures_in_bar


# TODO: docstring
def calculate_cloud_spans_in_log10_bar(
    case_specification: CaseSpecification,
    maximum_likelihood_results: DatasetWithDimensions[""],
    deepest_log10_pressure_in_bar: float,
) -> dict[str, tuple[float, float]]:
    cloud_spans_by_species: dict[str, tuple[float, float]] = {}

    for cloud_specification in case_specification.clouds:
        prefix: str = cloud_specification.parameter_prefix
        cloud_top_log10_pressure_in_cgs: float = (
            float(
                maximum_likelihood_results[
                    f"{prefix}_log10_unit_optical_depth_pressure"
                ].item()
            )
            + np.log10(
                float(
                    maximum_likelihood_results[f"{prefix}_top_pressure_fraction"].item()
                )
            )
            if cloud_specification.density_parameterization
            == "log10_unit_optical_depth_pressure"
            else float(
                maximum_likelihood_results[f"{prefix}_top_log10_pressure"].item()
            )
        )
        cloud_top_log10_pressure_in_bar: float = cloud_top_log10_pressure_in_cgs - 6.0
        thickness_relative_to_remaining_pressures: float = float(
            maximum_likelihood_results[
                f"{prefix}_thickness_relative_to_remaining_pressures"
            ].item()
        )

        cloud_log10_thickness: float = convert_cloud_remaining_fraction_to_thickness(
            cloud_top_log10_pressure_in_bar,
            thickness_relative_to_remaining_pressures,
            deepest_log10_pressure_in_bar,
        )
        cloud_bottom_log10_pressure_in_bar: float = (
            cloud_top_log10_pressure_in_bar + cloud_log10_thickness
        )

        cloud_spans_by_species[cloud_specification.species] = (
            cloud_top_log10_pressure_in_bar,
            cloud_bottom_log10_pressure_in_bar,
        )

    return cloud_spans_by_species


# TODO: docstring
def build_contribution_species_configs(
    contribution_species: list[ContributionSpeciesSpecification],
    cloud_spans_by_species: dict[str, tuple[float, float]],
    cloud_label_wavelength_in_microns: float,
) -> list[ContributionSpeciesConfig]:
    contribution_species_configs: list[ContributionSpeciesConfig] = []

    for species in contribution_species:
        if species.is_cloud and species.species_name not in cloud_spans_by_species:
            continue

        label_position: tuple[float, float] | None = species.label_position

        if label_position is None:
            if species.species_name not in cloud_spans_by_species:
                raise ValueError(
                    f"Contribution species {species.species_name!r} needs a "
                    "label_position, since it is not one of the case's clouds."
                )

            cloud_top, cloud_bottom = cloud_spans_by_species[species.species_name]
            label_position = (
                cloud_label_wavelength_in_microns,
                (cloud_top + cloud_bottom) / 2,
            )

        contribution_species_configs.append(
            ContributionSpeciesConfig(
                **{
                    **msgspec.structs.asdict(species),
                    "label_position": label_position,
                }
            )
        )

    return contribution_species_configs


# TODO: docstring
def plot_case_results(
    case_directory: Path,
    plotting_specification: CasePlottingSpecification,
    output_directory: Path,
    figure_names: tuple[str, ...] = FIGURE_NAMES,
) -> None:
    case_specification: CaseSpecification = load_case_specification(
        case_directory / CASE_SPECIFICATION_FILENAME
    )
    results_prefix: str = f"{case_specification.model_ID}_{case_specification.run_date}"
    output_directory.mkdir(parents=True, exist_ok=True)

    reconstituted_results: DatasetWithDimensions[" sample"] = xr.open_dataset(
        case_directory / f"{results_prefix}_reconstituted_results.nc"
    )
    maximum_likelihood_reconstituted_results: DatasetWithDimensions[""] = (
        xr.open_dataset(
            case_directory / f"{results_prefix}_MLE_reconstituted_results.nc"
        )
    )

    temperature_node_names: list[str] = list(
        CASE_TEMPERATURE_PROFILE_NODES.temperature_names
    )
    log10_pressure_nodes_in_cgs: Float[np.ndarray, " node"] = np.array(
        CASE_TEMPERATURE_PROFILE_NODES.log10_pressures_in_cgs, dtype=np.float64
    )
    temperature_smoothing_parameter: float = (
        CASE_TEMPERATURE_PROFILE_NODES.smoothing_parameter
    )
    temperature_bump_parameter_names: list[str] = (
        list(TEMPERATURE_BUMP_PARAMETER_NAMES)
        if case_specification.atmosphere.temperature_model_name == "monotonic_with_bump"
        else []
    )

    profile_log10_pressures_in_bar: Float[np.ndarray, " level"] = (
        convert_pressure_profile_inputs_to_log10_pressures_in_bar(
            load_model_inputs(
                find_model_inputs_filepath(case_directory)
            ).pressure_profile
        )
    )
    deepest_log10_pressure_in_bar: float = float(profile_log10_pressures_in_bar[-1])

    if "temperature_profiles" in figure_names:
        temperature_profile_percentiles: DatasetWithDimensions[
            "percentile pressure"
        ] = calculate_temperature_profile_percentiles(
            reconstituted_results,
            maximum_likelihood_reconstituted_results,
            temperature_node_names,
            log10_pressure_nodes_in_cgs,
            profile_log10_pressures_in_bar,
            temperature_smoothing_parameter,
            temperature_bump_parameter_names=temperature_bump_parameter_names,
        )
        temperature_profile_percentiles.to_netcdf(
            output_directory / f"{results_prefix}_TP_profile_percentiles.nc"
        )
        plot_temperature_profile_ranges(
            temperature_profile_percentiles,
            color=plotting_specification.temperature_profile_color,
            figure_filepath=output_directory
            / f"{results_prefix}_TP_profile_ranges.pdf",
        )

    if not {"model_versus_data", "merged_figure"} & set(figure_names):
        return

    model_and_data: DatasetWithDimensions[" wavelength"] = xr.open_dataset(
        case_directory / f"{results_prefix}_MLE_model_and_data.nc"
    )
    data: DatasetWithDimensions[" wavelength"] = xr.open_dataset(
        case_directory / case_specification.data.data_filename
    )

    spectral_groups: list[str] = order_spectral_groups_by_wavelength(data)
    model_spectral_group_colors: dict[str, str] = assign_spectral_group_colors(
        spectral_groups,
        plotting_specification.model_spectral_group_colors,
        plotting_specification.model_colormap,
    )
    data_spectral_group_colors: dict[str, str] = assign_spectral_group_colors(
        spectral_groups,
        plotting_specification.data_spectral_group_colors,
        plotting_specification.data_colormap,
    )

    if "model_versus_data" in figure_names:
        plot_model_versus_data_by_spectral_group(
            model_and_data,
            data,
            model_spectral_group_colors=model_spectral_group_colors,
            data_spectral_group_colors=data_spectral_group_colors,
            model_label=plotting_specification.model_label,
            data_label=plotting_specification.data_label,
            unit_scale_factor=plotting_specification.unit_scale_factor,
            figure_filepath_stem=output_directory / f"{results_prefix}_model_vs_data",
            zoomed_wavelength_ranges_in_microns=(
                plotting_specification.zoomed_wavelength_ranges_in_microns
            ),
            zoomed_flux_ranges=plotting_specification.zoomed_flux_ranges,
        )

    if "merged_figure" in figure_names:
        maximum_likelihood_results: DatasetWithDimensions[""] = xr.open_dataset(
            case_directory / f"{results_prefix}_MLE_results.nc"
        )
        contribution_function: DataArrayWithDimensions[
            "wavelength pressure species"
        ] = xr.open_dataset(
            case_directory / f"{results_prefix}_contribution_functions.nc"
        )["contribution_function"]

        cloud_spans_by_species: dict[str, tuple[float, float]] = (
            calculate_cloud_spans_in_log10_bar(
                case_specification,
                maximum_likelihood_results,
                deepest_log10_pressure_in_bar,
            )
        )

        spectral_group_wavelength_ranges_in_microns: dict[str, tuple[float, float]] = {
            spectral_group: plotting_specification.spectral_group_wavelength_ranges_in_microns.get(
                spectral_group,
                (
                    float(data_group.wavelength.min()),
                    float(data_group.wavelength.max()),
                ),
            )
            for spectral_group, data_group in (
                (spectral_group, data.groupby("spectral_group")[spectral_group])
                for spectral_group in spectral_groups
            )
        }

        data_wavelengths_in_microns: Float[np.ndarray, " data_point"] = (
            data.wavelength.to_numpy()
        )
        cloud_label_wavelength_in_microns: float = (
            plotting_specification.cloud_label_wavelength_in_microns
            if plotting_specification.cloud_label_wavelength_in_microns is not None
            else float(
                data_wavelengths_in_microns.min()
                + 0.9
                * (
                    data_wavelengths_in_microns.max()
                    - data_wavelengths_in_microns.min()
                )
            )
        )

        merged_figure_config: MergedFigureConfig = MergedFigureConfig(
            unit_scale_factor=plotting_specification.unit_scale_factor,
            model_label=plotting_specification.model_label,
            data_label=plotting_specification.data_label,
            spectral_groups=spectral_group_wavelength_ranges_in_microns,
            model_spectral_group_colors=model_spectral_group_colors,
            data_spectral_group_colors=data_spectral_group_colors,
            cloud_spans_by_species=cloud_spans_by_species,
            cloud_colors_by_species={
                species.species_name: species.rgb_color
                for species in plotting_specification.contribution_species
                if species.is_cloud
            },
            lower_row_deepest_log10_pressure_bar=deepest_log10_pressure_in_bar,
            profile_log10_pressures_in_bar=profile_log10_pressures_in_bar,
            log_pressure_nodes_cgs=log10_pressure_nodes_in_cgs,
            TP_node_variable_names=temperature_node_names,
            smoothing_parameter=temperature_smoothing_parameter,
            temperature_bump_parameter_names=temperature_bump_parameter_names,
            contribution_species=build_contribution_species_configs(
                plotting_specification.contribution_species,
                cloud_spans_by_species,
                cloud_label_wavelength_in_microns,
            ),
        )

        create_merged_figure(
            config=merged_figure_config,
            calibrated_emission_model=concatenate_spectral_groups_by_wavelength(
                model_and_data.calibrated_emission_model
            ),
            calibrated_data=concatenate_spectral_groups_by_wavelength(data),
            model_and_data=model_and_data,
            reconstituted_results=reconstituted_results,
            MLE_reconstituted_results=maximum_likelihood_reconstituted_results,
            contribution_function=contribution_function,
            output_filepath=output_directory / f"{results_prefix}_merged_figure.pdf",
            upper_left_histograms=[
                HistogramInsetConfig(**msgspec.structs.asdict(histogram))
                for histogram in plotting_specification.upper_left_histograms
            ],
            inset_histograms=[
                HistogramInsetConfig(**msgspec.structs.asdict(histogram))
                for histogram in plotting_specification.inset_histograms
            ],
        )


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(
        description="Plot a retrieval case's T-P profiles, model versus data, and "
        "merged figure from its postprocessed results."
    )
    argument_parser.add_argument("case_directory", type=Path)
    argument_parser.add_argument("--plotting-specification", type=Path, default=None)
    argument_parser.add_argument("--output-directory", type=Path, default=None)
    argument_parser.add_argument(
        "--figures", nargs="+", choices=FIGURE_NAMES, default=list(FIGURE_NAMES)
    )
    arguments = argument_parser.parse_args()

    plt.style.use(PLOTTING_STYLE_FILEPATH)

    plot_case_results(
        arguments.case_directory,
        load_case_plotting_specification(arguments.plotting_specification),
        arguments.output_directory or arguments.case_directory,
        tuple(arguments.figures),
    )
