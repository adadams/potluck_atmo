import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from jaxtyping import Bool, Float
from matplotlib.gridspec import GridSpec

from potluck.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.model_builders.build_model_with_uniform_chemistry_jax import (
    TEMPERATURE_BUMP_PARAMETER_NAMES,
)
from potluck.plotting.merged_figure import (
    MergedFigureConfig,
    plot_residuals,
    plot_spectrum,
    plot_temperature_pressure_profile,
)
from potluck.plotting.model_versus_data import (
    concatenate_spectral_groups_by_wavelength,
    order_spectral_groups_by_wavelength,
)
from potluck.plotting.plot_case_results import (
    PLOTTING_STYLE_FILEPATH,
    CasePlottingSpecification,
    assign_spectral_group_colors,
    calculate_cloud_spans_in_log10_bar,
    convert_pressure_profile_inputs_to_log10_pressures_in_bar,
    load_case_plotting_specification,
)
from potluck.retrieval.case_reference_model import (
    find_model_inputs_filepath,
    load_model_inputs,
)
from potluck.retrieval.case_setup_jax import (
    CASE_TEMPERATURE_PROFILE_NODES,
    build_parameter_specifications,
)
from potluck.retrieval.case_specification import (
    CASE_SPECIFICATION_FILENAME,
    CaseSpecification,
    load_case_specification,
)
from potluck.retrieval.parameters import ParameterSpecification
from potluck.temperature.models import (
    create_free_temperature_nodes_from_samples,
    create_monotonic_temperature_nodes_from_HD106906b_samples,
)

# Plots the minimum chi-squared of a case (written by
# potluck.retrieval.minimize_chi_squared_for_case) in the layout of the merged figure:
# the parameters and their standard errors as a table, the model against the data, the
# residuals, and the T-P profiles of draws from the Gaussian of the chosen covariance.
#   python -m potluck.plotting.plot_chi_squared_minimum CASE_DIRECTORY \
#       [--covariance-variant scaled_with_uniform_priors]

TEMPERATURE_SAMPLE_PARAMETER_NAMES: Final[tuple[str, ...]] = (
    "photospheric_temperature_3bar",
    "scaled_temperature_1bar",
    "scaled_temperature_0p1bar",
    "scaled_temperature_0p01bar",
    "scaled_temperature_0p001bar",
    "scaled_temperature_0p0001bar",
    "scaled_temperature_10bar",
    "scaled_temperature_30bar",
    "scaled_temperature_100bar",
)
DERIVED_QUANTITY_LABELS: Final[dict[str, str]] = {
    "effective_temperature_in_K": "Teff (K)",
    "C_to_O_ratio": "C/O",
    "metallicity": "[M/H]",
}
# A standard error this large a fraction of the prior range means the data add little
# to the prior; a uniform prior alone gives range / sqrt(12), about 0.29 of it.
PRIOR_DOMINATED_FRACTION_OF_RANGE: Final[float] = 0.2
MINIMUM_NUMBER_OF_ACCEPTED_DRAWS: Final[int] = 200


# TODO: docstring
def build_model_and_data_from_chi_squared_minimum(
    data: DatasetWithDimensions[" wavelength"],
    chi_squared_minimum: dict,
    uncertainty_scale_factor: float,
) -> DatasetWithDimensions[" wavelength"]:
    model_and_data: DatasetWithDimensions[" wavelength"] = xr.Dataset(
        data_vars={
            "calibrated_emission_model": (
                ("wavelength",),
                np.array(chi_squared_minimum["best_fit_model_fluxes"]),
            ),
            "data": data.emission_flux,
            "data_uncertainty": data.emission_flux_uncertainty,
            "inflated_data_uncertainty": data.emission_flux_uncertainty
            * uncertainty_scale_factor,
        },
        coords=data.coords,
    )

    return model_and_data


# TODO: docstring
def draw_temperature_parameters_from_covariance(
    chi_squared_minimum: dict,
    covariance_variant: str,
    parameter_specifications_by_name: dict[str, ParameterSpecification],
    number_of_draws: int,
    random_number_generator: np.random.Generator,
    temperature_parameter_names: Sequence[str] = TEMPERATURE_SAMPLE_PARAMETER_NAMES,
) -> dict[str, Float[np.ndarray, " draw"]]:
    fitted_parameter_names: list[str] = chi_squared_minimum["fitted_parameter_names"]
    temperature_indices: list[int] = [
        fitted_parameter_names.index(parameter_name)
        for parameter_name in temperature_parameter_names
    ]

    temperature_covariance: Float[np.ndarray, "node node"] = np.array(
        chi_squared_minimum["covariance_variants"][covariance_variant]["covariance"]
    )[np.ix_(temperature_indices, temperature_indices)]
    best_fit_temperature_parameters: Float[np.ndarray, " node"] = np.array(
        [
            chi_squared_minimum["best_parameters"][parameter_name]
            for parameter_name in temperature_parameter_names
        ]
    )

    draws: Float[np.ndarray, "draw node"] = random_number_generator.multivariate_normal(
        best_fit_temperature_parameters, temperature_covariance, size=number_of_draws
    )

    lower_bounds: Float[np.ndarray, " node"] = np.array(
        [
            parameter_specifications_by_name[parameter_name].lower_bound
            for parameter_name in temperature_parameter_names
        ]
    )
    upper_bounds: Float[np.ndarray, " node"] = np.array(
        [
            parameter_specifications_by_name[parameter_name].upper_bound
            for parameter_name in temperature_parameter_names
        ]
    )
    draws_within_bounds: Bool[np.ndarray, " draw"] = np.all(
        (draws >= lower_bounds) & (draws <= upper_bounds), axis=1
    )
    number_of_accepted_draws: int = int(np.sum(draws_within_bounds))
    print(
        f"{number_of_accepted_draws} of {number_of_draws} T-P draws are within the "
        "prior bounds."
    )
    if number_of_accepted_draws < MINIMUM_NUMBER_OF_ACCEPTED_DRAWS:
        raise ValueError(
            f"Only {number_of_accepted_draws} T-P draws are within the prior bounds; "
            "draw more."
        )

    accepted_draws_by_parameter: dict[str, Float[np.ndarray, " draw"]] = {
        parameter_name: draws[draws_within_bounds, node_index]
        for node_index, parameter_name in enumerate(temperature_parameter_names)
    }

    return accepted_draws_by_parameter


# TODO: docstring
def convert_temperature_parameters_to_nodes(
    temperature_parameters_by_name: dict[str, Float[np.ndarray, "*shape"]],
    case_specification: CaseSpecification,
    lower_temperature_bound: float,
    upper_temperature_bound: float,
) -> DatasetWithDimensions["*shape"]:
    temperature_model_name: str = case_specification.atmosphere.temperature_model_name
    temperature_parameters: list[Float[np.ndarray, "*shape"]] = [
        temperature_parameters_by_name[parameter_name]
        for parameter_name in TEMPERATURE_SAMPLE_PARAMETER_NAMES
    ]

    temperature_nodes: Float[np.ndarray, "node ..."] = (
        create_free_temperature_nodes_from_samples(
            *temperature_parameters,
            lower_temperature_bound,
            upper_temperature_bound,
            case_specification.atmosphere.maximum_temperature_node_step,
        )
        if temperature_model_name == "free"
        else create_monotonic_temperature_nodes_from_HD106906b_samples(
            *temperature_parameters,
            lower_temperature_bound,
            upper_temperature_bound,
        )
    )

    sample_dimensions: tuple[str, ...] = (
        ("sample",) if temperature_nodes.ndim > 1 else ()
    )
    temperature_nodes_by_name: DatasetWithDimensions["*shape"] = xr.Dataset(
        {
            node_name: (sample_dimensions, node_temperatures)
            for node_name, node_temperatures in zip(
                CASE_TEMPERATURE_PROFILE_NODES.temperature_names, temperature_nodes
            )
        }
    )

    return temperature_nodes_by_name


# TODO: docstring
def build_parameter_table_lines(
    chi_squared_minimum: dict,
    covariance_variant: str,
    parameter_specifications_by_name: dict[str, ParameterSpecification],
) -> list[str]:
    covariance_results: dict = chi_squared_minimum["covariance_variants"][
        covariance_variant
    ]
    parameters_at_bounds: list[str] = chi_squared_minimum["parameters_at_bounds"]
    name_width: int = max(
        len(parameter_name)
        for parameter_name in chi_squared_minimum["fitted_parameter_names"]
    )

    table_lines: list[str] = [
        (
            f"chi-squared {chi_squared_minimum['data_chi_squared']:.1f} for "
            f"{chi_squared_minimum['number_of_data_points']} points "
            f"(reduced {chi_squared_minimum['reduced_data_chi_squared']:.2f})"
        ),
        f"standard errors: {covariance_variant}",
        "",
    ]

    for derived_quantity_name, derived_quantity in chi_squared_minimum.get(
        "derived_quantities", {}
    ).items():
        standard_error: float = covariance_results["derived_quantity_standard_errors"][
            derived_quantity_name
        ]
        derived_quantity_label: str = DERIVED_QUANTITY_LABELS.get(
            derived_quantity_name, derived_quantity_name
        )
        table_lines.append(
            f"{derived_quantity_label:<{name_width}s}"
            f"{derived_quantity:>10.4g} +/- {standard_error:<9.3g}"
        )
    table_lines.append("")

    for parameter_name in chi_squared_minimum["fitted_parameter_names"]:
        best_fit_value: float = chi_squared_minimum["best_parameters"][parameter_name]
        standard_error: float = covariance_results["standard_errors"][parameter_name]
        parameter_specification: ParameterSpecification = (
            parameter_specifications_by_name[parameter_name]
        )
        prior_range: float = (
            parameter_specification.upper_bound - parameter_specification.lower_bound
        )

        flags: list[str] = []
        if parameter_name in parameters_at_bounds:
            flags.append("bound")
        if standard_error > PRIOR_DOMINATED_FRACTION_OF_RANGE * prior_range:
            flags.append("prior")

        table_lines.append(
            f"{parameter_name:<{name_width}s}"
            f"{best_fit_value:>10.4g} +/- {standard_error:<9.3g}"
            + (f" [{', '.join(flags)}]" if flags else "")
        )

    table_lines += [
        "",
        (
            "[bound]: at a prior bound; [prior]: standard error over "
            f"{PRIOR_DOMINATED_FRACTION_OF_RANGE:g} of the prior range"
        ),
    ]

    return table_lines


# TODO: docstring
def plot_chi_squared_minimum(
    case_directory: Path,
    chi_squared_minimum_filepath: Path,
    covariance_variant: str,
    plotting_specification: CasePlottingSpecification,
    output_filepath: Path,
    number_of_draws: int,
    random_seed: int,
) -> None:
    case_specification: CaseSpecification = load_case_specification(
        case_directory / CASE_SPECIFICATION_FILENAME
    )
    chi_squared_minimum: dict = json.loads(chi_squared_minimum_filepath.read_text())

    _, all_parameter_specifications = build_parameter_specifications(case_specification)
    parameter_specifications_by_name: dict[str, ParameterSpecification] = {
        parameter_specification.name: parameter_specification
        for parameter_specification in all_parameter_specifications
    }

    model_inputs = load_model_inputs(find_model_inputs_filepath(case_directory))
    profile_log10_pressures_in_bar: Float[np.ndarray, " level"] = (
        convert_pressure_profile_inputs_to_log10_pressures_in_bar(
            model_inputs.pressure_profile
        )
    )
    deepest_log10_pressure_in_bar: float = float(profile_log10_pressures_in_bar[-1])
    lower_temperature_bound: float = float(
        model_inputs.temperature_profile.model_inputs.lower_temperature_bound
    )
    upper_temperature_bound: float = float(
        model_inputs.temperature_profile.model_inputs.upper_temperature_bound
    )

    data: DatasetWithDimensions[" wavelength"] = xr.open_dataset(
        case_directory / case_specification.data.data_filename
    )
    # The scaled variants treat the reduced chi-squared as a common error inflation, so
    # the residuals are shown against both the data's own and the scaled uncertainties.
    uncertainty_scale_factor: float = (
        np.sqrt(chi_squared_minimum["reduced_data_chi_squared"])
        if covariance_variant.startswith("scaled")
        else 1.0
    )
    model_and_data: DatasetWithDimensions[" wavelength"] = (
        build_model_and_data_from_chi_squared_minimum(
            data, chi_squared_minimum, uncertainty_scale_factor
        )
    )

    spectral_groups: list[str] = order_spectral_groups_by_wavelength(data)
    best_fit_results: DatasetWithDimensions[""] = xr.Dataset(
        chi_squared_minimum["best_parameters"]
    )

    temperature_bump_parameter_names: list[str] = (
        list(TEMPERATURE_BUMP_PARAMETER_NAMES)
        if case_specification.atmosphere.temperature_model_name == "monotonic_with_bump"
        else []
    )
    temperature_draws_by_parameter: dict[str, Float[np.ndarray, " draw"]] = (
        draw_temperature_parameters_from_covariance(
            chi_squared_minimum,
            covariance_variant,
            parameter_specifications_by_name,
            number_of_draws,
            np.random.default_rng(random_seed),
            [*TEMPERATURE_SAMPLE_PARAMETER_NAMES, *temperature_bump_parameter_names],
        )
    )
    temperature_draws: DatasetWithDimensions[" sample"] = (
        convert_temperature_parameters_to_nodes(
            temperature_draws_by_parameter,
            case_specification,
            lower_temperature_bound,
            upper_temperature_bound,
        ).assign(
            log_weight=(
                ("sample",),
                np.zeros(
                    len(temperature_draws_by_parameter["scaled_temperature_1bar"])
                ),
            ),
            **{
                parameter_name: (
                    ("sample",),
                    temperature_draws_by_parameter[parameter_name],
                )
                for parameter_name in temperature_bump_parameter_names
            },
        )
    )
    best_fit_temperature_nodes: DatasetWithDimensions[""] = (
        convert_temperature_parameters_to_nodes(
            {
                parameter_name: np.asarray(best_fit_results[parameter_name].item())
                for parameter_name in TEMPERATURE_SAMPLE_PARAMETER_NAMES
            },
            case_specification,
            lower_temperature_bound,
            upper_temperature_bound,
        ).assign(
            {
                parameter_name: best_fit_results[parameter_name]
                for parameter_name in temperature_bump_parameter_names
            }
        )
    )

    merged_figure_config: MergedFigureConfig = MergedFigureConfig(
        unit_scale_factor=plotting_specification.unit_scale_factor,
        model_label="Minimum chi-squared model",
        data_label=plotting_specification.data_label,
        model_spectral_group_colors=assign_spectral_group_colors(
            spectral_groups,
            plotting_specification.model_spectral_group_colors,
            plotting_specification.model_colormap,
        ),
        data_spectral_group_colors=assign_spectral_group_colors(
            spectral_groups,
            plotting_specification.data_spectral_group_colors,
            plotting_specification.data_colormap,
        ),
        cloud_spans=list(
            calculate_cloud_spans_in_log10_bar(
                case_specification, best_fit_results, deepest_log10_pressure_in_bar
            ).values()
        )
        or None,
        lower_row_deepest_log10_pressure_bar=deepest_log10_pressure_in_bar,
        profile_log10_pressures_in_bar=profile_log10_pressures_in_bar,
        log_pressure_nodes_cgs=np.array(
            CASE_TEMPERATURE_PROFILE_NODES.log10_pressures_in_cgs, dtype=np.float64
        ),
        TP_node_variable_names=list(CASE_TEMPERATURE_PROFILE_NODES.temperature_names),
        smoothing_parameter=CASE_TEMPERATURE_PROFILE_NODES.smoothing_parameter,
        temperature_bump_parameter_names=temperature_bump_parameter_names,
    )

    figure: plt.Figure = plt.figure(figsize=merged_figure_config.figsize)
    grid: GridSpec = GridSpec(
        1,
        2,
        width_ratios=[2.2, 4],
        wspace=0.22,
        figure=figure,
    )
    left_grid = grid[0, 0].subgridspec(2, 1, height_ratios=[1.3, 1], hspace=0.1)
    right_grid = grid[0, 1].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.05)

    table_axis: plt.Axes = figure.add_subplot(left_grid[0, 0])
    temperature_pressure_axis: plt.Axes = figure.add_subplot(left_grid[1, 0])
    spectrum_axis: plt.Axes = figure.add_subplot(right_grid[0, 0])
    residual_axis: plt.Axes = figure.add_subplot(right_grid[1, 0], sharex=spectrum_axis)

    calibrated_emission_model: DataArrayWithDimensions[" wavelength"] = (
        concatenate_spectral_groups_by_wavelength(
            model_and_data.calibrated_emission_model
        )
    )
    plot_spectrum(
        spectrum_axis,
        calibrated_emission_model,
        concatenate_spectral_groups_by_wavelength(data),
        merged_figure_config,
    )
    plot_residuals(residual_axis, model_and_data, merged_figure_config)
    spectrum_axis.tick_params(axis="x", labelbottom=False)
    residual_axis.set_xlabel(
        r"Wavelength ($\mu$m)", fontsize=merged_figure_config.axis_label_fontsize
    )
    residual_axis.tick_params(
        axis="x",
        labelbottom=True,
        labelrotation=merged_figure_config.tick_rotation,
        labelsize=merged_figure_config.tick_label_fontsize,
    )
    for tick_label in residual_axis.get_xticklabels():
        tick_label.set_visible(True)

    plot_temperature_pressure_profile(
        temperature_pressure_axis,
        temperature_draws,
        best_fit_temperature_nodes,
        merged_figure_config,
        profile_log10_pressures_in_bar,
        merged_figure_config.log_pressure_nodes_cgs,
    )

    table_axis.set_axis_off()
    table_axis.text(
        0.0,
        1.0,
        "\n".join(
            build_parameter_table_lines(
                chi_squared_minimum,
                covariance_variant,
                parameter_specifications_by_name,
            )
        ),
        transform=table_axis.transAxes,
        ha="left",
        va="top",
        family="monospace",
        fontsize=9,
        usetex=False,
    )

    figure.savefig(output_filepath, bbox_inches="tight", dpi=150)
    plt.close(figure)
    print(f"Saved: {output_filepath}")


if __name__ == "__main__":
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser()
    argument_parser.add_argument("case_directory", type=Path)
    argument_parser.add_argument("--chi-squared-minimum-filepath", type=Path)
    argument_parser.add_argument(
        "--covariance-variant", default="scaled_with_uniform_priors"
    )
    argument_parser.add_argument("--plotting-specification", type=Path, default=None)
    argument_parser.add_argument("--output-filepath", type=Path, default=None)
    argument_parser.add_argument("--number-of-draws", type=int, default=20000)
    argument_parser.add_argument("--random-seed", type=int, default=0)
    arguments: argparse.Namespace = argument_parser.parse_args()

    case_directory: Path = arguments.case_directory.resolve()
    case_specification: CaseSpecification = load_case_specification(
        case_directory / CASE_SPECIFICATION_FILENAME
    )
    results_prefix: str = f"{case_specification.model_ID}_{case_specification.run_date}"

    plt.style.use(PLOTTING_STYLE_FILEPATH)

    plot_chi_squared_minimum(
        case_directory=case_directory,
        chi_squared_minimum_filepath=(
            arguments.chi_squared_minimum_filepath
            or case_directory / f"{results_prefix}_chi_squared_minimum.json"
        ),
        covariance_variant=arguments.covariance_variant,
        plotting_specification=load_case_plotting_specification(
            arguments.plotting_specification
        ),
        output_filepath=(
            arguments.output_filepath
            or case_directory
            / f"{results_prefix}_chi_squared_minimum_{arguments.covariance_variant}.pdf"
        ),
        number_of_draws=arguments.number_of_draws,
        random_seed=arguments.random_seed,
    )
