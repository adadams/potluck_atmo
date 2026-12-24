from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import h5py
import msgspec
import numpy as np
import xarray as xr
from corner import corner
from jax import numpy as jnp
from jaxtyping import Bool, Float, Shaped
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

import potluck.forward_model.model_builders.build_model_with_uniform_chemistry_with_material_slab_clouds as slab_cloud_model_builder
from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.constants_and_conversions import AMU_IN_GRAMS
from potluck.forward_model.model_builders.build_model_with_uniform_chemistry_jax import (
    TEMPERATURE_BUMP_PARAMETER_NAMES,
)
from potluck.forward_model.model_builders.build_model_with_uniform_chemistry_with_material_slab_clouds import (
    SlabCloudInputs,
    add_h_minus_species_to_gas_chemistry,
    create_cloud_inputs_from_samples,
    ureg,
)
from potluck.forward_model.model_builders.build_model_with_uniform_chemistry_with_material_slab_clouds_jax import (
    CloudReferenceExtinctionInputs,
)
from potluck.inference.model_statistics.calculate_goodness_of_fit_statistics import (
    calculate_reduced_chi_squared_statistic,
)
from potluck.inference.retrieval.case_reference_model import (
    ModelInputs,
    build_temperature_profile_from_model_inputs,
    resolve_cloud_opacity_catalog,
)
from potluck.inference.retrieval.case_setup_jax import (
    CASE_TEMPERATURE_PROFILE_NODES,
    build_cloud_reference_extinction_inputs,
)
from potluck.inference.retrieval.case_specification import (
    CaseSpecification,
    CloudSpecification,
)
from potluck.inference.retrieval.compile_jax_inputs_from_forward_model import (
    extract_cloud_static_inputs_from_catalog,
)
from potluck.inference.retrieval.nautilus_retrieval_jax import compile_results_dataset
from potluck.physics.material.clouds.cloud_metrics_jax import (
    calculate_log_normal_extinction_crosssection_per_particle,
    convert_unit_optical_depth_pressure_to_cloud_top_and_mixing_ratio,
)
from potluck.physics.material.gases.molecular_metrics import (
    calculate_mean_molecular_weight,
)
from potluck.physics.temperature.models import (
    GaussianTemperatureBumpParameters,
    PietteHD106906bTemperatureModelParameters,
    create_free_temperature_nodes_from_samples,
    create_monotonic_temperature_nodes_from_HD106906b_samples,
)

SPECTRUM_LABEL_POSITIONS: Final[dict[str, tuple[float, float, str]]] = {
    "upper right": (0.95, 0.95, "top"),
    "lower right": (0.95, 0.05, "bottom"),
}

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


def read_nautilus_settings(nautilus_checkpoint_filepath: Path) -> dict[str, int]:
    with h5py.File(nautilus_checkpoint_filepath) as checkpoint_file:
        sampler_attributes: h5py.AttributeManager = checkpoint_file["sampler"].attrs
        nautilus_settings: dict[str, int] = {
            "n_live": int(sampler_attributes["n_live"]),
            "n_networks": int(sampler_attributes["n_networks"]),
        }

    return nautilus_settings


def compile_results_dataset_from_nautilus_outputs(
    sampled_points: Float[np.ndarray, "sample parameter"],
    parameter_names: Sequence[str],
    log_weights: Float[np.ndarray, " sample"],
    log_likelihoods: Float[np.ndarray, " sample"],
    derived_quantities: Mapping[str, Float[np.ndarray, " sample"]],
    evidence: float,
    nautilus_settings: Mapping[str, int],
    additional_attributes: Mapping[str, float] | None = None,
) -> DatasetWithDimensions[" sample"]:
    derived_quantities_as_blobs: Shaped[np.ndarray, " sample"] = (
        np.rec.fromarrays(
            list(derived_quantities.values()), names=list(derived_quantities)
        )
        if derived_quantities
        else np.zeros(len(log_likelihoods), dtype=np.dtype([]))
    )

    results_dataset: DatasetWithDimensions[" sample"] = compile_results_dataset(
        sampled_points={
            parameter_name: sampled_points[:, parameter_index]
            for parameter_index, parameter_name in enumerate(parameter_names)
        },
        log_weights=log_weights,
        log_likelihoods=log_likelihoods,
        blobs=derived_quantities_as_blobs,
        evidence=evidence,
        n_live=nautilus_settings["n_live"],
        n_networks=nautilus_settings["n_networks"],
    ).assign_attrs(**(additional_attributes or {}))

    return results_dataset


def calculate_normalized_posterior_weights(
    results_dataset: DatasetWithDimensions[" sample"],
) -> Float[np.ndarray, " sample"]:
    log_weights: Float[np.ndarray, " sample"] = results_dataset.log_weight.to_numpy()
    weights: Float[np.ndarray, " sample"] = np.exp(log_weights - log_weights.max())

    normalized_weights: Float[np.ndarray, " sample"] = weights / weights.sum()

    return normalized_weights


def select_maximum_likelihood_sample(
    results_dataset: DatasetWithDimensions[" sample"],
) -> DatasetWithDimensions[""]:
    MLE_dataset: DatasetWithDimensions[""] = results_dataset.isel(
        sample=int(results_dataset.log_likelihood.argmax(dim="sample"))
    )

    return MLE_dataset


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
def reconstitute_temperature_nodes_in_results(
    results_dataset: DatasetWithDimensions["*shape"],
    case_specification: CaseSpecification,
    lower_temperature_bound: float,
    upper_temperature_bound: float,
) -> DatasetWithDimensions["*shape"]:
    temperature_nodes: DatasetWithDimensions["*shape"] = (
        convert_temperature_parameters_to_nodes(
            {
                parameter_name: results_dataset[parameter_name].to_numpy()
                for parameter_name in TEMPERATURE_SAMPLE_PARAMETER_NAMES
            },
            case_specification,
            lower_temperature_bound,
            upper_temperature_bound,
        )
    )

    reconstituted_results: DatasetWithDimensions["*shape"] = xr.merge(
        [
            results_dataset.drop_vars(TEMPERATURE_SAMPLE_PARAMETER_NAMES),
            temperature_nodes,
        ]
    )

    return reconstituted_results


# TODO: docstring
def calculate_unit_optical_depth_cloud_tops_and_mixing_ratios(
    model_inputs: ModelInputs,
    parameter_values: Mapping[str, float],
    cloud_specifications: Sequence[CloudSpecification],
) -> dict[str, tuple[float, float]]:
    pressure_profile: DatasetWithDimensions[" pressure"] = (
        slab_cloud_model_builder.build_pressure_profile_from_log_pressures(
            model_inputs.pressure_profile
        )
    )
    temperature_profile: DataArrayWithDimensions[" pressure"] = (
        build_temperature_profile_from_model_inputs(model_inputs, pressure_profile)
    )
    gas_chemistry_with_h_minus_species: DatasetWithDimensions[" pressure"] = (
        add_h_minus_species_to_gas_chemistry(
            pressure_profile,
            temperature_profile,
            slab_cloud_model_builder.build_uniform_gas_chemistry(
                gas_chemistry_inputs=model_inputs.gas_chemistry,
                pressure_profile=pressure_profile,
            ),
        )
    )
    mean_molecular_weights_by_level_in_g: Float[np.ndarray, " level"] = (
        np.asarray(calculate_mean_molecular_weight(gas_chemistry_with_h_minus_species))
        * AMU_IN_GRAMS
    )
    log10_pressures_by_level_in_cgs: Float[np.ndarray, " level"] = (
        pressure_profile.log_pressures_by_level.to_numpy()
    )

    cloud_reference_extinction_inputs: CloudReferenceExtinctionInputs = (
        build_cloud_reference_extinction_inputs(
            extract_cloud_static_inputs_from_catalog(
                xr.open_datatree(
                    resolve_cloud_opacity_catalog(
                        model_inputs.reference_data["cloud_opacity_catalog_filepath"]
                    )
                ),
                [
                    cloud_specification.species
                    for cloud_specification in cloud_specifications
                ],
            ),
            cloud_specifications,
        )
    )

    surface_gravity_in_cgs: float = 10 ** parameter_values["log10_planet_gravity"]

    cloud_tops_and_mixing_ratios_by_species: dict[str, tuple[float, float]] = {}
    for cloud_index, cloud_specification in enumerate(cloud_specifications):
        prefix: str = cloud_specification.parameter_prefix
        log10_unit_optical_depth_pressure_in_cgs: float = parameter_values[
            f"{prefix}_log10_unit_optical_depth_pressure"
        ]

        extinction_crosssection_per_particle_in_cm2: float = (
            calculate_log_normal_extinction_crosssection_per_particle(
                10 ** parameter_values[f"{prefix}_log10_mean_particle_radius"],
                parameter_values[
                    f"{prefix}_log10_particle_distribution_standard_deviation"
                ],
                cloud_reference_extinction_inputs.particle_radii_in_cm,
                cloud_reference_extinction_inputs.particle_radius_bin_widths_in_cm,
                cloud_reference_extinction_inputs.extinction_crosssections_in_cm2[
                    cloud_index
                ],
            )
        )

        cloud_top_log10_pressure, log10_uniform_cloud_mixing_ratio = (
            convert_unit_optical_depth_pressure_to_cloud_top_and_mixing_ratio(
                jnp.array(log10_unit_optical_depth_pressure_in_cgs),
                jnp.array(parameter_values[f"{prefix}_top_pressure_fraction"]),
                extinction_crosssection_per_particle_in_cm2,
                jnp.array(
                    np.interp(
                        log10_unit_optical_depth_pressure_in_cgs,
                        log10_pressures_by_level_in_cgs,
                        mean_molecular_weights_by_level_in_g,
                    )
                ),
                jnp.array(surface_gravity_in_cgs),
            )
        )

        cloud_tops_and_mixing_ratios_by_species[cloud_specification.species] = (
            float(cloud_top_log10_pressure),
            float(log10_uniform_cloud_mixing_ratio),
        )

    return cloud_tops_and_mixing_ratios_by_species


# TODO: docstring
def build_model_inputs_from_sample(
    reference_model_inputs: ModelInputs,
    sampled_parameter_values: Mapping[str, float],
    case_specification: CaseSpecification,
) -> ModelInputs:
    parameter_values: dict[str, float] = {
        **case_specification.priors.fixed_values,
        **sampled_parameter_values,
    }

    temperature_nodes: DatasetWithDimensions[""] = (
        convert_temperature_parameters_to_nodes(
            {
                parameter_name: parameter_values[parameter_name]
                for parameter_name in TEMPERATURE_SAMPLE_PARAMETER_NAMES
            },
            case_specification,
            reference_model_inputs.temperature_profile.model_inputs.lower_temperature_bound,
            reference_model_inputs.temperature_profile.model_inputs.upper_temperature_bound,
        )
    )

    temperature_bump: GaussianTemperatureBumpParameters | None = (
        GaussianTemperatureBumpParameters(
            **{
                parameter_name: parameter_values[parameter_name]
                for parameter_name in TEMPERATURE_BUMP_PARAMETER_NAMES
            }
        )
        if case_specification.atmosphere.temperature_model_name == "monotonic_with_bump"
        else None
    )

    model_inputs_without_clouds: ModelInputs = msgspec.structs.replace(
        reference_model_inputs,
        fundamental_parameters=msgspec.structs.replace(
            reference_model_inputs.fundamental_parameters,
            planet_radius=parameter_values["planet_radius_relative_to_jupiter"],
            radius_units="Jupiter_radii",
            log10_planet_gravity=parameter_values["log10_planet_gravity"],
            gravity_units="cm/s^2",
        ),
        temperature_profile=msgspec.structs.replace(
            reference_model_inputs.temperature_profile,
            model_parameters=PietteHD106906bTemperatureModelParameters(
                **{
                    node_name: float(node_temperature)
                    for node_name, node_temperature in temperature_nodes.items()
                }
            ),
            temperature_bump=temperature_bump,
        ),
        gas_chemistry=msgspec.structs.replace(
            reference_model_inputs.gas_chemistry,
            uniform_log_mixing_ratios={
                gas_species: parameter_values[f"uniform_{gas_species}_log_abundance"]
                for gas_species in case_specification.atmosphere.gas_species
            },
        ),
    )

    if not case_specification.clouds:
        return model_inputs_without_clouds

    unit_optical_depth_cloud_specifications: list[CloudSpecification] = [
        cloud_specification
        for cloud_specification in case_specification.clouds
        if cloud_specification.density_parameterization
        == "log10_unit_optical_depth_pressure"
    ]
    cloud_tops_and_mixing_ratios_by_species: dict[str, tuple[float, float]] = {
        cloud_specification.species: (
            parameter_values[
                f"{cloud_specification.parameter_prefix}_top_log10_pressure"
            ],
            parameter_values[
                f"{cloud_specification.parameter_prefix}_uniform_log_mixing_ratio"
            ],
        )
        for cloud_specification in case_specification.clouds
        if cloud_specification.density_parameterization == "log10_mixing_ratio"
    } | (
        calculate_unit_optical_depth_cloud_tops_and_mixing_ratios(
            model_inputs_without_clouds,
            parameter_values,
            unit_optical_depth_cloud_specifications,
        )
        if unit_optical_depth_cloud_specifications
        else {}
    )

    maximum_log10_pressure_in_cgs: float = float(
        reference_model_inputs.pressure_profile.deepest_log10_pressure
        + np.log10(
            ureg(reference_model_inputs.pressure_profile.units).to("barye").magnitude
        )
    )

    areal_filling_fraction: float = next(
        (
            parameter_values[cloud_specification.areal_filling_fraction_parameter_name]
            for cloud_specification in case_specification.clouds
            if cloud_specification.areal_filling_fraction_parameter_name is not None
        ),
        1.0,
    )

    cloud_chemistry: dict[str, SlabCloudInputs] = {
        cloud_specification.species: create_cloud_inputs_from_samples(
            uniform_log_mixing_ratio=cloud_tops_and_mixing_ratios_by_species[
                cloud_specification.species
            ][1],
            cloud_top_log10_pressure=cloud_tops_and_mixing_ratios_by_species[
                cloud_specification.species
            ][0],
            cloud_thickness_relative_to_remaining_pressures=parameter_values[
                f"{cloud_specification.parameter_prefix}"
                "_thickness_relative_to_remaining_pressures"
            ],
            log10_mean_particle_radius=parameter_values[
                f"{cloud_specification.parameter_prefix}_log10_mean_particle_radius"
            ],
            log10_particle_distribution_standard_deviation=parameter_values[
                f"{cloud_specification.parameter_prefix}"
                "_log10_particle_distribution_standard_deviation"
            ],
            maximum_log10_pressure=maximum_log10_pressure_in_cgs,
            areal_filling_fraction=areal_filling_fraction,
        )
        for cloud_specification in case_specification.clouds
    }

    model_inputs: ModelInputs = msgspec.structs.replace(
        model_inputs_without_clouds, cloud_chemistry=cloud_chemistry
    )

    return model_inputs


def compile_model_and_data_dataset(
    wavelengths_in_microns: Float[np.ndarray, " data_point"],
    model_values: Float[np.ndarray, " data_point"],
    data_values: Float[np.ndarray, " data_point"],
    data_uncertainties: Float[np.ndarray, " data_point"],
    model_variable_name: str,
    number_of_free_parameters: int,
) -> DatasetWithDimensions[" wavelength"]:
    residuals: Float[np.ndarray, " data_point"] = (
        data_values - model_values
    ) / data_uncertainties

    reduced_chi_squared_statistic: float = float(
        calculate_reduced_chi_squared_statistic(
            model_values, data_values, data_uncertainties, number_of_free_parameters
        )
    )

    model_and_data_dataset: DatasetWithDimensions[" wavelength"] = xr.Dataset(
        data_vars={
            model_variable_name: ("wavelength", model_values),
            "data": ("wavelength", data_values),
            "data_uncertainty": ("wavelength", data_uncertainties),
            "residual": ("wavelength", residuals),
        },
        coords={"wavelength": wavelengths_in_microns},
        attrs={"reduced_chi_squared": reduced_chi_squared_statistic},
    )

    return model_and_data_dataset


def plot_corner_from_results_dataset(
    results_dataset: DatasetWithDimensions[" sample"],
    parameter_names: Sequence[str],
    parameter_labels: Sequence[str],
    color: str,
    figure_filepath: Path,
    true_values: Sequence[float | None] | None = None,
    title_fontsize: float = 14,
    tick_label_fontsize: float = 18,
    axis_label_fontsize: float = 19,
) -> None:
    weights: Float[np.ndarray, " sample"] = calculate_normalized_posterior_weights(
        results_dataset
    )
    samples: Float[np.ndarray, "sample parameter"] = np.column_stack(
        [
            results_dataset[parameter_name].to_numpy()
            for parameter_name in parameter_names
        ]
    )
    finite_samples: Bool[np.ndarray, " sample"] = np.all(
        np.isfinite(samples), axis=1
    ) & (weights > 0)

    number_of_parameters: int = len(parameter_names)
    figure, _ = plt.subplots(
        number_of_parameters, number_of_parameters, figsize=(15, 15)
    )
    corner(
        samples[finite_samples],
        weights=weights[finite_samples],
        fig=figure,
        bins=20,
        labels=parameter_labels,
        show_titles=True,
        title_fmt=".2f",
        title_kwargs=dict(fontsize=title_fontsize),
        label_kwargs=dict(fontsize=axis_label_fontsize),
        color=color,
        truths=true_values,
        truth_color="black",
        plot_datapoints=False,
        range=np.repeat(0.999, number_of_parameters),
    )
    for corner_axis in figure.axes:
        corner_axis.tick_params(
            axis="both", which="major", labelsize=tick_label_fontsize
        )

    figure.savefig(figure_filepath, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {figure_filepath.name}.")


def plot_model_versus_data(
    model_and_data_dataset: DatasetWithDimensions[" wavelength"],
    model_variable_name: str,
    spectrum_label: str,
    quantity_label: str,
    quantity_scale: float,
    color: str,
    figure_filepath: Path,
    spectrum_label_position: str = "upper right",
) -> None:
    figure, (axis, residual_axis) = plt.subplots(
        2, 1, figsize=(20, 12), sharex=True, height_ratios=[2, 1]
    )

    axis.errorbar(
        model_and_data_dataset.wavelength,
        model_and_data_dataset.data * quantity_scale,
        yerr=model_and_data_dataset.data_uncertainty * quantity_scale,
        color="black",
        linewidth=2,
        fmt="o",
        elinewidth=2,
        capsize=4,
        zorder=1,
    )
    axis.plot(
        model_and_data_dataset.wavelength,
        model_and_data_dataset[model_variable_name] * quantity_scale,
        linewidth=1.75,
        color=color,
        zorder=3,
    )

    residual_axis.plot(
        model_and_data_dataset.wavelength,
        model_and_data_dataset.residual,
        linewidth=1.75,
        color=color,
        zorder=3,
    )
    residual_axis.axhline(y=0, color="black", linewidth=1.5, zorder=2, linestyle="--")

    label_x_position, label_y_position, label_vertical_alignment = (
        SPECTRUM_LABEL_POSITIONS[spectrum_label_position]
    )
    axis.text(
        label_x_position,
        label_y_position,
        spectrum_label,
        color=color,
        fontsize=28,
        ha="right",
        va=label_vertical_alignment,
        transform=axis.transAxes,
    )

    axis.set_ylabel(quantity_label, fontsize=24)
    axis.xaxis.set_ticks_position("both")
    axis.yaxis.set_ticks_position("both")
    axis.tick_params(axis="x", labelbottom=True)
    residual_axis.set_ylabel("Residuals ($\\sigma$)", fontsize=20)
    residual_axis.set_xlabel(r"Wavelength ($\mu$m)", fontsize=28)
    residual_axis.xaxis.set_major_locator(MultipleLocator(1))
    residual_axis.xaxis.set_minor_locator(MultipleLocator(0.1))
    for spectrum_or_residual_axis in (axis, residual_axis):
        spectrum_or_residual_axis.tick_params(axis="both", which="major", labelsize=22)

    figure.savefig(figure_filepath, bbox_inches="tight", dpi=150)
    plt.close(figure)
    print(f"Saved {figure_filepath.name}.")
