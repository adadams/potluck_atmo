from collections.abc import Sequence
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from jaxtyping import Float, Int

from potluck.common.basic_types import DatasetWithDimensions
from potluck.physics.temperature.models import (
    general_piette_function,
    superimpose_gaussian_temperature_bump,
)

DEFAULT_PERCENTILES: Final[tuple[float, ...]] = (2.5, 16.0, 50.0, 84.0, 97.5)
DEFAULT_WEIGHT_FRACTION: Final[float] = 0.999


# TODO: docstring
def select_samples_holding_weight_fraction(
    log_weights: Float[np.ndarray, " sample"],
    weight_fraction: float = DEFAULT_WEIGHT_FRACTION,
) -> tuple[Int[np.ndarray, " kept_sample"], Float[np.ndarray, " kept_sample"]]:
    weights: Float[np.ndarray, " sample"] = np.exp(log_weights - np.max(log_weights))
    weights: Float[np.ndarray, " sample"] = weights / np.sum(weights)

    indices_by_descending_weight: Int[np.ndarray, " sample"] = np.argsort(weights)[::-1]
    cumulative_weights: Float[np.ndarray, " sample"] = np.cumsum(
        weights[indices_by_descending_weight]
    )
    number_of_kept_samples: int = int(
        np.searchsorted(cumulative_weights, weight_fraction) + 1
    )

    kept_sample_indices: Int[np.ndarray, " kept_sample"] = indices_by_descending_weight[
        :number_of_kept_samples
    ]
    kept_sample_weights: Float[np.ndarray, " kept_sample"] = weights[
        kept_sample_indices
    ] / np.sum(weights[kept_sample_indices])

    return kept_sample_indices, kept_sample_weights


# TODO: docstring
def calculate_temperature_profiles_from_nodes(
    temperature_nodes_by_sample: Float[np.ndarray, "sample node"],
    log10_pressure_nodes_in_cgs: Float[np.ndarray, " node"],
    profile_log10_pressures_in_cgs: Float[np.ndarray, " level"],
    smoothing_parameter: float,
    temperature_bump_parameters_by_sample: (
        Float[np.ndarray, "sample bump_parameter"] | None
    ) = None,
) -> Float[np.ndarray, "sample level"]:
    temperature_profiles_by_sample: Float[np.ndarray, "sample level"] = np.stack(
        [
            general_piette_function(
                profile_log10_pressures_in_cgs,
                log10_pressure_nodes_in_cgs,
                temperature_nodes,
                smoothing_parameter,
            )
            for temperature_nodes in temperature_nodes_by_sample
        ]
    )

    if temperature_bump_parameters_by_sample is not None:
        temperature_profiles_by_sample: Float[np.ndarray, "sample level"] = np.stack(
            [
                superimpose_gaussian_temperature_bump(
                    profile_log10_pressures_in_cgs,
                    temperature_profile,
                    *temperature_bump_parameters,
                )
                for temperature_profile, temperature_bump_parameters in zip(
                    temperature_profiles_by_sample,
                    temperature_bump_parameters_by_sample,
                )
            ]
        )

    return temperature_profiles_by_sample


# TODO: docstring
def calculate_weighted_percentiles_by_level(
    values_by_sample: Float[np.ndarray, "sample level"],
    weights: Float[np.ndarray, " sample"],
    percentiles: Sequence[float],
) -> Float[np.ndarray, "percentile level"]:
    weighted_percentiles: Float[np.ndarray, "percentile level"] = np.array(
        [
            np.percentile(
                values_by_sample,
                percentile,
                axis=0,
                weights=weights,
                method="inverted_cdf",
            )
            for percentile in percentiles
        ]
    )

    return weighted_percentiles


# TODO: docstring
def calculate_temperature_profile_percentiles(
    reconstituted_results: DatasetWithDimensions[" sample"],
    maximum_likelihood_results: DatasetWithDimensions[""],
    temperature_node_names: Sequence[str],
    log10_pressure_nodes_in_cgs: Float[np.ndarray, " node"],
    profile_log10_pressures_in_bar: Float[np.ndarray, " level"],
    smoothing_parameter: float,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    weight_fraction: float = DEFAULT_WEIGHT_FRACTION,
    temperature_bump_parameter_names: Sequence[str] = (),
) -> DatasetWithDimensions["percentile pressure"]:
    profile_log10_pressures_in_cgs: Float[np.ndarray, " level"] = (
        profile_log10_pressures_in_bar + 6.0
    )

    kept_sample_indices, kept_sample_weights = select_samples_holding_weight_fraction(
        reconstituted_results["log_weight"].to_numpy(), weight_fraction
    )
    print(
        f"Using {len(kept_sample_indices)} of {reconstituted_results.sizes['sample']} "
        f"samples ({100 * weight_fraction:g}% of the posterior weight)."
    )

    temperature_nodes_by_sample: Float[np.ndarray, "kept_sample node"] = (
        np.column_stack(
            [
                reconstituted_results[node_name].to_numpy()[kept_sample_indices]
                for node_name in temperature_node_names
            ]
        )
    )

    temperature_bump_parameters_by_sample: (
        Float[np.ndarray, "kept_sample bump_parameter"] | None
    ) = (
        np.column_stack(
            [
                reconstituted_results[parameter_name].to_numpy()[kept_sample_indices]
                for parameter_name in temperature_bump_parameter_names
            ]
        )
        if temperature_bump_parameter_names
        else None
    )

    temperature_profiles_by_sample: Float[np.ndarray, "kept_sample level"] = (
        calculate_temperature_profiles_from_nodes(
            temperature_nodes_by_sample,
            log10_pressure_nodes_in_cgs,
            profile_log10_pressures_in_cgs,
            smoothing_parameter,
            temperature_bump_parameters_by_sample,
        )
    )

    temperature_percentiles: Float[np.ndarray, "percentile level"] = (
        calculate_weighted_percentiles_by_level(
            temperature_profiles_by_sample, kept_sample_weights, percentiles
        )
    )

    maximum_likelihood_temperature_nodes: Float[np.ndarray, "1 node"] = np.array(
        [
            [
                maximum_likelihood_results[node_name].item()
                for node_name in temperature_node_names
            ]
        ]
    )
    maximum_likelihood_temperature_bump_parameters: (
        Float[np.ndarray, "1 bump_parameter"] | None
    ) = (
        np.array(
            [
                [
                    maximum_likelihood_results[parameter_name].item()
                    for parameter_name in temperature_bump_parameter_names
                ]
            ]
        )
        if temperature_bump_parameter_names
        else None
    )
    maximum_likelihood_temperatures: Float[np.ndarray, " level"] = (
        calculate_temperature_profiles_from_nodes(
            maximum_likelihood_temperature_nodes,
            log10_pressure_nodes_in_cgs,
            profile_log10_pressures_in_cgs,
            smoothing_parameter,
            maximum_likelihood_temperature_bump_parameters,
        )[0]
    )

    temperature_profile_percentiles: DatasetWithDimensions["percentile pressure"] = (
        xr.Dataset(
            data_vars={
                "temperature_percentile": (
                    ("percentile", "pressure"),
                    temperature_percentiles,
                ),
                "MLE_temperature": (("pressure",), maximum_likelihood_temperatures),
            },
            coords={
                "percentile": np.array(percentiles),
                "pressure": profile_log10_pressures_in_bar,
            },
            attrs={"pressure_units": "log10 bar", "temperature_units": "K"},
        )
    )

    return temperature_profile_percentiles


# TODO: docstring
def plot_temperature_profile_ranges(
    temperature_profile_percentiles: DatasetWithDimensions["percentile pressure"],
    color: str,
    figure_filepath: Path,
) -> None:
    log10_pressures_in_bar: Float[np.ndarray, " level"] = (
        temperature_profile_percentiles.pressure.to_numpy()
    )
    temperatures_by_percentile: dict[float, Float[np.ndarray, " level"]] = {
        float(percentile): temperature_profile_percentiles.temperature_percentile.sel(
            percentile=percentile
        ).to_numpy()
        for percentile in temperature_profile_percentiles.percentile.to_numpy()
    }

    figure, axis = plt.subplots(figsize=(6, 8))

    axis.fill_betweenx(
        log10_pressures_in_bar,
        temperatures_by_percentile[2.5],
        temperatures_by_percentile[97.5],
        color=color,
        alpha=0.15,
        label="95% credible interval",
    )
    axis.fill_betweenx(
        log10_pressures_in_bar,
        temperatures_by_percentile[16.0],
        temperatures_by_percentile[84.0],
        color=color,
        alpha=0.33,
        label="68% credible interval",
    )
    axis.plot(
        temperatures_by_percentile[50.0],
        log10_pressures_in_bar,
        color=color,
        linewidth=2,
        label="Median",
    )
    axis.plot(
        temperature_profile_percentiles.MLE_temperature.to_numpy(),
        log10_pressures_in_bar,
        color="black",
        linestyle="dashed",
        linewidth=2,
        label="MLE",
    )

    axis.invert_yaxis()
    axis.set_xlabel("Temperature (K)")
    axis.set_ylabel(r"$\log_{10}$ Pressure (bar)")
    axis.legend(fontsize=14, frameon=False)

    figure.savefig(figure_filepath, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {figure_filepath.name}.")
