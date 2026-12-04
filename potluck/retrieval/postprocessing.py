from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import h5py
import numpy as np
import xarray as xr
from corner import corner
from jaxtyping import Bool, Float, Shaped
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

from potluck.basic_types import DatasetWithDimensions
from potluck.model_statistics.calculate_statistics import (
    calculate_reduced_chi_squared_statistic,
)
from potluck.retrieval.nautilus_retrieval_jax import compile_results_dataset

SPECTRUM_LABEL_POSITIONS: Final[dict[str, tuple[float, float, str]]] = {
    "upper right": (0.95, 0.95, "top"),
    "lower right": (0.95, 0.05, "bottom"),
}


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
