from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.ticker import MultipleLocator

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions


# TODO: docstring
def order_spectral_groups_by_wavelength(
    spectral_data: DataArrayWithDimensions[" wavelength"]
    | DatasetWithDimensions[" wavelength"],
) -> list[str]:
    minimum_wavelengths_by_spectral_group: dict[str, float] = {
        str(spectral_group): float(group.wavelength.min())
        for spectral_group, group in spectral_data.groupby("spectral_group")
    }

    spectral_groups_by_wavelength: list[str] = sorted(
        minimum_wavelengths_by_spectral_group,
        key=minimum_wavelengths_by_spectral_group.get,
    )

    return spectral_groups_by_wavelength


# TODO: docstring
def concatenate_spectral_groups_by_wavelength(
    spectral_data: DataArrayWithDimensions[" wavelength"]
    | DatasetWithDimensions[" wavelength"],
) -> DataArrayWithDimensions[" wavelength"] | DatasetWithDimensions[" wavelength"]:
    spectral_data_by_group = spectral_data.groupby("spectral_group")

    concatenated_spectral_data: (
        DataArrayWithDimensions[" wavelength"] | DatasetWithDimensions[" wavelength"]
    ) = xr.concat(
        [
            spectral_data_by_group[spectral_group]
            for spectral_group in order_spectral_groups_by_wavelength(spectral_data)
        ],
        dim="wavelength",
    )

    return concatenated_spectral_data


# TODO: docstring
def plot_model_by_spectral_group(
    model: DataArrayWithDimensions[" wavelength"],
    spectral_group_colors: Mapping[str, str],
    model_label: str,
    unit_scale_factor: int,
    axis: plt.Axes,
) -> None:
    for spectral_group, model_group in model.groupby("spectral_group"):
        axis.plot(
            model_group.wavelength,
            model_group * 10**unit_scale_factor,
            linewidth=1.75,
            color=spectral_group_colors[spectral_group],
            label=f"{model_label} (spectral group {spectral_group})",
            zorder=3,
        )


# TODO: docstring
def plot_data_by_spectral_group(
    data: DatasetWithDimensions[" wavelength"],
    data_variable_name: str,
    data_uncertainty_variable_name: str,
    spectral_group_colors: Mapping[str, str],
    data_label: str,
    unit_scale_factor: int,
    axis: plt.Axes,
) -> None:
    for spectral_group, data_group in data.groupby("spectral_group"):
        axis.errorbar(
            data_group.wavelength,
            data_group[data_variable_name] * 10**unit_scale_factor,
            yerr=data_group[data_uncertainty_variable_name] * 10**unit_scale_factor,
            color="black",
            linewidth=2,
            fmt="o",
            elinewidth=2,
            capsize=4,
            zorder=1,
        )
        axis.scatter(
            data_group.wavelength,
            data_group[data_variable_name] * 10**unit_scale_factor,
            color=spectral_group_colors[spectral_group],
            linewidth=2,
            marker="o",
            s=6,
            label=f"{data_label} (spectral group {spectral_group})",
            zorder=2,
        )


# TODO: docstring
def plot_residuals_by_spectral_group(
    model_and_data: DatasetWithDimensions[" wavelength"],
    spectral_group_colors: Mapping[str, str],
    model_label: str,
    axis: plt.Axes,
) -> None:
    for spectral_group, model_and_data_group in model_and_data.groupby(
        "spectral_group"
    ):
        differences: DataArrayWithDimensions[" wavelength"] = (
            model_and_data_group.calibrated_emission_model - model_and_data_group.data
        )

        axis.plot(
            model_and_data_group.wavelength,
            differences / model_and_data_group.data_uncertainty,
            linewidth=1.75,
            color=spectral_group_colors[spectral_group],
            label=f"{model_label} (spectral group {spectral_group})",
            alpha=0.5,
            zorder=3,
        )
        axis.plot(
            model_and_data_group.wavelength,
            differences / model_and_data_group.inflated_data_uncertainty,
            linewidth=1.75,
            color=spectral_group_colors[spectral_group],
            label=f"{model_label} (spectral group {spectral_group})",
            zorder=4,
        )


# TODO: docstring
def plot_model_versus_data_by_spectral_group(
    model_and_data: DatasetWithDimensions[" wavelength"],
    data: DatasetWithDimensions[" wavelength"],
    model_spectral_group_colors: Mapping[str, str],
    data_spectral_group_colors: Mapping[str, str],
    model_label: str,
    data_label: str,
    unit_scale_factor: int,
    figure_filepath_stem: Path,
    zoomed_wavelength_ranges_in_microns: Mapping[str, tuple[float, float]],
    zoomed_flux_ranges: Mapping[str, tuple[float, float]],
) -> None:
    figure, (axis, residual_axis) = plt.subplots(
        2, 1, figsize=(20, 12), sharex=True, height_ratios=[2, 1]
    )

    plot_model_by_spectral_group(
        concatenate_spectral_groups_by_wavelength(
            model_and_data.calibrated_emission_model
        ),
        spectral_group_colors=model_spectral_group_colors,
        model_label=model_label,
        unit_scale_factor=unit_scale_factor,
        axis=axis,
    )
    plot_data_by_spectral_group(
        concatenate_spectral_groups_by_wavelength(data),
        data_variable_name="emission_flux",
        data_uncertainty_variable_name="emission_flux_uncertainty",
        spectral_group_colors=data_spectral_group_colors,
        data_label=data_label,
        unit_scale_factor=unit_scale_factor,
        axis=axis,
    )
    plot_residuals_by_spectral_group(
        model_and_data,
        spectral_group_colors=model_spectral_group_colors,
        model_label=f"{model_label} residuals",
        axis=residual_axis,
    )

    residual_axis.axhline(y=0, color="black", linewidth=1.5, zorder=2, linestyle="--")
    residual_axis.set_xlabel("Wavelength (microns)", fontsize=28)

    axis.set_ylabel(
        rf"$F_\lambda$ (10$^{{-{unit_scale_factor}}}$ erg s$^{{-1}}$ cm$^{{-2}}$ "
        r"cm$^{-1}$)",
        fontsize=24,
    )
    axis.legend(frameon=False, fontsize=12)

    axis.xaxis.set_major_locator(MultipleLocator(0.1))
    axis.xaxis.set_minor_locator(MultipleLocator(0.01))
    axis.tick_params(axis="x", labelrotation=60)
    axis.yaxis.set_major_locator(MultipleLocator(1))
    axis.yaxis.set_minor_locator(MultipleLocator(0.1))
    axis.xaxis.set_ticks_position("both")
    axis.yaxis.set_ticks_position("both")

    figure_filepath: Path = figure_filepath_stem.with_name(
        f"{figure_filepath_stem.name}.pdf"
    )
    figure.savefig(figure_filepath, bbox_inches="tight", dpi=150)
    print(f"Saved {figure_filepath.name}.")

    for zoom_name, wavelength_range in zoomed_wavelength_ranges_in_microns.items():
        axis.set_xlim(wavelength_range)
        if zoom_name in zoomed_flux_ranges:
            axis.set_ylim(zoomed_flux_ranges[zoom_name])

        zoomed_figure_filepath: Path = figure_filepath_stem.with_name(
            f"{figure_filepath_stem.name}_{zoom_name}.pdf"
        )
        figure.savefig(zoomed_figure_filepath, bbox_inches="tight", dpi=150)
        print(f"Saved {zoomed_figure_filepath.name}.")

    plt.close(figure)
