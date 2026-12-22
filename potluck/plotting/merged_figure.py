from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from jaxtyping import Bool, Float
from matplotlib import cm
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
from matplotlib.typing import ColorType

from potluck.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.plotting.temperature_profiles import (
    calculate_temperature_profile_percentiles,
)

DEFAULT_CLOUD_SPAN_COLOR: Final[str] = "lightgrey"


@dataclass
class ContributionSpeciesConfig:
    species_name: str
    rgb_color: tuple[float, float, float]
    colormap: str
    label: str
    label_position: tuple[float, float]
    max_alpha: float = 1.0
    zorder: int = 1
    is_cloud: bool = False


@dataclass
class HistogramInsetConfig:
    variable_name: str
    label: str
    unit: str = ""
    integer_format: bool = False
    position: tuple[float, float] = (0.0, 0.0)


@dataclass
class MergedFigureConfig:
    figsize: tuple[float, float] = (20, 14)
    width_ratios: list[float] = field(default_factory=lambda: [1, 4])
    height_ratios: list[float] = field(default_factory=lambda: [3, 1, 2.5])
    hspace: float = 0.12
    wspace: float = 0.0
    x_pad: float = 0.1

    axis_label_fontsize: int = 20
    tick_label_fontsize: int = 14
    tick_rotation: float = 60
    model_label: str = "Calibrated emission model"
    data_label: str = "Calibrated data"
    residual_label: str = r"$\frac{F_\lambda - \hat{F}_\lambda}{\sigma_F}$"

    unit_scale_factor: int = 9

    spectral_groups: dict[str, tuple[float, float]] = field(default_factory=dict)
    model_spectral_group_colors: dict[str, str] = field(default_factory=dict)
    data_spectral_group_colors: dict[str, str] = field(default_factory=dict)

    contribution_species: list[ContributionSpeciesConfig] = field(default_factory=list)

    cloud_top_log10_pressure_in_bar: float | None = None
    cloud_bottom_log10_pressure_in_bar: float | None = None
    cloud_spans: list[tuple[float, float]] | None = None
    cloud_spans_by_species: dict[str, tuple[float, float]] = field(default_factory=dict)
    cloud_colors_by_species: dict[str, ColorType] = field(default_factory=dict)

    lower_row_deepest_log10_pressure_bar: float | None = None

    histogram_insets: list[HistogramInsetConfig] = field(default_factory=list)
    inset_width: float = 0.168
    inset_y_position: float = 0.60

    profile_log10_pressures_in_bar: Float[np.ndarray, " level"] = field(
        default_factory=lambda: np.linspace(-4.0, 2.0, 101)
    )
    TP_node_variable_names: list[str] = field(default_factory=list)
    log_pressure_nodes_cgs: Float[np.ndarray, " node"] | None = None
    smoothing_parameter: float = 0.3
    # if a non-monotonic ``bump'' is included in the T-P profile
    temperature_bump_parameter_names: list[str] = field(default_factory=list)

    colorbar_width: float = 0.012
    colorbar_pad: float = 0.005
    colorbar_gap: float = 0.005


def resolve_cloud_spans(
    config: MergedFigureConfig,
) -> list[tuple[float, float, ColorType]]:
    if config.cloud_spans_by_species:
        cloud_spans_with_colors: list[tuple[float, float, ColorType]] = [
            (
                *cloud_span,
                config.cloud_colors_by_species.get(
                    species_name, DEFAULT_CLOUD_SPAN_COLOR
                ),
            )
            for species_name, cloud_span in config.cloud_spans_by_species.items()
        ]

        return cloud_spans_with_colors

    # The unnamed spans are kept for the older per-case plotting scripts.
    if config.cloud_spans is not None:
        return [
            (*cloud_span, DEFAULT_CLOUD_SPAN_COLOR) for cloud_span in config.cloud_spans
        ]

    if (
        config.cloud_top_log10_pressure_in_bar is not None
        and config.cloud_bottom_log10_pressure_in_bar is not None
    ):
        return [
            (
                config.cloud_top_log10_pressure_in_bar,
                config.cloud_bottom_log10_pressure_in_bar,
                DEFAULT_CLOUD_SPAN_COLOR,
            )
        ]

    return []


def convert_value_to_rgba(
    data_2d: Float[np.ndarray, "layer wavelength"],
    rgb_color: tuple[float, float, float],
    max_alpha: float = 1.0,
) -> Float[np.ndarray, "layer wavelength 4"]:
    normalized_data: Float[np.ndarray, "layer wavelength"] = np.clip(data_2d, 0, 1)
    gamma_corrected_data: Float[np.ndarray, "layer wavelength"] = np.clip(
        normalized_data**0.5, 0, 1
    )

    rgba: Float[np.ndarray, "layer wavelength 4"] = np.zeros(
        (*normalized_data.shape, 4)
    )
    rgba[:, :, 0] = rgb_color[0]
    rgba[:, :, 1] = rgb_color[1]
    rgba[:, :, 2] = rgb_color[2]
    rgba[:, :, 3] = gamma_corrected_data * max_alpha

    return rgba


def convert_cloud_to_rgba(
    data_2d: Float[np.ndarray, "layer wavelength"], max_alpha: float = 0.7
) -> Float[np.ndarray, "layer wavelength 4"]:
    normalized_data: Float[np.ndarray, "layer wavelength"] = np.clip(data_2d, 0, 1)
    gamma_corrected_data: Float[np.ndarray, "layer wavelength"] = np.clip(
        normalized_data**0.5, 0, 1
    )

    rgba: Float[np.ndarray, "layer wavelength 4"] = np.zeros(
        (*normalized_data.shape, 4)
    )
    rgba[:, :, :3] = 0.0
    rgba[:, :, 3] = gamma_corrected_data * max_alpha

    return rgba


def plot_spectrum(
    spectrum_axis: plt.Axes,
    calibrated_emission_model: DataArrayWithDimensions[" wavelength"],
    calibrated_data: DatasetWithDimensions[" wavelength"],
    config: MergedFigureConfig,
) -> None:
    unit_scale_factor: int = config.unit_scale_factor

    def plot_model_group(
        model_group: DataArrayWithDimensions[" wavelength"],
    ) -> DataArrayWithDimensions[" wavelength"]:
        spectral_group_name: str = model_group.spectral_group.isel(wavelength=0).item()

        spectrum_axis.plot(
            model_group.wavelength,
            model_group * 10**unit_scale_factor,
            linewidth=1.75,
            color=config.model_spectral_group_colors[spectral_group_name],
            label=f"{config.model_label} (spectral group {spectral_group_name})",
            zorder=3,
        )

        return model_group

    def plot_data_group(
        data_group: DatasetWithDimensions[" wavelength"],
    ) -> DatasetWithDimensions[" wavelength"]:
        spectral_group_name: str = data_group.spectral_group.isel(wavelength=0).item()

        spectrum_axis.errorbar(
            data_group.wavelength,
            data_group["emission_flux"] * 10**unit_scale_factor,
            yerr=data_group["emission_flux_uncertainty"] * 10**unit_scale_factor,
            color="black",
            linewidth=2,
            fmt="o",
            elinewidth=2,
            capsize=4,
            zorder=1,
        )

        spectrum_axis.scatter(
            data_group.wavelength,
            data_group["emission_flux"] * 10**unit_scale_factor,
            color=config.data_spectral_group_colors[spectral_group_name],
            linewidth=2,
            marker="o",
            s=6,
            label=f"{config.data_label} (spectral group {spectral_group_name})",
            zorder=2,
        )

        return data_group

    calibrated_emission_model.groupby("spectral_group").map(plot_model_group)
    calibrated_data.groupby("spectral_group").map(plot_data_group)

    spectrum_axis.set_ylabel(
        rf"$F_\lambda$ (10$^{{-{unit_scale_factor}}}$ erg s$^{{-1}}$ "
        rf"cm$^{{-2}}$ cm$^{{-1}}$)",
        fontsize=config.axis_label_fontsize,
    )
    spectrum_axis.xaxis.set_major_locator(MultipleLocator(0.1))
    spectrum_axis.xaxis.set_minor_locator(MultipleLocator(0.01))
    spectrum_axis.yaxis.set_major_locator(MultipleLocator(1))
    spectrum_axis.yaxis.set_minor_locator(MultipleLocator(0.1))
    spectrum_axis.xaxis.set_ticks_position("both")
    spectrum_axis.yaxis.set_ticks_position("both")
    spectrum_axis.tick_params(
        axis="x",
        labelrotation=config.tick_rotation,
        labelsize=config.tick_label_fontsize,
    )


def plot_residuals(
    residual_axis: plt.Axes,
    model_and_data: DatasetWithDimensions[" wavelength"],
    config: MergedFigureConfig,
) -> None:
    unit_scale_factor: int = config.unit_scale_factor

    def plot_residual_group(
        group: DatasetWithDimensions[" wavelength"],
    ) -> DataArrayWithDimensions[" wavelength"]:
        spectral_group_name: str = group.spectral_group.isel(wavelength=0).item()

        model: DataArrayWithDimensions[" wavelength"] = (
            group.calibrated_emission_model * 10**unit_scale_factor
        )
        data: DataArrayWithDimensions[" wavelength"] = (
            group.data * 10**unit_scale_factor
        )
        data_errors: DataArrayWithDimensions[" wavelength"] = (
            group.data_uncertainty * 10**unit_scale_factor
        )
        inflated_errors: DataArrayWithDimensions[" wavelength"] = (
            group.inflated_data_uncertainty * 10**unit_scale_factor
        )

        residual: DataArrayWithDimensions[" wavelength"] = (model - data) / data_errors
        inflated_residual: DataArrayWithDimensions[" wavelength"] = (
            model - data
        ) / inflated_errors

        residual_axis.plot(
            group.wavelength,
            residual,
            linewidth=1.75,
            color=config.model_spectral_group_colors[spectral_group_name],
            alpha=0.5,
            zorder=3,
        )

        residual_axis.plot(
            group.wavelength,
            inflated_residual,
            linewidth=1.75,
            color=config.model_spectral_group_colors[spectral_group_name],
            zorder=4,
        )

        return residual

    model_and_data.groupby("spectral_group").map(plot_residual_group)

    residual_axis.axhline(y=0, color="black", linewidth=1.5, zorder=2, linestyle="--")
    residual_axis.set_ylabel(config.residual_label, fontsize=config.axis_label_fontsize)
    plt.setp(residual_axis.get_xticklabels(), visible=False)


def plot_temperature_pressure_profile(
    temperature_pressure_axis: plt.Axes,
    reconstituted_results: DatasetWithDimensions[" sample"],
    MLE_reconstituted_results: DatasetWithDimensions[""],
    config: MergedFigureConfig,
    profile_log10_pressure_bar: Float[np.ndarray, " profile_pressure"],
    log_pressure_nodes_cgs: Float[np.ndarray, " node"],
) -> dict[str, np.ndarray]:
    temperature_profile_percentiles: DatasetWithDimensions["percentile pressure"] = (
        calculate_temperature_profile_percentiles(
            reconstituted_results,
            MLE_reconstituted_results,
            config.TP_node_variable_names,
            log_pressure_nodes_cgs,
            profile_log10_pressure_bar,
            config.smoothing_parameter,
            temperature_bump_parameter_names=config.temperature_bump_parameter_names,
        )
    )
    weighted_percentile_profiles: Float[np.ndarray, "percentile profile_pressure"] = (
        temperature_profile_percentiles.temperature_percentile.to_numpy()
    )
    MLE_temperature_profile: Float[np.ndarray, " profile_pressure"] = (
        temperature_profile_percentiles.MLE_temperature.to_numpy()
    )

    median: Float[np.ndarray, " profile_pressure"] = weighted_percentile_profiles[2, :]
    lower_1sigma: Float[np.ndarray, " profile_pressure"] = weighted_percentile_profiles[
        1, :
    ]
    upper_1sigma: Float[np.ndarray, " profile_pressure"] = weighted_percentile_profiles[
        3, :
    ]
    lower_2sigma: Float[np.ndarray, " profile_pressure"] = weighted_percentile_profiles[
        0, :
    ]
    upper_2sigma: Float[np.ndarray, " profile_pressure"] = weighted_percentile_profiles[
        4, :
    ]

    shallowest_log10_pressure_bar: float = float(profile_log10_pressure_bar.min())
    deepest_log10_pressure_bar: float = (
        config.lower_row_deepest_log10_pressure_bar
        if config.lower_row_deepest_log10_pressure_bar is not None
        else 0.0
    )

    shown_pressure_mask: Bool[np.ndarray, " profile_pressure"] = (
        profile_log10_pressure_bar >= shallowest_log10_pressure_bar
    ) & (profile_log10_pressure_bar <= deepest_log10_pressure_bar)
    shown_log10_pressures_bar: Float[np.ndarray, " shown_profile_pressure"] = (
        profile_log10_pressure_bar[shown_pressure_mask]
    )

    for (
        cloud_top_log10_pressure_in_bar,
        cloud_bottom_log10_pressure_in_bar,
        cloud_color,
    ) in resolve_cloud_spans(config):
        temperature_pressure_axis.axhspan(
            cloud_top_log10_pressure_in_bar,
            cloud_bottom_log10_pressure_in_bar,
            facecolor=cloud_color,
            edgecolor="grey",
            alpha=0.5,
            zorder=0,
        )

    temperature_pressure_axis.fill_betweenx(
        shown_log10_pressures_bar,
        lower_2sigma[shown_pressure_mask],
        upper_2sigma[shown_pressure_mask],
        color="firebrick",
        alpha=0.15,
    )
    temperature_pressure_axis.fill_betweenx(
        shown_log10_pressures_bar,
        lower_1sigma[shown_pressure_mask],
        upper_1sigma[shown_pressure_mask],
        color="firebrick",
        alpha=0.33,
    )
    temperature_pressure_axis.plot(
        median[shown_pressure_mask],
        shown_log10_pressures_bar,
        color="firebrick",
        linewidth=2,
    )
    temperature_pressure_axis.plot(
        MLE_temperature_profile[shown_pressure_mask],
        shown_log10_pressures_bar,
        color="black",
        linestyle="dashed",
        linewidth=2,
    )

    temperature_pressure_axis.set_xlabel(
        "Temperature (K)", fontsize=config.axis_label_fontsize
    )
    temperature_pressure_axis.set_ylabel(
        r"$\log_{10}$ P (bar)", fontsize=config.axis_label_fontsize
    )
    temperature_pressure_axis.invert_yaxis()

    temperature_pressure_profile_summary: dict[str, np.ndarray] = {
        "median": median,
        "lower_1sigma": lower_1sigma,
        "upper_1sigma": upper_1sigma,
        "lower_2sigma": lower_2sigma,
        "upper_2sigma": upper_2sigma,
        "MLE_profile": MLE_temperature_profile,
        "TP_mask": shown_pressure_mask,
        "TP_log10_pressures_in_bar": shown_log10_pressures_bar,
    }

    return temperature_pressure_profile_summary


def plot_contribution_function(
    contribution_function_axis: plt.Axes,
    contribution_function: DataArrayWithDimensions["wavelength pressure species"],
    wavelengths_in_microns: Float[np.ndarray, " wavelength"],
    log10_pressures_in_bar: Float[np.ndarray, " layer"],
    config: MergedFigureConfig,
    common_x_minimum: float,
    common_x_maximum: float,
) -> None:
    maximum_total_contribution: float = float(
        np.nanmax(contribution_function.sum("species").values)
    )

    cloud_spans_drawn: bool = False

    for species_config in config.contribution_species:
        if species_config.is_cloud:
            if not cloud_spans_drawn:
                cloud_spans_drawn: bool = True

                for (
                    cloud_top_log10_pressure_in_bar,
                    cloud_bottom_log10_pressure_in_bar,
                    cloud_color,
                ) in resolve_cloud_spans(config):
                    contribution_function_axis.axhspan(
                        cloud_top_log10_pressure_in_bar,
                        cloud_bottom_log10_pressure_in_bar,
                        facecolor=cloud_color,
                        edgecolor="grey",
                        alpha=0.5,
                        zorder=species_config.zorder,
                    )
        else:
            if species_config.species_name not in contribution_function.species.values:
                continue

            normalized_contribution: Float[np.ndarray, "wavelength layer"] = (
                contribution_function.sel(species=species_config.species_name).values
                / maximum_total_contribution
            )

            rgba: Float[np.ndarray, "layer wavelength 4"] = convert_value_to_rgba(
                normalized_contribution.T,
                species_config.rgb_color,
                max_alpha=species_config.max_alpha,
            )

            contribution_function_axis.pcolormesh(
                wavelengths_in_microns,
                log10_pressures_in_bar,
                rgba,
                shading="nearest",
                zorder=species_config.zorder,
            )

        contribution_function_axis.text(
            *species_config.label_position,
            species_config.label,
            color=(
                "black"
                if species_config.is_cloud
                else mcolors.to_hex(species_config.rgb_color)
            ),
            fontsize=config.axis_label_fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )

    first_wavelength_spacing: float = (
        wavelengths_in_microns[1] - wavelengths_in_microns[0]
    )
    last_wavelength_spacing: float = (
        wavelengths_in_microns[-1] - wavelengths_in_microns[-2]
    )
    contribution_x_minimum: float = (
        wavelengths_in_microns[0] - first_wavelength_spacing / 2
    )
    contribution_x_maximum: float = (
        wavelengths_in_microns[-1] + last_wavelength_spacing / 2
    )

    spectral_group_edges_in_microns: list[float] = sorted(
        [
            edge_wavelength
            for edge_pair in config.spectral_groups.values()
            for edge_wavelength in edge_pair
        ]
    )
    for edge_index in range(1, len(spectral_group_edges_in_microns) - 1, 2):
        contribution_function_axis.axvspan(
            spectral_group_edges_in_microns[edge_index],
            spectral_group_edges_in_microns[edge_index + 1],
            facecolor="white",
            edgecolor="dimgray",
            linewidth=2,
            hatch="//",
            zorder=3,
        )

    contribution_function_axis.axvspan(
        common_x_minimum,
        contribution_x_minimum,
        facecolor="white",
        edgecolor="dimgray",
        linewidth=2,
        hatch="//",
        zorder=3,
    )
    contribution_function_axis.axvspan(
        contribution_x_maximum,
        common_x_maximum,
        facecolor="white",
        edgecolor="dimgray",
        linewidth=2,
        hatch="//",
        zorder=3,
    )

    contribution_function_axis.set_ylim(
        config.lower_row_deepest_log10_pressure_bar
        if config.lower_row_deepest_log10_pressure_bar is not None
        else 0,
        log10_pressures_in_bar.min(),
    )
    contribution_function_axis.set_xlabel(
        "Wavelength (\u00b5m)", fontsize=config.axis_label_fontsize
    )
    contribution_function_axis.set_xlim(common_x_minimum, common_x_maximum)
    contribution_function_axis.tick_params(
        labelleft=False,
        axis="x",
        labelrotation=config.tick_rotation,
        labelsize=config.tick_label_fontsize,
    )

    for group_name, (
        minimum_wavelength_in_microns,
        maximum_wavelength_in_microns,
    ) in config.spectral_groups.items():
        contribution_function_axis.axvline(
            x=minimum_wavelength_in_microns,
            color="white",
            linestyle="--",
            linewidth=0.8,
            alpha=0.5,
        )
        contribution_function_axis.axvline(
            x=maximum_wavelength_in_microns,
            color="white",
            linestyle="--",
            linewidth=0.8,
            alpha=0.5,
        )
        contribution_function_axis.text(
            (minimum_wavelength_in_microns + maximum_wavelength_in_microns) / 2,
            log10_pressures_in_bar[0] + 0.15,
            group_name,
            ha="center",
            va="top",
            color="white",
            fontsize=10,
            fontweight="bold",
        )


def plot_colorbars(
    figure: plt.Figure,
    contribution_function_axis: plt.Axes,
    config: MergedFigureConfig,
) -> None:
    figure.canvas.draw()

    contribution_function_bounding_box = contribution_function_axis.get_position()
    colorbar_height: float = contribution_function_bounding_box.height
    gamma_normalization: mcolors.PowerNorm = mcolors.PowerNorm(
        gamma=0.5, vmin=0, vmax=1
    )

    colorbar_species: list[ContributionSpeciesConfig] = [
        species_config
        for species_config in config.contribution_species
        if not species_config.is_cloud
    ]

    for colorbar_index, species_config in enumerate(colorbar_species):
        colorbar_x_position: float = (
            contribution_function_bounding_box.x1
            + config.colorbar_pad
            + colorbar_index * (config.colorbar_width + config.colorbar_gap)
        )

        colorbar_axis: plt.Axes = figure.add_axes(
            [
                colorbar_x_position,
                contribution_function_bounding_box.y0,
                config.colorbar_width,
                colorbar_height,
            ]
        )

        scalar_mappable: cm.ScalarMappable = cm.ScalarMappable(
            norm=gamma_normalization, cmap=species_config.colormap
        )
        colorbar = figure.colorbar(scalar_mappable, cax=colorbar_axis)

        if colorbar_index < len(colorbar_species) - 1:
            colorbar.ax.set_yticklabels([])


def plot_histogram_insets(
    spectrum_axis: plt.Axes,
    figure: plt.Figure,
    reconstituted_results: DatasetWithDimensions[" sample"],
    config: MergedFigureConfig,
) -> None:
    if not config.histogram_insets:
        return

    sample_weights: Float[np.ndarray, " sample"] = np.exp(
        reconstituted_results.log_weight.values
        - np.max(reconstituted_results.log_weight.values)
    )
    sample_weights /= np.sum(sample_weights)

    figure.canvas.draw()

    spectrum_bounding_box = spectrum_axis.get_position()
    spectrum_aspect_ratio: float = (
        spectrum_bounding_box.width / spectrum_bounding_box.height
    )
    inset_width: float = config.inset_width
    inset_height: float = inset_width * spectrum_aspect_ratio

    for inset_config in config.histogram_insets:
        values: Float[np.ndarray, " sample"] = reconstituted_results[
            inset_config.variable_name
        ].values
        finite_mask: Bool[np.ndarray, " sample"] = np.isfinite(values)
        values: Float[np.ndarray, " finite_sample"] = values[finite_mask]
        weights: Float[np.ndarray, " finite_sample"] = sample_weights[finite_mask]

        inset_axis: plt.Axes = spectrum_axis.inset_axes(
            [*inset_config.position, inset_width, inset_height]
        )
        inset_axis.set_box_aspect(1)

        histogram_minimum: float = np.percentile(
            values, 0.13, weights=weights, method="inverted_cdf"
        )
        histogram_maximum: float = np.percentile(
            values, 99.87, weights=weights, method="inverted_cdf"
        )
        histogram_margin: float = (histogram_maximum - histogram_minimum) * 0.05
        inset_axis.set_xlim(
            histogram_minimum - histogram_margin, histogram_maximum + histogram_margin
        )

        inset_axis.hist(
            values,
            bins=20,
            range=(histogram_minimum, histogram_maximum),
            weights=weights,
            color="black",
            alpha=0.7,
            density=True,
            histtype="step",
            linewidth=1.5,
        )
        inset_axis.tick_params(
            axis="x",
            labelsize=config.tick_label_fontsize,
            labelrotation=config.tick_rotation,
            top=False,
            labeltop=False,
            bottom=True,
            labelbottom=True,
        )
        inset_axis.xaxis.set_ticks_position("bottom")
        inset_axis.set_yticks([])

        for spine_name in ("top", "left", "right"):
            inset_axis.spines[spine_name].set_visible(False)

        median_value: float = np.percentile(
            values, 50, weights=weights, method="inverted_cdf"
        )
        lower_68_percent_bound: float = np.percentile(
            values, 16, weights=weights, method="inverted_cdf"
        )
        upper_68_percent_bound: float = np.percentile(
            values, 84, weights=weights, method="inverted_cdf"
        )
        lower_error: float = median_value - lower_68_percent_bound
        upper_error: float = upper_68_percent_bound - median_value

        number_format: str = ".0f" if inset_config.integer_format else ".2f"
        rounding_digits: int = 0 if inset_config.integer_format else 2

        if round(lower_error, rounding_digits) == round(upper_error, rounding_digits):
            credible_interval_text: str = (
                f"{inset_config.label} $= {median_value:{number_format}} "
                f"\\pm {lower_error:{number_format}}$"
            )
        else:
            credible_interval_text: str = (
                f"{inset_config.label} $= {median_value:{number_format}}"
                f"^{{+{upper_error:{number_format}}}}"
                f"_{{-{lower_error:{number_format}}}}$"
            )

        if inset_config.unit:
            credible_interval_text += f" {inset_config.unit}"

        inset_axis.text(
            0.5,
            1.02,
            credible_interval_text,
            transform=inset_axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=16,
            fontweight="bold",
        )


def create_merged_figure(
    config: MergedFigureConfig,
    calibrated_emission_model: DataArrayWithDimensions[" wavelength"],
    calibrated_data: DatasetWithDimensions[" wavelength"],
    model_and_data: DatasetWithDimensions[" wavelength"],
    reconstituted_results: DatasetWithDimensions[" sample"],
    MLE_reconstituted_results: DatasetWithDimensions[""],
    contribution_function: DataArrayWithDimensions["wavelength pressure species"],
    output_filepath: Path,
) -> plt.Figure:
    wavelengths_in_microns: Float[np.ndarray, " wavelength"] = (
        contribution_function.coords["wavelength"].values * 1e4
    )
    pressures_in_barye: Float[np.ndarray, " layer"] = contribution_function.coords[
        "pressure"
    ].values
    log10_pressures_in_bar: Float[np.ndarray, " layer"] = (
        np.log10(pressures_in_barye) - 6.0
    )

    minimum_wavelength_in_microns: float = min(
        float(calibrated_emission_model.wavelength.min().values),
        float(
            wavelengths_in_microns[0]
            - (wavelengths_in_microns[1] - wavelengths_in_microns[0]) / 2
        ),
    )
    maximum_wavelength_in_microns: float = max(
        float(calibrated_emission_model.wavelength.max().values),
        float(
            wavelengths_in_microns[-1]
            + (wavelengths_in_microns[-1] - wavelengths_in_microns[-2]) / 2
        ),
    )
    common_x_minimum: float = minimum_wavelength_in_microns - config.x_pad
    common_x_maximum: float = maximum_wavelength_in_microns + config.x_pad

    figure: plt.Figure = plt.figure(figsize=config.figsize)
    grid: GridSpec = GridSpec(
        3,
        2,
        width_ratios=config.width_ratios,
        height_ratios=config.height_ratios,
        hspace=config.hspace,
        wspace=config.wspace,
        figure=figure,
    )

    blank_axis: plt.Axes = figure.add_subplot(grid[0, 0])
    blank_axis.set_visible(False)
    spectrum_axis: plt.Axes = figure.add_subplot(grid[0, 1])
    residual_axis: plt.Axes = figure.add_subplot(grid[1, 1], sharex=spectrum_axis)
    temperature_pressure_axis: plt.Axes = figure.add_subplot(grid[2, 0])
    contribution_function_axis: plt.Axes = figure.add_subplot(
        grid[2, 1], sharex=spectrum_axis, sharey=temperature_pressure_axis
    )

    plot_spectrum(spectrum_axis, calibrated_emission_model, calibrated_data, config)
    spectrum_axis.set_xlim(common_x_minimum, common_x_maximum)

    plot_histogram_insets(spectrum_axis, figure, reconstituted_results, config)

    plot_residuals(residual_axis, model_and_data, config)

    profile_log10_pressure_bar: Float[np.ndarray, " profile_pressure"] = (
        config.profile_log10_pressures_in_bar
    )
    plot_temperature_pressure_profile(
        temperature_pressure_axis,
        reconstituted_results,
        MLE_reconstituted_results,
        config,
        profile_log10_pressure_bar,
        config.log_pressure_nodes_cgs,
    )

    plot_contribution_function(
        contribution_function_axis,
        contribution_function,
        wavelengths_in_microns,
        log10_pressures_in_bar,
        config,
        common_x_minimum,
        common_x_maximum,
    )

    plot_colorbars(figure, contribution_function_axis, config)

    figure.savefig(output_filepath, bbox_inches="tight", dpi=150)
    plt.close(figure)
    print(f"Saved: {output_filepath}")

    return figure


def plot_weighted_histogram(
    axis: plt.Axes,
    values: Float[np.ndarray, " sample"],
    weights: Float[np.ndarray, " sample"],
    label: str,
    unit: str = "",
    integer_format: bool = False,
    tick_label_fontsize: int = 14,
    tick_rotation: float = 60,
    box_aspect: float | None = 1,
) -> None:
    finite_mask: Bool[np.ndarray, " sample"] = np.isfinite(values)
    values: Float[np.ndarray, " finite_sample"] = values[finite_mask]
    weights: Float[np.ndarray, " finite_sample"] = weights[finite_mask]

    histogram_minimum: float = np.percentile(
        values, 0.13, weights=weights, method="inverted_cdf"
    )
    histogram_maximum: float = np.percentile(
        values, 99.87, weights=weights, method="inverted_cdf"
    )
    histogram_margin: float = (histogram_maximum - histogram_minimum) * 0.05
    axis.set_xlim(
        histogram_minimum - histogram_margin, histogram_maximum + histogram_margin
    )

    axis.hist(
        values,
        bins=20,
        range=(histogram_minimum, histogram_maximum),
        weights=weights,
        color="black",
        alpha=0.7,
        density=True,
        histtype="step",
        linewidth=1.5,
    )

    if box_aspect is not None:
        axis.set_box_aspect(box_aspect)

    axis.tick_params(
        axis="x",
        labelsize=tick_label_fontsize,
        labelrotation=tick_rotation,
        top=False,
        labeltop=False,
        bottom=True,
        labelbottom=True,
    )
    axis.xaxis.set_ticks_position("bottom")
    axis.set_yticks([])

    for spine_name in ("top", "left", "right"):
        axis.spines[spine_name].set_visible(False)

    median_value: float = np.percentile(
        values, 50, weights=weights, method="inverted_cdf"
    )
    lower_68_percent_bound: float = np.percentile(
        values, 16, weights=weights, method="inverted_cdf"
    )
    upper_68_percent_bound: float = np.percentile(
        values, 84, weights=weights, method="inverted_cdf"
    )
    lower_error: float = median_value - lower_68_percent_bound
    upper_error: float = upper_68_percent_bound - median_value

    number_format: str = ".0f" if integer_format else ".2f"
    rounding_digits: int = 0 if integer_format else 2

    if round(lower_error, rounding_digits) == round(upper_error, rounding_digits):
        credible_interval_text: str = (
            f"{label} $= {median_value:{number_format}} "
            f"\\pm {lower_error:{number_format}}$"
        )
    else:
        credible_interval_text: str = (
            f"{label} $= {median_value:{number_format}}"
            f"^{{+{upper_error:{number_format}}}}"
            f"_{{-{lower_error:{number_format}}}}$"
        )

    if unit:
        credible_interval_text += f" {unit}"

    axis.text(
        0.5,
        1.02,
        credible_interval_text,
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=16,
        fontweight="bold",
    )


def create_merged_figure_v2(
    config: MergedFigureConfig,
    calibrated_emission_model: DataArrayWithDimensions[" wavelength"],
    calibrated_data: DatasetWithDimensions[" wavelength"],
    model_and_data: DatasetWithDimensions[" wavelength"],
    reconstituted_results: DatasetWithDimensions[" sample"],
    MLE_reconstituted_results: DatasetWithDimensions[""],
    contribution_function: DataArrayWithDimensions["wavelength pressure species"],
    output_filepath: Path,
    upper_left_histograms: list[HistogramInsetConfig],
    inset_histograms: list[HistogramInsetConfig],
) -> plt.Figure:
    wavelengths_in_microns: Float[np.ndarray, " wavelength"] = (
        contribution_function.coords["wavelength"].values * 1e4
    )
    pressures_in_barye: Float[np.ndarray, " layer"] = contribution_function.coords[
        "pressure"
    ].values
    log10_pressures_in_bar: Float[np.ndarray, " layer"] = (
        np.log10(pressures_in_barye) - 6.0
    )

    minimum_wavelength_in_microns: float = min(
        float(calibrated_emission_model.wavelength.min().values),
        float(
            wavelengths_in_microns[0]
            - (wavelengths_in_microns[1] - wavelengths_in_microns[0]) / 2
        ),
    )
    maximum_wavelength_in_microns: float = max(
        float(calibrated_emission_model.wavelength.max().values),
        float(
            wavelengths_in_microns[-1]
            + (wavelengths_in_microns[-1] - wavelengths_in_microns[-2]) / 2
        ),
    )
    common_x_minimum: float = minimum_wavelength_in_microns - config.x_pad
    common_x_maximum: float = maximum_wavelength_in_microns + config.x_pad

    figure: plt.Figure = plt.figure(figsize=config.figsize)
    grid: GridSpec = GridSpec(
        3,
        2,
        width_ratios=config.width_ratios,
        height_ratios=config.height_ratios,
        hspace=config.hspace,
        wspace=config.wspace,
        figure=figure,
    )

    number_of_upper_left_histograms: int = len(upper_left_histograms)
    upper_left_grid = grid[0:2, 0].subgridspec(
        number_of_upper_left_histograms, 1, hspace=0.25
    )
    upper_left_axes: list[plt.Axes] = [
        figure.add_subplot(upper_left_grid[histogram_index, 0])
        for histogram_index in range(number_of_upper_left_histograms)
    ]
    for upper_left_axis in upper_left_axes:
        axis_position = upper_left_axis.get_position()
        upper_left_axis.set_position(
            [
                axis_position.x0,
                axis_position.y0,
                axis_position.width * 0.72,
                axis_position.height * 0.85,
            ]
        )

    spectrum_axis: plt.Axes = figure.add_subplot(grid[0, 1])
    residual_axis: plt.Axes = figure.add_subplot(grid[1, 1], sharex=spectrum_axis)
    temperature_pressure_axis: plt.Axes = figure.add_subplot(grid[2, 0])
    contribution_function_axis: plt.Axes = figure.add_subplot(
        grid[2, 1], sharex=spectrum_axis, sharey=temperature_pressure_axis
    )

    plot_spectrum(spectrum_axis, calibrated_emission_model, calibrated_data, config)
    spectrum_axis.set_xlim(common_x_minimum, common_x_maximum)

    plot_residuals(residual_axis, model_and_data, config)

    profile_log10_pressure_bar: Float[np.ndarray, " profile_pressure"] = (
        config.profile_log10_pressures_in_bar
    )
    plot_temperature_pressure_profile(
        temperature_pressure_axis,
        reconstituted_results,
        MLE_reconstituted_results,
        config,
        profile_log10_pressure_bar,
        config.log_pressure_nodes_cgs,
    )

    plot_contribution_function(
        contribution_function_axis,
        contribution_function,
        wavelengths_in_microns,
        log10_pressures_in_bar,
        config,
        common_x_minimum,
        common_x_maximum,
    )

    plot_colorbars(figure, contribution_function_axis, config)

    sample_weights: Float[np.ndarray, " sample"] = np.exp(
        reconstituted_results.log_weight.values
        - np.max(reconstituted_results.log_weight.values)
    )
    sample_weights /= np.sum(sample_weights)

    for upper_left_axis, histogram_config in zip(
        upper_left_axes, upper_left_histograms
    ):
        plot_weighted_histogram(
            upper_left_axis,
            reconstituted_results[histogram_config.variable_name].values,
            sample_weights,
            label=histogram_config.label,
            unit=histogram_config.unit,
            integer_format=histogram_config.integer_format,
            tick_label_fontsize=config.tick_label_fontsize,
            tick_rotation=config.tick_rotation,
            box_aspect=None,
        )

    figure.canvas.draw()

    spectrum_bounding_box = spectrum_axis.get_position()
    spectrum_aspect_ratio: float = (
        spectrum_bounding_box.width / spectrum_bounding_box.height
    )
    inset_width: float = config.inset_width
    inset_height: float = inset_width * spectrum_aspect_ratio

    for histogram_config in inset_histograms:
        inset_axis: plt.Axes = spectrum_axis.inset_axes(
            [*histogram_config.position, inset_width, inset_height]
        )

        plot_weighted_histogram(
            inset_axis,
            reconstituted_results[histogram_config.variable_name].values,
            sample_weights,
            label=histogram_config.label,
            unit=histogram_config.unit,
            integer_format=histogram_config.integer_format,
            tick_label_fontsize=config.tick_label_fontsize,
            tick_rotation=config.tick_rotation,
            box_aspect=1,
        )

    figure.savefig(output_filepath, bbox_inches="tight", dpi=150)
    plt.close(figure)
    print(f"Saved: {output_filepath}")

    return figure
