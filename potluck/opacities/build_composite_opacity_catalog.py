import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import msgspec
import numpy as np
import xarray as xr
from jaxtyping import Float
from scipy.optimize import brentq

from potluck.common.basic_types import DatasetWithDimensions
from potluck.common.constants_and_conversions import MICRONS_TO_CM, hc_over_k
from potluck.forward_model.spectrum.convolve import FWHM_PER_STANDARD_DEVIATION

SECOND_RADIATION_CONSTANT_IN_MICRON_K: Final[float] = hc_over_k / MICRONS_TO_CM


class DataWindowCompositeCatalogInputs(
    msgspec.Struct, kw_only=True, forbid_unknown_fields=True
):
    source_catalog_filepaths: list[str]
    data_filepath: str
    output_filepath: str
    data_resolving_power: float
    gap_resolving_power: float
    wing_resolving_power: float
    padding_in_kernel_standard_deviations: float = 5.0
    window_padding_in_microns: float | None = None
    luminosity_wavelength_range_in_microns: tuple[float, float] | None = None
    estimated_effective_temperature_range_in_K: tuple[float, float] | None = None
    outside_flux_tolerance: float | None = None


@dataclass(frozen=True)
class CompositeWavelengthSegment:
    start_wavelength_in_microns: float
    stop_wavelength_in_microns: float
    source_index: int
    resolving_power: float | None


# TODO: docstring
def load_data_window_composite_catalog_inputs(
    specification_filepath: Path,
) -> DataWindowCompositeCatalogInputs:
    with open(specification_filepath, "rb") as specification_file:
        composite_catalog_inputs: DataWindowCompositeCatalogInputs = (
            msgspec.toml.decode(
                specification_file.read(), type=DataWindowCompositeCatalogInputs
            )
        )

    return composite_catalog_inputs


# TODO: docstring
def calculate_blackbody_flux_fraction_shortward(
    wavelength_times_temperature_in_micron_K: float,
) -> float:
    # The series for the integral of x^3 / (e^x - 1) from x = hc / (lambda k T).
    reduced_frequency: float = (
        SECOND_RADIATION_CONSTANT_IN_MICRON_K / wavelength_times_temperature_in_micron_K
    )

    number_of_terms: int = int(np.ceil(60.0 / reduced_frequency)) + 10
    term_indices: Float[np.ndarray, " term"] = np.arange(1, number_of_terms + 1)

    flux_fraction: float = float(
        15
        / np.pi**4
        * np.sum(
            np.exp(-term_indices * reduced_frequency)
            / term_indices
            * (
                reduced_frequency**3
                + 3 * reduced_frequency**2 / term_indices
                + 6 * reduced_frequency / term_indices**2
                + 6 / term_indices**3
            )
        )
    )

    return flux_fraction


# TODO: docstring
def calculate_wavelength_times_temperature_for_flux_fraction(
    shortward_flux_fraction: float,
) -> float:
    log10_wavelength_times_temperature: float = brentq(
        lambda log10_value: (
            calculate_blackbody_flux_fraction_shortward(10**log10_value)
            - shortward_flux_fraction
        ),
        2.0,
        7.0,
    )

    wavelength_times_temperature_in_micron_K: float = (
        10**log10_wavelength_times_temperature
    )

    return wavelength_times_temperature_in_micron_K


# TODO: docstring
def calculate_luminosity_wavelength_range_in_microns(
    effective_temperature_range_in_K: tuple[float, float],
    outside_flux_tolerance: float,
) -> tuple[float, float]:
    coolest_temperature_in_K, hottest_temperature_in_K = sorted(
        effective_temperature_range_in_K
    )

    minimum_wavelength_in_microns: float = (
        calculate_wavelength_times_temperature_for_flux_fraction(
            outside_flux_tolerance / 2
        )
        / hottest_temperature_in_K
    )
    maximum_wavelength_in_microns: float = (
        calculate_wavelength_times_temperature_for_flux_fraction(
            1 - outside_flux_tolerance / 2
        )
        / coolest_temperature_in_K
    )

    return minimum_wavelength_in_microns, maximum_wavelength_in_microns


# TODO: docstring
def print_blackbody_coverage(
    luminosity_wavelength_range_in_microns: tuple[float, float],
    effective_temperatures_in_K: Sequence[float],
) -> None:
    minimum_wavelength_in_microns, maximum_wavelength_in_microns = (
        luminosity_wavelength_range_in_microns
    )

    for effective_temperature_in_K in effective_temperatures_in_K:
        shortward_flux_fraction: float = calculate_blackbody_flux_fraction_shortward(
            minimum_wavelength_in_microns * effective_temperature_in_K
        )
        longward_flux_fraction: float = 1 - calculate_blackbody_flux_fraction_shortward(
            maximum_wavelength_in_microns * effective_temperature_in_K
        )

        print(
            f"At T_eff = {effective_temperature_in_K:g} K, a blackbody has "
            f"{100 * shortward_flux_fraction:.3g}% of its flux below "
            f"{minimum_wavelength_in_microns:.3g} microns and "
            f"{100 * longward_flux_fraction:.3g}% above "
            f"{maximum_wavelength_in_microns:.3g} microns."
        )


# TODO: docstring
def calculate_window_padding_in_microns(
    edge_wavelength_in_microns: float,
    edge_data_spacing_in_microns: float,
    data_resolving_power: float,
    padding_in_kernel_standard_deviations: float,
) -> float:
    kernel_standard_deviation_in_microns: float = edge_wavelength_in_microns / (
        data_resolving_power * FWHM_PER_STANDARD_DEVIATION
    )

    window_padding_in_microns: float = (
        edge_data_spacing_in_microns / 2
        + padding_in_kernel_standard_deviations * kernel_standard_deviation_in_microns
    )

    return window_padding_in_microns


# TODO: docstring
def calculate_data_windows_in_microns(
    data: DatasetWithDimensions[" wavelength"],
    data_resolving_power: float,
    padding_in_kernel_standard_deviations: float,
    window_padding_in_microns: float | None = None,
) -> list[tuple[float, float]]:
    windows_in_microns: list[tuple[float, float]] = []

    for spectral_group, group_data in data.groupby("spectral_group"):
        group_wavelengths_in_microns: Float[np.ndarray, " data_point"] = np.sort(
            group_data.wavelength.to_numpy()
        )

        if window_padding_in_microns is None:
            short_padding_in_microns: float = calculate_window_padding_in_microns(
                group_wavelengths_in_microns[0],
                group_wavelengths_in_microns[1] - group_wavelengths_in_microns[0],
                data_resolving_power,
                padding_in_kernel_standard_deviations,
            )
            long_padding_in_microns: float = calculate_window_padding_in_microns(
                group_wavelengths_in_microns[-1],
                group_wavelengths_in_microns[-1] - group_wavelengths_in_microns[-2],
                data_resolving_power,
                padding_in_kernel_standard_deviations,
            )
        else:
            short_padding_in_microns: float = window_padding_in_microns
            long_padding_in_microns: float = window_padding_in_microns

        window_in_microns: tuple[float, float] = (
            float(group_wavelengths_in_microns[0] - short_padding_in_microns),
            float(group_wavelengths_in_microns[-1] + long_padding_in_microns),
        )
        print(
            f"Spectral group {spectral_group}: window {window_in_microns[0]:.5f} to "
            f"{window_in_microns[1]:.5f} microns (padding {short_padding_in_microns:.4f}"
            f" and {long_padding_in_microns:.4f} microns)."
        )
        windows_in_microns.append(window_in_microns)

    windows_in_microns: list[tuple[float, float]] = sorted(windows_in_microns)

    joined_windows_in_microns: list[tuple[float, float]] = [windows_in_microns[0]]
    for window_start_in_microns, window_stop_in_microns in windows_in_microns[1:]:
        previous_start_in_microns, previous_stop_in_microns = joined_windows_in_microns[
            -1
        ]

        if window_start_in_microns <= previous_stop_in_microns:
            joined_windows_in_microns[-1] = (
                previous_start_in_microns,
                max(previous_stop_in_microns, window_stop_in_microns),
            )
        else:
            joined_windows_in_microns.append(
                (window_start_in_microns, window_stop_in_microns)
            )

    return joined_windows_in_microns


# TODO: docstring
def calculate_source_coverages_in_microns(
    source_catalogs: Sequence[DatasetWithDimensions["wavelength pressure temperature"]],
) -> list[tuple[float, float]]:
    source_coverages_in_microns: list[tuple[float, float]] = [
        (
            float(source_catalog.wavelength.min()),
            float(np.nextafter(source_catalog.wavelength.max(), np.inf)),
        )
        for source_catalog in source_catalogs
    ]

    return source_coverages_in_microns


# TODO: docstring
def assign_interval_to_sources(
    interval_in_microns: tuple[float, float],
    source_coverages_in_microns: Sequence[tuple[float, float]],
    resolving_power: float | None,
) -> list[CompositeWavelengthSegment]:
    uncovered_intervals_in_microns: list[tuple[float, float]] = [interval_in_microns]
    composite_segments: list[CompositeWavelengthSegment] = []

    for source_index, (
        coverage_start_in_microns,
        coverage_stop_in_microns,
    ) in enumerate(source_coverages_in_microns):
        still_uncovered_intervals_in_microns: list[tuple[float, float]] = []

        for start_in_microns, stop_in_microns in uncovered_intervals_in_microns:
            covered_start_in_microns: float = max(
                start_in_microns, coverage_start_in_microns
            )
            covered_stop_in_microns: float = min(
                stop_in_microns, coverage_stop_in_microns
            )

            if covered_start_in_microns >= covered_stop_in_microns:
                still_uncovered_intervals_in_microns.append(
                    (start_in_microns, stop_in_microns)
                )
                continue

            composite_segments.append(
                CompositeWavelengthSegment(
                    start_wavelength_in_microns=covered_start_in_microns,
                    stop_wavelength_in_microns=covered_stop_in_microns,
                    source_index=source_index,
                    resolving_power=resolving_power,
                )
            )

            if start_in_microns < covered_start_in_microns:
                still_uncovered_intervals_in_microns.append(
                    (start_in_microns, covered_start_in_microns)
                )
            if covered_stop_in_microns < stop_in_microns:
                still_uncovered_intervals_in_microns.append(
                    (covered_stop_in_microns, stop_in_microns)
                )

        uncovered_intervals_in_microns: list[tuple[float, float]] = (
            still_uncovered_intervals_in_microns
        )

    for start_in_microns, stop_in_microns in uncovered_intervals_in_microns:
        print(
            f"No source catalog covers {start_in_microns:.5f} to {stop_in_microns:.5f} "
            "microns; the composite leaves it out."
        )

    return composite_segments


# TODO: docstring
def build_composite_wavelength_segments(
    windows_in_microns: Sequence[tuple[float, float]],
    luminosity_wavelength_range_in_microns: tuple[float, float],
    source_coverages_in_microns: Sequence[tuple[float, float]],
    gap_resolving_power: float,
    wing_resolving_power: float,
) -> list[CompositeWavelengthSegment]:
    minimum_wavelength_in_microns: float = min(
        luminosity_wavelength_range_in_microns[0], windows_in_microns[0][0]
    )
    maximum_wavelength_in_microns: float = max(
        luminosity_wavelength_range_in_microns[1], windows_in_microns[-1][1]
    )

    intervals_with_resolving_powers: list[tuple[tuple[float, float], float | None]] = [
        (
            (minimum_wavelength_in_microns, windows_in_microns[0][0]),
            wing_resolving_power,
        )
    ]
    for window_index, window_in_microns in enumerate(windows_in_microns):
        intervals_with_resolving_powers.append((window_in_microns, None))

        if window_index + 1 < len(windows_in_microns):
            gap_in_microns: tuple[float, float] = (
                window_in_microns[1],
                windows_in_microns[window_index + 1][0],
            )
            intervals_with_resolving_powers.append(
                (gap_in_microns, gap_resolving_power)
            )
    intervals_with_resolving_powers.append(
        (
            (windows_in_microns[-1][1], maximum_wavelength_in_microns),
            wing_resolving_power,
        )
    )

    composite_segments: list[CompositeWavelengthSegment] = [
        composite_segment
        for interval_in_microns, resolving_power in intervals_with_resolving_powers
        if interval_in_microns[0] < interval_in_microns[1]
        for composite_segment in assign_interval_to_sources(
            interval_in_microns, source_coverages_in_microns, resolving_power
        )
    ]

    composite_segments: list[CompositeWavelengthSegment] = sorted(
        composite_segments, key=lambda segment: segment.start_wavelength_in_microns
    )

    return composite_segments


# TODO: docstring
def sample_source_in_segment(
    source_catalog: DatasetWithDimensions["wavelength pressure temperature"],
    composite_segment: CompositeWavelengthSegment,
) -> DatasetWithDimensions["wavelength pressure temperature"]:
    source_wavelengths_in_microns: Float[np.ndarray, " wavelength"] = (
        source_catalog.wavelength.to_numpy()
    )
    is_in_segment: np.ndarray = (
        source_wavelengths_in_microns >= composite_segment.start_wavelength_in_microns
    ) & (source_wavelengths_in_microns < composite_segment.stop_wavelength_in_microns)

    segment_catalog: DatasetWithDimensions["wavelength pressure temperature"] = (
        source_catalog.isel(wavelength=np.flatnonzero(is_in_segment))
    )

    if (
        composite_segment.resolving_power is None
        or segment_catalog.sizes["wavelength"] < 2
    ):
        return segment_catalog

    source_resolving_power: float = 1 / np.median(
        np.diff(np.log(segment_catalog.wavelength.to_numpy()))
    )
    # Every N-th point is kept (opacity sampling): averaging the cross-sections would
    # fill in the windows between lines.
    sampling_step: int = max(
        1, round(source_resolving_power / composite_segment.resolving_power)
    )

    sampled_segment_catalog: DatasetWithDimensions[
        "wavelength pressure temperature"
    ] = segment_catalog.isel(wavelength=slice(None, None, sampling_step))

    return sampled_segment_catalog


# TODO: docstring
def align_catalog_to_primary_grid(
    segment_catalog: DatasetWithDimensions["wavelength pressure temperature"],
    primary_catalog: DatasetWithDimensions["wavelength pressure temperature"],
) -> DatasetWithDimensions["wavelength pressure temperature"]:
    missing_species: list[str] = [
        species
        for species in primary_catalog.data_vars
        if species not in segment_catalog.data_vars
    ]
    dropped_species: list[str] = [
        species
        for species in segment_catalog.data_vars
        if species not in primary_catalog.data_vars
    ]
    if missing_species:
        print(f"  Setting species missing from this source to zero: {missing_species}.")
    if dropped_species:
        print(f"  Leaving out species not in the primary catalog: {dropped_species}.")

    segment_catalog: DatasetWithDimensions["wavelength pressure temperature"] = (
        segment_catalog[
            [
                species
                for species in primary_catalog.data_vars
                if species in segment_catalog.data_vars
            ]
        ]
    )

    primary_pressures: Float[np.ndarray, " pressure"] = (
        primary_catalog.pressure.to_numpy()
    )
    primary_temperatures: Float[np.ndarray, " temperature"] = (
        primary_catalog.temperature.to_numpy()
    )

    has_primary_grid: bool = np.array_equal(
        segment_catalog.pressure.to_numpy(), primary_pressures
    ) and np.array_equal(segment_catalog.temperature.to_numpy(), primary_temperatures)

    if not has_primary_grid:
        held_pressures: Float[np.ndarray, " pressure"] = np.clip(
            primary_pressures,
            segment_catalog.pressure.min().item(),
            segment_catalog.pressure.max().item(),
        )
        held_temperatures: Float[np.ndarray, " temperature"] = np.clip(
            primary_temperatures,
            segment_catalog.temperature.min().item(),
            segment_catalog.temperature.max().item(),
        )

        segment_catalog: DatasetWithDimensions["wavelength pressure temperature"] = (
            segment_catalog.interp(
                pressure=held_pressures, temperature=held_temperatures
            ).assign_coords(
                pressure=primary_catalog.pressure,
                temperature=primary_catalog.temperature,
            )
        )

    for species in missing_species:
        segment_catalog[species] = xr.zeros_like(
            primary_catalog[species].isel(wavelength=0, drop=True)
        ).expand_dims(wavelength=segment_catalog.wavelength)

    aligned_segment_catalog: DatasetWithDimensions[
        "wavelength pressure temperature"
    ] = xr.Dataset(
        {
            species: segment_catalog[species].transpose(*primary_catalog[species].dims)
            for species in primary_catalog.data_vars
        }
    )

    return aligned_segment_catalog


# TODO: docstring
def assemble_composite_catalog(
    source_catalogs: Sequence[DatasetWithDimensions["wavelength pressure temperature"]],
    composite_segments: Sequence[CompositeWavelengthSegment],
) -> DatasetWithDimensions["wavelength pressure temperature"]:
    primary_catalog: DatasetWithDimensions["wavelength pressure temperature"] = (
        source_catalogs[0]
    )

    segment_catalogs: list[
        DatasetWithDimensions["wavelength pressure temperature"]
    ] = []
    for composite_segment in composite_segments:
        resolution_description: str = (
            "full resolution"
            if composite_segment.resolving_power is None
            else f"R = {composite_segment.resolving_power:g}"
        )
        print(
            f"{composite_segment.start_wavelength_in_microns:.5f} to "
            f"{composite_segment.stop_wavelength_in_microns:.5f} microns from source "
            f"{composite_segment.source_index} at {resolution_description}."
        )

        segment_catalog: DatasetWithDimensions["wavelength pressure temperature"] = (
            sample_source_in_segment(
                source_catalogs[composite_segment.source_index], composite_segment
            )
        )

        if composite_segment.source_index > 0:
            segment_catalog: DatasetWithDimensions[
                "wavelength pressure temperature"
            ] = align_catalog_to_primary_grid(segment_catalog, primary_catalog)

        segment_catalogs.append(segment_catalog)

    composite_catalog: DatasetWithDimensions["wavelength pressure temperature"] = (
        xr.concat(segment_catalogs, dim="wavelength", combine_attrs="drop")
    )
    for coordinate_name in ["pressure", "temperature", "wavelength"]:
        composite_catalog[coordinate_name].attrs = primary_catalog[
            coordinate_name
        ].attrs

    return composite_catalog


# TODO: docstring
def resolve_filepath(filepath: str, specification_directory: Path) -> Path:
    resolved_filepath: Path = specification_directory / Path(filepath).expanduser()

    return resolved_filepath


# TODO: docstring
def build_composite_opacity_catalog(
    composite_catalog_inputs: DataWindowCompositeCatalogInputs,
    specification_directory: Path,
) -> DatasetWithDimensions["wavelength pressure temperature"]:
    has_wavelength_range: bool = (
        composite_catalog_inputs.luminosity_wavelength_range_in_microns is not None
    )
    has_temperature_estimate: bool = (
        composite_catalog_inputs.estimated_effective_temperature_range_in_K is not None
        and composite_catalog_inputs.outside_flux_tolerance is not None
    )
    if has_wavelength_range == has_temperature_estimate:
        raise ValueError(
            "Give either luminosity_wavelength_range_in_microns, or both "
            "estimated_effective_temperature_range_in_K and outside_flux_tolerance."
        )

    if has_wavelength_range:
        luminosity_wavelength_range_in_microns: tuple[float, float] = (
            composite_catalog_inputs.luminosity_wavelength_range_in_microns
        )
    else:
        luminosity_wavelength_range_in_microns: tuple[float, float] = (
            calculate_luminosity_wavelength_range_in_microns(
                composite_catalog_inputs.estimated_effective_temperature_range_in_K,
                composite_catalog_inputs.outside_flux_tolerance,
            )
        )
    print(
        f"Luminosity range: {luminosity_wavelength_range_in_microns[0]:.4g} to "
        f"{luminosity_wavelength_range_in_microns[1]:.4g} microns."
    )
    if composite_catalog_inputs.estimated_effective_temperature_range_in_K is not None:
        print_blackbody_coverage(
            luminosity_wavelength_range_in_microns,
            composite_catalog_inputs.estimated_effective_temperature_range_in_K,
        )

    data: DatasetWithDimensions[" wavelength"] = xr.open_dataset(
        resolve_filepath(
            composite_catalog_inputs.data_filepath, specification_directory
        )
    )
    windows_in_microns: list[tuple[float, float]] = calculate_data_windows_in_microns(
        data,
        data_resolving_power=composite_catalog_inputs.data_resolving_power,
        padding_in_kernel_standard_deviations=(
            composite_catalog_inputs.padding_in_kernel_standard_deviations
        ),
        window_padding_in_microns=composite_catalog_inputs.window_padding_in_microns,
    )

    source_catalogs: list[DatasetWithDimensions["wavelength pressure temperature"]] = [
        xr.open_dataset(resolve_filepath(filepath, specification_directory))
        for filepath in composite_catalog_inputs.source_catalog_filepaths
    ]

    composite_segments: list[CompositeWavelengthSegment] = (
        build_composite_wavelength_segments(
            windows_in_microns,
            luminosity_wavelength_range_in_microns,
            calculate_source_coverages_in_microns(source_catalogs),
            gap_resolving_power=composite_catalog_inputs.gap_resolving_power,
            wing_resolving_power=composite_catalog_inputs.wing_resolving_power,
        )
    )

    composite_catalog: DatasetWithDimensions["wavelength pressure temperature"] = (
        assemble_composite_catalog(source_catalogs, composite_segments)
    )

    window_wavelengths_in_microns: Float[np.ndarray, " wavelength"] = np.concatenate(
        [
            composite_catalog.wavelength.sel(wavelength=slice(start, stop)).to_numpy()
            for start, stop in windows_in_microns
        ]
    )
    window_resolving_power: float = float(
        1 / np.median(np.diff(np.log(window_wavelengths_in_microns)))
    )
    window_point_fraction: float = (
        window_wavelengths_in_microns.size / composite_catalog.sizes["wavelength"]
    )
    print(
        f"{composite_catalog.sizes['wavelength']} wavelengths, "
        f"{100 * window_point_fraction:.1f}% of them in the data windows."
    )
    if window_point_fraction <= 0.5:
        print(
            "Warning: the data windows hold half the points or fewer, so the model's "
            "median wavelength spacing is not the windows' spacing."
        )

    composite_catalog: DatasetWithDimensions["wavelength pressure temperature"] = (
        composite_catalog.assign_attrs(
            window_resolving_power=window_resolving_power,
            data_windows_in_microns=np.ravel(windows_in_microns),
            luminosity_wavelength_range_in_microns=np.array(
                luminosity_wavelength_range_in_microns
            ),
            source_catalog_filepaths="; ".join(
                composite_catalog_inputs.source_catalog_filepaths
            ),
        )
    )

    return composite_catalog


# TODO: docstring
def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("specification_filepath", type=Path)
    arguments: argparse.Namespace = parser.parse_args()

    composite_catalog_inputs: DataWindowCompositeCatalogInputs = (
        load_data_window_composite_catalog_inputs(arguments.specification_filepath)
    )
    specification_directory: Path = arguments.specification_filepath.resolve().parent

    composite_catalog: DatasetWithDimensions["wavelength pressure temperature"] = (
        build_composite_opacity_catalog(
            composite_catalog_inputs, specification_directory
        )
    )

    output_filepath: Path = resolve_filepath(
        composite_catalog_inputs.output_filepath, specification_directory
    )
    composite_catalog.to_netcdf(output_filepath)
    print(f"Saved {output_filepath}.")


if __name__ == "__main__":
    main()
