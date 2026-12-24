import argparse
import io
import re
import tarfile
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import h5py
import numpy as np
import pandas as pd
import xarray as xr
from jax import Array
from jaxtyping import Bool, Complex, Float, Int, Shaped

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.forward_model.spectrum.bin_jax import make_bins
from potluck.forward_model.spectrum.convolve_jax import (
    convert_resolving_power_to_FWHM_in_model_pixels,
    convolve_with_constant_FWHM_FFT,
    make_convolution_kernel,
)
from potluck.inference.grid_fitting.grid_fit_specification import (
    GridPreparationSpecification,
    load_grid_preparation_specification,
)

STEFAN_BOLTZMANN_CONSTANT_IN_SI: Final[float] = 5.670374419e-8  # [W m^-2 K^-4]

WATTS_PER_SQUARE_METER_PER_CM_TO_CGS: Final[float] = 1e3
WATTS_PER_SQUARE_METER_PER_METER_TO_CGS: Final[float] = 1e1

EXOREM_FILENAME_PATTERN: Final[re.Pattern] = re.compile(
    r"spect_(?P<teff>[0-9.]+)K_logg(?P<logg>[0-9.]+)_met(?P<metallicity>[0-9.]+)"
    r"_CO(?P<c_to_o>[0-9.]+)_fsed(?P<fsed>[0-9.]+)\.h5$"
)
DIAMONDBACK_FILENAME_PATTERN: Final[re.Pattern] = re.compile(
    r"t(?P<teff>[0-9]+)g(?P<gravity>[0-9]+)f(?P<fsed>[0-9]+)_m(?P<metallicity>[-+0-9.]+)"
    r"_co[0-9.]+\.spec$"
)

GRID_AXIS_NAMES_BY_KIND: Final[dict[str, list[str]]] = {
    "exorem_medium_resolution_fsed": [
        "effective_temperature_in_K",
        "log10_planet_gravity",
        "log10_metallicity",
        "C_to_O_ratio",
        "fsed",
    ],
    "exorem_low_resolution_fsed": [
        "effective_temperature_in_K",
        "log10_planet_gravity",
        "log10_metallicity",
        "C_to_O_ratio",
        "fsed",
    ],
    "sonora_diamondback": [
        "effective_temperature_in_K",
        "log10_planet_gravity",
        "log10_metallicity",
        "fsed",
    ],
}


@dataclass(frozen=True)
class ModelSpectrum:
    grid_parameters: tuple[float, ...]
    wavelengths_in_microns: Float[np.ndarray, " native_wavelength"]
    surface_fluxes_in_cgs: Float[np.ndarray, " native_wavelength"]
    effective_temperature_in_K: float


@dataclass(frozen=True)
class BinningTarget:
    name: str
    point_coordinate_name: str
    point_coordinate_values: Shaped[np.ndarray, " bin"]
    lower_bin_edges_in_microns: Float[np.ndarray, " bin"]
    upper_bin_edges_in_microns: Float[np.ndarray, " bin"]
    extra_coordinates: dict[str, Shaped[np.ndarray, " bin"]]


def round_to_nearest_half(value: float) -> float:
    rounded_value: float = np.round(2.0 * value) / 2.0

    return rounded_value


def generate_exorem_model_spectra(
    grid_source_directory: Path,
    minimum_effective_temperature_in_K: float,
    maximum_effective_temperature_in_K: float,
) -> Iterator[ModelSpectrum]:
    with h5py.File(grid_source_directory / "wavenumber.h5", "r") as wavenumber_file:
        wavenumbers_in_inverse_cm: Float[np.ndarray, " native_wavelength"] = (
            wavenumber_file["wavenumber"][:]
        )

    wavelength_order: Int[np.ndarray, " native_wavelength"] = np.argsort(
        1.0 / wavenumbers_in_inverse_cm
    )
    wavelengths_in_microns: Float[np.ndarray, " native_wavelength"] = (
        1e4 / wavenumbers_in_inverse_cm
    )[wavelength_order]

    for archive_filepath in sorted(grid_source_directory.glob("*.tar.gz")):
        print(f"Reading {archive_filepath.name}", flush=True)

        with tarfile.open(archive_filepath, "r|gz") as archive:
            for archive_member in archive:
                filename_match: re.Match | None = EXOREM_FILENAME_PATTERN.search(
                    archive_member.name
                )
                if filename_match is None:
                    continue

                effective_temperature_in_K: float = float(filename_match["teff"])
                if not (
                    minimum_effective_temperature_in_K
                    <= effective_temperature_in_K
                    <= maximum_effective_temperature_in_K
                ):
                    continue

                spectrum_bytes: bytes = archive.extractfile(archive_member).read()
                with h5py.File(io.BytesIO(spectrum_bytes), "r") as spectrum_file:
                    fluxes_per_wavenumber_in_SI: Float[
                        np.ndarray, " native_wavelength"
                    ] = spectrum_file["flux"][:]

                surface_fluxes_in_cgs: Float[np.ndarray, " native_wavelength"] = (
                    fluxes_per_wavenumber_in_SI
                    * wavenumbers_in_inverse_cm**2
                    * WATTS_PER_SQUARE_METER_PER_CM_TO_CGS
                )[wavelength_order]

                grid_parameters: tuple[float, ...] = (
                    effective_temperature_in_K,
                    float(filename_match["logg"]),
                    round_to_nearest_half(
                        np.log10(float(filename_match["metallicity"]))
                    ),
                    float(filename_match["c_to_o"]),
                    float(filename_match["fsed"]),
                )

                yield ModelSpectrum(
                    grid_parameters,
                    wavelengths_in_microns,
                    surface_fluxes_in_cgs,
                    effective_temperature_in_K,
                )


def generate_exorem_low_resolution_model_spectra(
    grid_datatree_filepath: Path,
    minimum_effective_temperature_in_K: float,
    maximum_effective_temperature_in_K: float,
) -> Iterator[ModelSpectrum]:
    exorem_grid: DatasetWithDimensions["teff logg metallicity co fsed wavelength"] = (
        xr.open_datatree(grid_datatree_filepath)["cloudy_fsed"].ds
    )

    wavelength_order: Int[np.ndarray, " native_wavelength"] = np.argsort(
        exorem_grid.wavelength.to_numpy()
    )
    wavelengths_in_microns: Float[np.ndarray, " native_wavelength"] = (
        exorem_grid.wavelength.to_numpy()[wavelength_order]
    )
    fluxes_by_model: DataArrayWithDimensions[
        "teff logg metallicity co fsed wavelength"
    ] = exorem_grid.flux.transpose(
        "teff", "logg", "metallicity", "co", "fsed", "wavelength"
    ).load()

    for effective_temperature_in_K in exorem_grid.teff.to_numpy():
        if not (
            minimum_effective_temperature_in_K
            <= effective_temperature_in_K
            <= maximum_effective_temperature_in_K
        ):
            continue

        for log10_gravity_in_cgs in exorem_grid.logg.to_numpy():
            for metallicity in exorem_grid.metallicity.to_numpy():
                for C_to_O_ratio in exorem_grid.co.to_numpy():
                    for fsed in exorem_grid.fsed.to_numpy():
                        surface_fluxes_in_cgs: Float[
                            np.ndarray, " native_wavelength"
                        ] = fluxes_by_model.sel(
                            teff=effective_temperature_in_K,
                            logg=log10_gravity_in_cgs,
                            metallicity=metallicity,
                            co=C_to_O_ratio,
                            fsed=fsed,
                        ).to_numpy()[wavelength_order]
                        if not np.all(np.isfinite(surface_fluxes_in_cgs)):
                            continue

                        yield ModelSpectrum(
                            (
                                float(effective_temperature_in_K),
                                float(log10_gravity_in_cgs),
                                round_to_nearest_half(np.log10(metallicity)),
                                float(C_to_O_ratio),
                                float(fsed),
                            ),
                            wavelengths_in_microns,
                            surface_fluxes_in_cgs,
                            float(effective_temperature_in_K),
                        )


def generate_diamondback_model_spectra(
    grid_source_directory: Path,
    minimum_effective_temperature_in_K: float,
    maximum_effective_temperature_in_K: float,
) -> Iterator[ModelSpectrum]:
    for spectrum_filepath in sorted(grid_source_directory.glob("t*.spec")):
        filename_match: re.Match | None = DIAMONDBACK_FILENAME_PATTERN.search(
            spectrum_filepath.name
        )
        if filename_match is None:
            continue

        effective_temperature_in_K: float = float(filename_match["teff"])
        if not (
            minimum_effective_temperature_in_K
            <= effective_temperature_in_K
            <= maximum_effective_temperature_in_K
        ):
            continue

        spectrum_table: pd.DataFrame = pd.read_csv(
            spectrum_filepath, sep=r"\s+", skiprows=3, header=None, usecols=[0, 1]
        )
        native_wavelengths_in_microns: Float[np.ndarray, " native_wavelength"] = (
            spectrum_table[0].to_numpy()
        )
        native_fluxes_in_SI: Float[np.ndarray, " native_wavelength"] = spectrum_table[
            1
        ].to_numpy()

        wavelength_order: Int[np.ndarray, " native_wavelength"] = np.argsort(
            native_wavelengths_in_microns
        )

        log10_gravity_in_cgs: float = round_to_nearest_half(
            np.log10(100.0 * float(filename_match["gravity"]))
        )

        grid_parameters: tuple[float, ...] = (
            effective_temperature_in_K,
            log10_gravity_in_cgs,
            float(filename_match["metallicity"]),
            float(filename_match["fsed"]),
        )

        yield ModelSpectrum(
            grid_parameters,
            native_wavelengths_in_microns[wavelength_order],
            native_fluxes_in_SI[wavelength_order]
            * WATTS_PER_SQUARE_METER_PER_METER_TO_CGS,
            effective_temperature_in_K,
        )


def calculate_bin_averaged_fluxes(
    wavelengths_in_microns: Float[np.ndarray, " wavelength"],
    fluxes: Float[np.ndarray, " wavelength"],
    lower_bin_edges_in_microns: Float[np.ndarray, " bin"],
    upper_bin_edges_in_microns: Float[np.ndarray, " bin"],
) -> Float[np.ndarray, " bin"]:
    cumulative_integral: Float[np.ndarray, " wavelength"] = np.concatenate(
        (
            [0.0],
            np.cumsum(
                0.5 * (fluxes[1:] + fluxes[:-1]) * np.diff(wavelengths_in_microns)
            ),
        )
    )

    bin_averaged_fluxes: Float[np.ndarray, " bin"] = (
        np.interp(
            upper_bin_edges_in_microns, wavelengths_in_microns, cumulative_integral
        )
        - np.interp(
            lower_bin_edges_in_microns, wavelengths_in_microns, cumulative_integral
        )
    ) / (upper_bin_edges_in_microns - lower_bin_edges_in_microns)

    return bin_averaged_fluxes


def calculate_bolometric_flux_ratio(model_spectrum: ModelSpectrum) -> float:
    bolometric_flux_in_SI: float = (
        np.trapezoid(
            model_spectrum.surface_fluxes_in_cgs,
            model_spectrum.wavelengths_in_microns * 1e-4,
        )
        / WATTS_PER_SQUARE_METER_PER_CM_TO_CGS
    )

    bolometric_flux_ratio: float = bolometric_flux_in_SI / (
        STEFAN_BOLTZMANN_CONSTANT_IN_SI * model_spectrum.effective_temperature_in_K**4
    )

    return bolometric_flux_ratio


def build_bin_edges_by_spectral_group(
    wavelengths_in_microns: Float[np.ndarray, " data_point"],
    spectral_groups: Shaped[np.ndarray, " data_point"],
) -> tuple[Float[np.ndarray, " data_point"], Float[np.ndarray, " data_point"]]:
    lower_bin_edges_in_microns: Float[np.ndarray, " data_point"] = np.zeros_like(
        wavelengths_in_microns
    )
    upper_bin_edges_in_microns: Float[np.ndarray, " data_point"] = np.zeros_like(
        wavelengths_in_microns
    )

    for spectral_group in np.unique(spectral_groups):
        in_spectral_group: Bool[np.ndarray, " data_point"] = (
            spectral_groups == spectral_group
        )

        bin_edges_in_microns, _ = make_bins(wavelengths_in_microns[in_spectral_group])

        lower_bin_edges_in_microns[in_spectral_group] = bin_edges_in_microns[:-1]
        upper_bin_edges_in_microns[in_spectral_group] = bin_edges_in_microns[1:]

    return lower_bin_edges_in_microns, upper_bin_edges_in_microns


def build_binning_targets(
    grid_preparation_specification: GridPreparationSpecification,
) -> list[BinningTarget]:
    binning_targets: list[BinningTarget] = []

    for (
        data_name,
        data_filepath,
    ) in grid_preparation_specification.data_filepaths.items():
        data: DatasetWithDimensions[" wavelength"] = xr.open_dataset(
            data_filepath
        ).load()

        resolving_power_of_data: float = float(
            data.attrs.get("resolving_power", np.nan)
        )
        if (
            np.isfinite(resolving_power_of_data)
            and resolving_power_of_data
            != grid_preparation_specification.data_resolving_power
        ):
            raise ValueError(
                f"{data_filepath} was prepared at R = {resolving_power_of_data}, not "
                f"the R = {grid_preparation_specification.data_resolving_power} of "
                "the line-spread function."
            )

        data_wavelengths_in_microns: Float[np.ndarray, " data_point"] = (
            data.wavelength.to_numpy()
        )
        data_spectral_groups: Shaped[np.ndarray, " data_point"] = (
            data.spectral_group.to_numpy().astype(str)
        )

        lower_bin_edges_in_microns, upper_bin_edges_in_microns = (
            build_bin_edges_by_spectral_group(
                data_wavelengths_in_microns, data_spectral_groups
            )
        )

        binning_targets.append(
            BinningTarget(
                name=data_name,
                point_coordinate_name=f"{data_name}_wavelength",
                point_coordinate_values=data_wavelengths_in_microns,
                lower_bin_edges_in_microns=lower_bin_edges_in_microns,
                upper_bin_edges_in_microns=upper_bin_edges_in_microns,
                extra_coordinates={f"{data_name}_spectral_group": data_spectral_groups},
            )
        )

    if grid_preparation_specification.photometric_bands:
        photometric_bands = grid_preparation_specification.photometric_bands

        binning_targets.append(
            BinningTarget(
                name="photometry",
                point_coordinate_name="photometric_band",
                point_coordinate_values=np.array(
                    [photometric_band.name for photometric_band in photometric_bands]
                ),
                lower_bin_edges_in_microns=np.array(
                    [
                        photometric_band.lower_wavelength_in_microns
                        for photometric_band in photometric_bands
                    ]
                ),
                upper_bin_edges_in_microns=np.array(
                    [
                        photometric_band.upper_wavelength_in_microns
                        for photometric_band in photometric_bands
                    ]
                ),
                extra_coordinates={},
            )
        )

    display_wavelengths_in_microns: Float[np.ndarray, " display_wavelength"] = np.exp(
        np.arange(
            np.log(
                grid_preparation_specification.display_minimum_wavelength_in_microns
            ),
            np.log(
                grid_preparation_specification.display_maximum_wavelength_in_microns
            ),
            1.0 / grid_preparation_specification.display_sampling_resolving_power,
        )
    )
    display_bin_edges_in_microns, _ = make_bins(display_wavelengths_in_microns)

    binning_targets.append(
        BinningTarget(
            name="display",
            point_coordinate_name="display_wavelength",
            point_coordinate_values=display_wavelengths_in_microns,
            lower_bin_edges_in_microns=display_bin_edges_in_microns[:-1],
            upper_bin_edges_in_microns=display_bin_edges_in_microns[1:],
            extra_coordinates={},
        )
    )

    return binning_targets


def calculate_binned_fluxes_for_targets(
    model_spectrum: ModelSpectrum,
    model_wavelengths_in_microns: Float[np.ndarray, " wavelength"],
    model_bin_edges_in_microns: Float[np.ndarray, " wavelength+1"],
    convolution_kernel_fft: Complex[Array, " wavelength"],
    binning_targets: list[BinningTarget],
) -> list[Float[np.ndarray, " bin"]]:
    fluxes_on_model_grid: Float[np.ndarray, " wavelength"] = (
        calculate_bin_averaged_fluxes(
            model_spectrum.wavelengths_in_microns,
            model_spectrum.surface_fluxes_in_cgs,
            model_bin_edges_in_microns[:-1],
            model_bin_edges_in_microns[1:],
        )
    )

    convolved_fluxes: Float[np.ndarray, " wavelength"] = np.asarray(
        convolve_with_constant_FWHM_FFT(fluxes_on_model_grid, convolution_kernel_fft)
    )

    binned_fluxes_by_target: list[Float[np.ndarray, " bin"]] = [
        calculate_bin_averaged_fluxes(
            model_wavelengths_in_microns,
            convolved_fluxes,
            binning_target.lower_bin_edges_in_microns,
            binning_target.upper_bin_edges_in_microns,
        )
        for binning_target in binning_targets
    ]

    return binned_fluxes_by_target


def compile_binned_grid_dataset(
    binned_fluxes_by_grid_parameters: dict[
        tuple[float, ...], list[Float[np.ndarray, " bin"]]
    ],
    bolometric_flux_ratios_by_grid_parameters: dict[tuple[float, ...], float],
    grid_axis_names: list[str],
    binning_targets: list[BinningTarget],
    grid_preparation_specification: GridPreparationSpecification,
) -> xr.Dataset:
    grid_parameter_tuples: list[tuple[float, ...]] = list(
        binned_fluxes_by_grid_parameters
    )
    grid_axis_values: list[Float[np.ndarray, " grid_axis_value"]] = [
        np.unique(
            [grid_parameters[axis_index] for grid_parameters in grid_parameter_tuples]
        )
        for axis_index in range(len(grid_axis_names))
    ]
    grid_shape: tuple[int, ...] = tuple(
        len(axis_values) for axis_values in grid_axis_values
    )

    grid_indices_by_parameters: dict[tuple[float, ...], tuple[int, ...]] = {
        grid_parameters: tuple(
            int(
                np.searchsorted(
                    grid_axis_values[axis_index], grid_parameters[axis_index]
                )
            )
            for axis_index in range(len(grid_axis_names))
        )
        for grid_parameters in grid_parameter_tuples
    }

    data_variables: dict[
        str, tuple[list[str], Float[np.ndarray, "*shape"], dict[str, str]]
    ] = {}
    for target_index, binning_target in enumerate(binning_targets):
        binned_fluxes: Float[np.ndarray, "*grid_axis bin"] = np.full(
            grid_shape + (len(binning_target.point_coordinate_values),),
            np.nan,
            dtype=np.float32,
        )
        for grid_parameters, grid_indices in grid_indices_by_parameters.items():
            binned_fluxes[grid_indices] = binned_fluxes_by_grid_parameters[
                grid_parameters
            ][target_index]

        data_variables[f"binned_surface_flux_{binning_target.name}"] = (
            grid_axis_names + [binning_target.point_coordinate_name],
            binned_fluxes,
            {"units": "erg s^-1 cm^-2 cm^-1", "description": "surface flux"},
        )

    bolometric_flux_ratios: Float[np.ndarray, "*grid_axis"] = np.full(
        grid_shape, np.nan
    )
    for grid_parameters, grid_indices in grid_indices_by_parameters.items():
        bolometric_flux_ratios[grid_indices] = (
            bolometric_flux_ratios_by_grid_parameters[grid_parameters]
        )
    data_variables["bolometric_flux_ratio"] = (
        grid_axis_names,
        bolometric_flux_ratios,
        {
            "description": "integrated surface flux over the model's range / sigma Teff^4"
        },
    )

    coordinates: dict[
        str,
        tuple[str, Shaped[np.ndarray, " bin"]] | Float[np.ndarray, " grid_axis_value"],
    ] = {
        axis_name: axis_values
        for axis_name, axis_values in zip(grid_axis_names, grid_axis_values)
    }
    for binning_target in binning_targets:
        coordinates[binning_target.point_coordinate_name] = (
            binning_target.point_coordinate_name,
            binning_target.point_coordinate_values,
        )
        coordinates[f"{binning_target.name}_lower_bin_edge_in_microns"] = (
            binning_target.point_coordinate_name,
            binning_target.lower_bin_edges_in_microns,
        )
        coordinates[f"{binning_target.name}_upper_bin_edge_in_microns"] = (
            binning_target.point_coordinate_name,
            binning_target.upper_bin_edges_in_microns,
        )
        for (
            coordinate_name,
            coordinate_values,
        ) in binning_target.extra_coordinates.items():
            coordinates[coordinate_name] = (
                binning_target.point_coordinate_name,
                coordinate_values,
            )

    binned_grid: xr.Dataset = xr.Dataset(
        data_variables,
        coords=coordinates,
        attrs={
            "grid_kind": grid_preparation_specification.grid_kind,
            "grid_source_directory": grid_preparation_specification.grid_source_directory,
            "data_names": list(grid_preparation_specification.data_filepaths),
            "data_filepaths": list(
                grid_preparation_specification.data_filepaths.values()
            ),
            "data_resolving_power": grid_preparation_specification.data_resolving_power,
            "model_sampling_resolving_power": (
                grid_preparation_specification.model_sampling_resolving_power
            ),
            "number_of_models": len(grid_parameter_tuples),
            "number_of_grid_points": int(np.prod(grid_shape)),
            "created": time.strftime("%Y-%m-%d"),
        },
    )

    return binned_grid


def prepare_binned_model_grid(
    grid_preparation_specification: GridPreparationSpecification,
) -> xr.Dataset:
    grid_kind: str = grid_preparation_specification.grid_kind
    if grid_kind not in GRID_AXIS_NAMES_BY_KIND:
        raise ValueError(
            f"grid_kind must be one of {list(GRID_AXIS_NAMES_BY_KIND)}, not {grid_kind}."
        )

    model_wavelengths_in_microns: Float[np.ndarray, " wavelength"] = np.exp(
        np.arange(
            np.log(grid_preparation_specification.model_minimum_wavelength_in_microns),
            np.log(grid_preparation_specification.model_maximum_wavelength_in_microns),
            1.0 / grid_preparation_specification.model_sampling_resolving_power,
        )
    )
    model_bin_edges_in_microns, _ = make_bins(model_wavelengths_in_microns)

    convolution_kernel_fft: Complex[Array, " wavelength"] = make_convolution_kernel(
        model_wavelengths_in_microns,
        FWHM=convert_resolving_power_to_FWHM_in_model_pixels(
            model_wavelengths_in_microns,
            grid_preparation_specification.data_resolving_power,
        ),
    )

    binning_targets: list[BinningTarget] = build_binning_targets(
        grid_preparation_specification
    )

    model_spectrum_generators_by_kind: dict[
        str, Callable[[Path, float, float], Iterator[ModelSpectrum]]
    ] = {
        "exorem_medium_resolution_fsed": generate_exorem_model_spectra,
        "exorem_low_resolution_fsed": generate_exorem_low_resolution_model_spectra,
        "sonora_diamondback": generate_diamondback_model_spectra,
    }
    model_spectrum_generator: Iterator[ModelSpectrum] = (
        model_spectrum_generators_by_kind[grid_kind]
    )(
        Path(grid_preparation_specification.grid_source_directory),
        grid_preparation_specification.minimum_effective_temperature_in_K,
        grid_preparation_specification.maximum_effective_temperature_in_K,
    )

    binned_fluxes_by_grid_parameters: dict[
        tuple[float, ...], list[Float[np.ndarray, " bin"]]
    ] = {}
    bolometric_flux_ratios_by_grid_parameters: dict[tuple[float, ...], float] = {}

    start_time: float = time.time()
    for model_spectrum in model_spectrum_generator:
        binned_fluxes_by_grid_parameters[model_spectrum.grid_parameters] = (
            calculate_binned_fluxes_for_targets(
                model_spectrum,
                model_wavelengths_in_microns,
                model_bin_edges_in_microns,
                convolution_kernel_fft,
                binning_targets,
            )
        )
        bolometric_flux_ratios_by_grid_parameters[model_spectrum.grid_parameters] = (
            calculate_bolometric_flux_ratio(model_spectrum)
        )

        number_of_models_read: int = len(binned_fluxes_by_grid_parameters)
        if number_of_models_read % 1000 == 0:
            print(
                f"  {number_of_models_read} models, {time.time() - start_time:.0f} s",
                flush=True,
            )

    if not binned_fluxes_by_grid_parameters:
        raise ValueError(
            "No model spectra were found in "
            f"{grid_preparation_specification.grid_source_directory} in the "
            "requested effective temperature range."
        )

    binned_grid: xr.Dataset = compile_binned_grid_dataset(
        binned_fluxes_by_grid_parameters,
        bolometric_flux_ratios_by_grid_parameters,
        GRID_AXIS_NAMES_BY_KIND[grid_kind],
        binning_targets,
        grid_preparation_specification,
    )

    return binned_grid


if __name__ == "__main__":
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Degrade a model grid onto the data and photometric bands."
    )
    argument_parser.add_argument("specification_filepath", type=Path)
    arguments: argparse.Namespace = argument_parser.parse_args()

    grid_preparation_specification: GridPreparationSpecification = (
        load_grid_preparation_specification(arguments.specification_filepath)
    )

    binned_grid: xr.Dataset = prepare_binned_model_grid(grid_preparation_specification)

    missing_fraction: float = 1.0 - (
        binned_grid.attrs["number_of_models"]
        / binned_grid.attrs["number_of_grid_points"]
    )
    print(
        f"{binned_grid.attrs['number_of_models']} models on a grid of "
        f"{binned_grid.attrs['number_of_grid_points']} points "
        f"({100 * missing_fraction:.1f}% missing)"
    )
    print(
        "Bolometric flux / sigma Teff^4: median "
        f"{float(binned_grid.bolometric_flux_ratio.median()):.3f}, range "
        f"{float(binned_grid.bolometric_flux_ratio.min()):.3f}-"
        f"{float(binned_grid.bolometric_flux_ratio.max()):.3f}"
    )

    binned_grid.to_netcdf(grid_preparation_specification.output_filepath)
    print(f"Wrote {grid_preparation_specification.output_filepath}")
