import argparse
import csv
from pathlib import Path
from typing import Final

import msgspec
import numpy as np
import xarray as xr
from jaxtyping import Float

from potluck.common.xarray_functional_wrappers import convert_units
from potluck.forward_model.spectrum.bin import check_for_line_spread_functions
from potluck.inference.retrieval.case_reference_model import (
    ModelInputs,
    evaluate_emission_spectrum,
    load_model_inputs,
)
from potluck.inference.retrieval.case_specification import (
    CASE_SPECIFICATION_FILENAME,
    CaseSpecification,
    load_case_specification,
)

# Makes synthetic data sets from a forward model: the model, put through each point's
# line-spread function and bin, plus Gaussian noise. The points come either from a data
# file that carries line-spread functions and bins (its quoted uncertainties set the
# noise), or from spectral groups laid out at a resolving power and sampling (a signal-
# to-noise per point sets the noise). The model is the raw emission spectrum, with no
# flux calibration, as the truth of a self-retrieval should be. Each seed gives one
# file in potluck's data layout, which can replace the data file of a case, with the
# noise-free model kept as noiseless_emission_flux; POSEIDON input files can be written
# alongside. The gas opacity catalog must hold full resolution across every point's
# line-spread window.
#   python -m potluck.diagnostics.generate_synthetic_data SPECIFICATION.toml

FLUX_UNITS: Final[str] = "erg s^-1 cm^-2 cm^-1"
POSEIDON_CSV_COLUMN_NAMES: Final[list[str]] = [
    "wl_microns",
    "fl_ergscm3",
    "err_ergscm3",
]


class CaseModelInputs(msgspec.Struct, kw_only=True):
    case_directory: str
    model_inputs_filepath: str
    gas_opacity_catalog_filename: str | None = None


class ResolvingPowerSpectralGroupInputs(msgspec.Struct, kw_only=True):
    spectral_group: str
    instrument: str
    lower_wavelength_in_microns: float
    upper_wavelength_in_microns: float
    line_spread_resolving_power: float
    samples_per_resolution_element: float
    signal_to_noise_per_point: float


class ObservationInputs(msgspec.Struct, kw_only=True):
    data_filepath: str | None = None
    spectral_groups: list[ResolvingPowerSpectralGroupInputs] = msgspec.field(
        default_factory=list
    )


class GaussianNoiseInputs(msgspec.Struct, kw_only=True):
    seeds: list[int]


class SyntheticDataOutputInputs(msgspec.Struct, kw_only=True):
    directory: str
    label: str
    write_POSEIDON_CSVs: bool = False


class SyntheticDataSpecification(msgspec.Struct, kw_only=True):
    model: CaseModelInputs
    observation: ObservationInputs
    noise: GaussianNoiseInputs
    output: SyntheticDataOutputInputs


# TODO: docstring (no description yet).
def load_synthetic_data_specification(
    specification_filepath: Path,
) -> SyntheticDataSpecification:
    specification: SyntheticDataSpecification = msgspec.toml.decode(
        specification_filepath.read_bytes(), type=SyntheticDataSpecification
    )

    if (specification.observation.data_filepath is None) == (
        len(specification.observation.spectral_groups) == 0
    ):
        raise ValueError(
            "The observation needs either a data_filepath or spectral_groups, not both."
        )

    return specification


# TODO: docstring (no description yet).
def resolve_specification_path(path: str, specification_directory: Path) -> Path:
    resolved_path: Path = (specification_directory / Path(path).expanduser()).resolve()

    return resolved_path


# TODO: docstring (no description yet).
def build_data_dataset(
    wavelengths_in_microns: Float[np.ndarray, " wavelength"],
    fluxes: Float[np.ndarray, " wavelength"],
    flux_uncertainties: Float[np.ndarray, " wavelength"],
    lower_bin_edges_in_microns: Float[np.ndarray, " wavelength"],
    upper_bin_edges_in_microns: Float[np.ndarray, " wavelength"],
    line_spread_resolving_powers: Float[np.ndarray, " wavelength"],
    spectral_groups: np.ndarray,
    instruments: np.ndarray,
) -> xr.Dataset:
    data: xr.Dataset = xr.Dataset(
        data_vars={
            "emission_flux": ("wavelength", fluxes, {"units": FLUX_UNITS}),
            "emission_flux_uncertainty": (
                "wavelength",
                flux_uncertainties,
                {"units": FLUX_UNITS},
            ),
            "lower_bin_edge_wavelength": (
                "wavelength",
                lower_bin_edges_in_microns,
                {"units": "micron"},
            ),
            "upper_bin_edge_wavelength": (
                "wavelength",
                upper_bin_edges_in_microns,
                {"units": "micron"},
            ),
            "line_spread_resolving_power": (
                "wavelength",
                line_spread_resolving_powers,
                {
                    "description": (
                        "resolving power (wavelength / FWHM) of the instrument's "
                        "Gaussian line-spread function at this point"
                    )
                },
            ),
        },
        coords={
            "wavelength": ("wavelength", wavelengths_in_microns, {"units": "micron"}),
            "spectral_group": ("wavelength", spectral_groups),
            "instrument": ("wavelength", instruments),
        },
    )

    return data


# TODO: docstring (no description yet).
def calculate_bin_edges_at_resolving_power(
    lower_wavelength_in_microns: float,
    upper_wavelength_in_microns: float,
    resolving_power: float,
    samples_per_resolution_element: float,
) -> Float[np.ndarray, " edge"]:
    # Bins of constant width relative to wavelength, lambda / (R * samples per element),
    # so the sampling is the same everywhere in the group.
    bin_width_ratio: float = 1.0 + 1.0 / (
        resolving_power * samples_per_resolution_element
    )
    number_of_bins: int = int(
        np.floor(
            np.log(upper_wavelength_in_microns / lower_wavelength_in_microns)
            / np.log(bin_width_ratio)
        )
    )
    bin_edges_in_microns: Float[np.ndarray, " edge"] = (
        lower_wavelength_in_microns * bin_width_ratio ** np.arange(number_of_bins + 1)
    )

    return bin_edges_in_microns


# TODO: docstring (no description yet).
def build_observation_grid_from_spectral_groups(
    spectral_group_inputs: list[ResolvingPowerSpectralGroupInputs],
) -> xr.Dataset:
    spectral_group_grids: list[xr.Dataset] = []

    for group_inputs in spectral_group_inputs:
        bin_edges_in_microns: Float[np.ndarray, " edge"] = (
            calculate_bin_edges_at_resolving_power(
                group_inputs.lower_wavelength_in_microns,
                group_inputs.upper_wavelength_in_microns,
                group_inputs.line_spread_resolving_power,
                group_inputs.samples_per_resolution_element,
            )
        )
        lower_bin_edges_in_microns: Float[np.ndarray, " wavelength"] = (
            bin_edges_in_microns[:-1]
        )
        upper_bin_edges_in_microns: Float[np.ndarray, " wavelength"] = (
            bin_edges_in_microns[1:]
        )
        number_of_points: int = len(lower_bin_edges_in_microns)

        # The fluxes and uncertainties are set once the model is evaluated.
        spectral_group_grids.append(
            build_data_dataset(
                wavelengths_in_microns=0.5
                * (lower_bin_edges_in_microns + upper_bin_edges_in_microns),
                fluxes=np.zeros(number_of_points),
                flux_uncertainties=np.ones(number_of_points),
                lower_bin_edges_in_microns=lower_bin_edges_in_microns,
                upper_bin_edges_in_microns=upper_bin_edges_in_microns,
                line_spread_resolving_powers=np.full(
                    number_of_points, group_inputs.line_spread_resolving_power
                ),
                spectral_groups=np.array(
                    [group_inputs.spectral_group] * number_of_points
                ),
                instruments=np.array([group_inputs.instrument] * number_of_points),
            )
        )

    observation_grid: xr.Dataset = xr.concat(spectral_group_grids, dim="wavelength")

    return observation_grid


# TODO: docstring (no description yet).
def evaluate_model_on_observation_grid(
    model_inputs: CaseModelInputs,
    observation_grid_filepath: Path,
    specification_directory: Path,
) -> Float[np.ndarray, " wavelength"]:
    case_directory: Path = resolve_specification_path(
        model_inputs.case_directory, specification_directory
    )
    original_case_specification: CaseSpecification = load_case_specification(
        case_directory / CASE_SPECIFICATION_FILENAME
    )
    case_specification: CaseSpecification = msgspec.structs.replace(
        original_case_specification,
        data=msgspec.structs.replace(
            original_case_specification.data,
            data_filename=observation_grid_filepath.name,
            gas_opacity_catalog_filename=(
                model_inputs.gas_opacity_catalog_filename
                or original_case_specification.data.gas_opacity_catalog_filename
            ),
            resolving_power=None,
        ),
    )

    forward_model_inputs: ModelInputs = load_model_inputs(
        resolve_specification_path(
            model_inputs.model_inputs_filepath, specification_directory
        )
    )
    forward_model_inputs.reference_data["reference_wavelength_filename"] = str(
        observation_grid_filepath
    )

    emission_model: xr.DataArray = convert_units(
        evaluate_emission_spectrum(
            forward_model_inputs, case_directory, case_specification
        ),
        {"wavelength": "micron"},
    )
    model_fluxes: Float[np.ndarray, " wavelength"] = emission_model.values

    return model_fluxes


# TODO: docstring (no description yet).
def add_gaussian_noise(
    model_fluxes: Float[np.ndarray, " wavelength"],
    flux_uncertainties: Float[np.ndarray, " wavelength"],
    seed: int,
) -> Float[np.ndarray, " wavelength"]:
    noise: Float[np.ndarray, " wavelength"] = np.random.default_rng(seed).normal(
        0.0, flux_uncertainties
    )
    noisy_fluxes: Float[np.ndarray, " wavelength"] = model_fluxes + noise

    return noisy_fluxes


# TODO: docstring (no description yet).
def write_POSEIDON_CSV(
    CSV_filepath: Path,
    wavelengths_in_microns: Float[np.ndarray, " wavelength"],
    fluxes_in_cgs: Float[np.ndarray, " wavelength"],
    flux_uncertainties_in_cgs: Float[np.ndarray, " wavelength"],
) -> None:
    with open(CSV_filepath, "w", newline="") as CSV_file:
        writer = csv.writer(CSV_file)
        writer.writerow(POSEIDON_CSV_COLUMN_NAMES)
        writer.writerows(
            [f"{wavelength:.8e}", f"{flux:.8e}", f"{flux_uncertainty:.8e}"]
            for wavelength, flux, flux_uncertainty in zip(
                wavelengths_in_microns, fluxes_in_cgs, flux_uncertainties_in_cgs
            )
        )


# TODO: docstring (no description yet).
def write_synthetic_data_POSEIDON_CSVs(
    synthetic_data: xr.Dataset, CSV_directory: Path, CSV_label: str
) -> None:
    CSV_directory.mkdir(parents=True, exist_ok=True)

    spectral_groups: list[str] = list(
        dict.fromkeys(synthetic_data.spectral_group.values.astype(str))
    )
    selections: list[tuple[str, xr.Dataset]] = [(CSV_label, synthetic_data)] + [
        (
            f"{CSV_label}_{spectral_group}",
            synthetic_data.where(
                synthetic_data.spectral_group == spectral_group, drop=True
            ),
        )
        for spectral_group in spectral_groups
    ]

    for file_label, selection in selections:
        wavelengths_in_microns: Float[np.ndarray, " wavelength"] = (
            selection.wavelength.values
        )
        write_POSEIDON_CSV(
            CSV_directory / f"{file_label}_data.csv",
            wavelengths_in_microns,
            selection.emission_flux.values,
            selection.emission_flux_uncertainty.values,
        )
        write_POSEIDON_CSV(
            CSV_directory / f"{file_label}_model.csv",
            wavelengths_in_microns,
            selection.noiseless_emission_flux.values,
            np.zeros_like(wavelengths_in_microns),
        )


# TODO: docstring (no description yet).
def generate_synthetic_data(
    specification: SyntheticDataSpecification, specification_directory: Path
) -> list[Path]:
    output_directory: Path = resolve_specification_path(
        specification.output.directory, specification_directory
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    if specification.observation.data_filepath is not None:
        observation_grid_filepath: Path = resolve_specification_path(
            specification.observation.data_filepath, specification_directory
        )
        observation_grid: xr.Dataset = xr.load_dataset(observation_grid_filepath)
        if not check_for_line_spread_functions(observation_grid):
            raise ValueError(
                f"{observation_grid_filepath.name} has no line-spread functions and "
                "bins for its points."
            )
    else:
        observation_grid: xr.Dataset = build_observation_grid_from_spectral_groups(
            specification.observation.spectral_groups
        )
        observation_grid_filepath: Path = (
            output_directory / f"{specification.output.label}_observation_grid.nc"
        )
        observation_grid.to_netcdf(observation_grid_filepath)

    model_fluxes: Float[np.ndarray, " wavelength"] = evaluate_model_on_observation_grid(
        specification.model, observation_grid_filepath, specification_directory
    )

    if specification.observation.data_filepath is not None:
        flux_uncertainties: Float[np.ndarray, " wavelength"] = (
            observation_grid.emission_flux_uncertainty.values
        )
        noise_description: str = (
            f"the quoted uncertainties of {observation_grid_filepath.name}"
        )
    else:
        signal_to_noise_by_spectral_group: dict[str, float] = {
            group_inputs.spectral_group: group_inputs.signal_to_noise_per_point
            for group_inputs in specification.observation.spectral_groups
        }
        signals_to_noise: Float[np.ndarray, " wavelength"] = np.array(
            [
                signal_to_noise_by_spectral_group[spectral_group]
                for spectral_group in observation_grid.spectral_group.values
            ]
        )
        flux_uncertainties: Float[np.ndarray, " wavelength"] = (
            model_fluxes / signals_to_noise
        )
        noise_description: str = (
            "the noise-free model divided by each group's signal-to-noise per point"
        )

    synthetic_data_filepaths: list[Path] = []
    for seed in specification.noise.seeds:
        synthetic_data: xr.Dataset = observation_grid.assign(
            emission_flux=observation_grid.emission_flux.copy(
                data=add_gaussian_noise(model_fluxes, flux_uncertainties, seed)
            ),
            emission_flux_uncertainty=observation_grid.emission_flux_uncertainty.copy(
                data=flux_uncertainties
            ),
            noiseless_emission_flux=observation_grid.emission_flux.copy(
                data=model_fluxes
            ),
        ).assign_attrs(
            synthetic=(
                f"Model from {specification.model.model_inputs_filepath} (case "
                f"{specification.model.case_directory}) plus Gaussian noise from "
                f"{noise_description} (numpy default_rng seed {seed})."
            ),
        )

        seed_label: str = f"{specification.output.label}_seed{seed}"
        synthetic_data_filepath: Path = output_directory / f"{seed_label}.nc"
        synthetic_data.to_netcdf(synthetic_data_filepath)
        synthetic_data_filepaths.append(synthetic_data_filepath)
        print(f"Wrote {synthetic_data_filepath}")

        if specification.output.write_POSEIDON_CSVs:
            write_synthetic_data_POSEIDON_CSVs(
                synthetic_data, output_directory / "POSEIDON_spectra", seed_label
            )

    return synthetic_data_filepaths


if __name__ == "__main__":
    argument_parser: argparse.ArgumentParser = argparse.ArgumentParser()
    argument_parser.add_argument("specification_filepath", type=Path)
    arguments: argparse.Namespace = argument_parser.parse_args()

    specification_filepath: Path = arguments.specification_filepath.resolve()
    generate_synthetic_data(
        load_synthetic_data_specification(specification_filepath),
        specification_filepath.parent,
    )
