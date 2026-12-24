from pathlib import Path
from typing import Any

import msgspec

from potluck.inference.retrieval.case_specification import merge_specification_tables


class PhotometricBandSpecification(msgspec.Struct, kw_only=True):
    name: str
    lower_wavelength_in_microns: float
    upper_wavelength_in_microns: float


class GridPreparationSpecification(msgspec.Struct, kw_only=True):
    grid_kind: str
    grid_source_directory: str
    output_filepath: str
    minimum_effective_temperature_in_K: float
    maximum_effective_temperature_in_K: float
    model_sampling_resolving_power: float = 30000.0
    model_minimum_wavelength_in_microns: float
    model_maximum_wavelength_in_microns: float
    data_filepaths: dict[str, str]
    data_resolving_power: float = 500.0
    photometric_bands: list[PhotometricBandSpecification] = msgspec.field(
        default_factory=list
    )
    display_minimum_wavelength_in_microns: float
    display_maximum_wavelength_in_microns: float
    display_sampling_resolving_power: float = 1000.0


class GridFitPriorSpecification(msgspec.Struct, kw_only=True):
    log10_planet_gravity_mean: float
    log10_planet_gravity_standard_deviation: float
    gravity_truncation_in_standard_deviations: float = 3.0
    planet_radius_relative_to_jupiter_lower_bound: float = 0.5
    planet_radius_relative_to_jupiter_upper_bound: float = 5.0
    grid_parameter_bounds: dict[str, list[float]] = msgspec.field(default_factory=dict)
    include_error_inflation: bool = True
    flux_calibration_standard_deviations: dict[str, float] = msgspec.field(
        default_factory=dict
    )
    flux_calibration_upper_bounds_in_standard_deviations: dict[str, float] = (
        msgspec.field(default_factory=dict)
    )
    uniform_flux_calibration_bounds: dict[str, list[float]] = msgspec.field(
        default_factory=dict
    )


class GridFitSamplerSpecification(msgspec.Struct, kw_only=True):
    n_live: int = 1000
    n_networks: int = 4
    number_of_processes: int = 8
    f_live: float = 0.01
    n_eff: int = 10000


class GridFitSpecification(msgspec.Struct, kw_only=True):
    name: str
    description: str = ""
    binned_grid_filepath: str
    data_name: str
    flux_calibration_spectral_groups: list[str] = msgspec.field(default_factory=list)
    distance_to_system_in_parsecs: float
    output_directory: str
    priors: GridFitPriorSpecification
    sampler: GridFitSamplerSpecification = msgspec.field(
        default_factory=GridFitSamplerSpecification
    )
    random_seed: int | None = 0


def load_grid_preparation_specification(
    specification_filepath: Path,
) -> GridPreparationSpecification:
    with open(specification_filepath, "rb") as specification_file:
        grid_preparation_specification: GridPreparationSpecification = (
            msgspec.toml.decode(
                specification_file.read(), type=GridPreparationSpecification
            )
        )

    return grid_preparation_specification


# TODO: docstring
def load_grid_fit_specifications(
    specification_filepath: Path,
) -> list[GridFitSpecification]:
    specification_tables: dict[str, Any] = msgspec.toml.decode(
        specification_filepath.read_bytes()
    )

    if "fits" not in specification_tables:
        raise ValueError(
            f"{specification_filepath} must hold its fits as [[fits]] tables."
        )

    defaults_filepath: str | None = specification_tables.get("defaults_filepath")
    defaults: dict[str, Any] = (
        msgspec.toml.decode(
            (specification_filepath.parent / defaults_filepath).read_bytes()
        )
        if defaults_filepath is not None
        else {}
    )

    grid_fit_specifications: list[GridFitSpecification] = [
        msgspec.convert(
            merge_specification_tables(defaults, fit_table), type=GridFitSpecification
        )
        for fit_table in specification_tables["fits"]
    ]

    return grid_fit_specifications
