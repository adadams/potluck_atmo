from pathlib import Path
from typing import Any

import msgspec

from potluck.inference.model_statistics.flux_calibration_jax import FluxCalibrationForm
from potluck.physics.radiative_transfer.calculate_RT_jax import EmissionSolverName
from potluck.physics.temperature.models_jax import TemperatureModelName


class DataSpecification(msgspec.Struct, kw_only=True):
    data_filename: str
    gas_opacity_catalog_filename: str
    gas_opacity_catalog_directory: str | None = None
    flux_calibration_spectral_groups: list[str] = msgspec.field(default_factory=list)
    flux_calibration_forms: dict[str, FluxCalibrationForm] = msgspec.field(
        default_factory=dict
    )
    resolving_power: float | None = None
    H2_collision_induced_absorption_filename: str | None = None
    include_error_inflation: bool = True


class AtmosphereSpecification(msgspec.Struct, kw_only=True):
    gas_species: list[str]
    filler_species: str = "h2he"
    h2_filler_fraction: float | None = None
    temperature_model_name: TemperatureModelName = "monotonic"
    maximum_temperature_node_step: float = 600.0


class CloudSpecification(msgspec.Struct, kw_only=True):
    species: str
    parameter_prefix: str = "cloud"
    areal_filling_fraction_parameter_name: str | None = None
    reference_areal_filling_fraction: float = 1.0
    density_parameterization: str = "log10_mixing_ratio"
    reference_wavelength_in_microns: float | None = None
    parameter_bounds: dict[str, tuple[float, float]] = msgspec.field(
        default_factory=dict
    )


class PriorSpecification(msgspec.Struct, kw_only=True):
    log10_planet_gravity_mean: float
    log10_planet_gravity_standard_deviation: float
    planet_radius_relative_to_jupiter_mean: float | None = None
    planet_radius_relative_to_jupiter_standard_deviation: float | None = None
    gravity_and_radius_truncation_in_standard_deviations: float = 3.0
    flux_calibration_standard_deviations: dict[str, float] = msgspec.field(
        default_factory=dict
    )
    flux_calibration_upper_bounds_in_standard_deviations: dict[str, float] = (
        msgspec.field(default_factory=dict)
    )
    flux_calibration_slope_standard_deviations: dict[str, float] = msgspec.field(
        default_factory=dict
    )
    fixed_values: dict[str, float] = msgspec.field(default_factory=dict)
    parameter_bounds: dict[str, tuple[float, float]] = msgspec.field(
        default_factory=dict
    )


class RadiativeTransferSpecification(msgspec.Struct, kw_only=True):
    emission_solver: EmissionSolverName = "Toon1989"


class SamplerSpecification(msgspec.Struct, kw_only=True):
    # follows the keyword names for nautilus
    n_live: int = 1000
    n_networks: int = 20
    discard_exploration: bool = False


class ClusterSpecification(msgspec.Struct, kw_only=True):
    nodes: int
    tasks_per_node: int
    memory: str
    time_limit: str


class ReferenceModelSpecification(msgspec.Struct, kw_only=True):
    planet_radius_in_jupiter_radii: float
    log10_planet_gravity: float
    distance_to_system_in_parsecs: float
    stellar_radius_in_solar_radii: float
    temperature_parameters: dict[str, float]
    log_mixing_ratios: dict[str, float]
    default_log_mixing_ratio: float = -8.0
    shallowest_log10_pressure_in_bar: float = -4.0
    deepest_log10_pressure_in_bar: float = 2.0
    number_of_levels: int = 101
    lower_temperature_bound_in_K: float = 75.0
    upper_temperature_bound_in_K: float = 4000.0


class CaseSpecification(msgspec.Struct, kw_only=True):
    name: str
    model_ID: str
    run_date: str
    description: str = ""
    pipeline: str = "jax"
    data: DataSpecification
    atmosphere: AtmosphereSpecification
    clouds: list[CloudSpecification] = msgspec.field(default_factory=list)
    priors: PriorSpecification
    radiative_transfer: RadiativeTransferSpecification = msgspec.field(
        default_factory=RadiativeTransferSpecification
    )
    initial_values: dict[str, float] = msgspec.field(default_factory=dict)
    sampler: SamplerSpecification = msgspec.field(default_factory=SamplerSpecification)
    cluster: ClusterSpecification
    reference_model: ReferenceModelSpecification | None = None


CASE_SPECIFICATION_FILENAME: str = "case_specification.toml"


def load_case_specification(case_specification_filepath: Path) -> CaseSpecification:
    with open(case_specification_filepath, "rb") as case_specification_file:
        case_specification: CaseSpecification = msgspec.toml.decode(
            case_specification_file.read(), type=CaseSpecification
        )

    return case_specification


def merge_specification_tables(
    defaults: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    merged_tables: dict[str, Any] = dict(defaults)

    for key, value in overrides.items():
        merged_tables[key] = (
            merge_specification_tables(merged_tables[key], value)
            if isinstance(value, dict) and isinstance(merged_tables.get(key), dict)
            else value
        )

    return merged_tables


# TODO: docstring
def load_case_specifications(specification_filepath: Path) -> list[CaseSpecification]:
    specification_tables: dict[str, Any] = msgspec.toml.decode(
        specification_filepath.read_bytes()
    )

    defaults_filepath: str | None = specification_tables.pop("defaults_filepath", None)
    defaults: dict[str, Any] = (
        msgspec.toml.decode(
            (specification_filepath.parent / defaults_filepath).read_bytes()
        )
        if defaults_filepath is not None
        else {}
    )

    case_tables: list[dict[str, Any]] = specification_tables.get(
        "cases", [specification_tables]
    )

    case_specifications: list[CaseSpecification] = [
        msgspec.convert(
            merge_specification_tables(defaults, case_table), type=CaseSpecification
        )
        for case_table in case_tables
    ]

    return case_specifications


def remove_unset_values(builtin_structure):
    if isinstance(builtin_structure, dict):
        return {
            key: remove_unset_values(value)
            for key, value in builtin_structure.items()
            if value is not None
        }

    if isinstance(builtin_structure, list):
        return [remove_unset_values(value) for value in builtin_structure]

    return builtin_structure


def save_case_specification(
    case_specification: CaseSpecification, case_specification_filepath: Path
) -> None:
    case_specification_as_builtins: dict = remove_unset_values(
        msgspec.to_builtins(case_specification)
    )

    with open(case_specification_filepath, "wb") as case_specification_file:
        case_specification_file.write(
            msgspec.toml.encode(case_specification_as_builtins)
        )
