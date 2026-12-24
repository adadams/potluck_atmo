from functools import partial
from pathlib import Path

import msgspec
import xarray as xr

import potluck.forward_model.model_builders.build_model_with_uniform_chemistry as cloudfree_model_builder
import potluck.forward_model.model_builders.build_model_with_uniform_chemistry_with_material_slab_clouds as slab_cloud_model_builder
from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.package_paths import BUNDLED_CLOUD_OPACITY_CATALOG_FILEPATH
from potluck.common.xarray_serialization import AttrsType
from potluck.forward_model.model_builders.build_model_with_uniform_chemistry_with_material_slab_clouds import (
    DefaultFundamentalParameterInputs,
    DefaultObservableInputs,
    EvenlyLogSpacedPressureProfileInputs,
    SlabCloudInputs,
    UniformGasChemistryInputs,
)
from potluck.forward_model.spectrum.bin import (
    LINE_SPREAD_VARIABLE_NAMES,
    check_for_line_spread_functions,
)
from potluck.inference.retrieval.case_specification import CaseSpecification
from potluck.physics.temperature.models import (
    PietteHD106906bTemperatureModelArguments,
    generate_piette_model_for_HD106906b,
    generate_piette_model_with_bump_for_HD106906b,
)
from potluck.physics.temperature.protocols import TemperatureModelConstructor

bundled_cloud_opacity_catalog_filepath: Path = BUNDLED_CLOUD_OPACITY_CATALOG_FILEPATH


class ModelInputs(msgspec.Struct):
    metadata: AttrsType
    fundamental_parameters: DefaultFundamentalParameterInputs
    pressure_profile: EvenlyLogSpacedPressureProfileInputs
    temperature_profile: PietteHD106906bTemperatureModelArguments
    gas_chemistry: UniformGasChemistryInputs
    observable_inputs: DefaultObservableInputs
    reference_data: AttrsType
    cloud_chemistry: dict[str, SlabCloudInputs] = msgspec.field(default_factory=dict)


def load_model_inputs(model_inputs_filepath: Path) -> ModelInputs:
    with open(model_inputs_filepath, "rb") as model_inputs_file:
        model_inputs: ModelInputs = msgspec.toml.decode(
            model_inputs_file.read(), type=ModelInputs
        )

    return model_inputs


# TODO: docstring
def find_model_inputs_filepath(case_directory: Path) -> Path:
    model_inputs_filepaths: list[Path] = sorted(
        case_directory.glob("model_inputs_*.toml")
    )

    if len(model_inputs_filepaths) != 1:
        raise ValueError(
            f"Case directory {case_directory} must hold exactly one "
            f"model_inputs_*.toml file; it holds {len(model_inputs_filepaths)}."
        )

    model_inputs_filepath: Path = model_inputs_filepaths[0]

    return model_inputs_filepath


def load_gas_opacity_catalog(
    case_specification: CaseSpecification,
) -> DatasetWithDimensions["pressure temperature wavelength"]:
    gas_crosssection_catalog_filepath: Path = (
        Path(case_specification.data.gas_opacity_catalog_directory)
        / case_specification.data.gas_opacity_catalog_filename
    )

    return xr.open_dataset(gas_crosssection_catalog_filepath, engine="h5netcdf")


def resolve_cloud_opacity_catalog(configured_filepath: str) -> Path:
    cloud_opacity_catalog_filepath: Path = Path(configured_filepath)

    if (
        cloud_opacity_catalog_filepath.is_absolute()
        and cloud_opacity_catalog_filepath.is_file()
    ):
        return cloud_opacity_catalog_filepath

    if bundled_cloud_opacity_catalog_filepath.is_file():
        return bundled_cloud_opacity_catalog_filepath

    return cloud_opacity_catalog_filepath


# TODO: docstring
def build_temperature_profile_from_model_inputs(
    model_inputs: ModelInputs,
    pressure_profile: DatasetWithDimensions[" pressure"],
) -> DataArrayWithDimensions[" pressure"]:
    temperature_model_constructor: TemperatureModelConstructor = (
        partial(
            generate_piette_model_with_bump_for_HD106906b,
            temperature_bump=model_inputs.temperature_profile.temperature_bump,
        )
        if model_inputs.temperature_profile.temperature_bump is not None
        else generate_piette_model_for_HD106906b
    )

    temperature_profile: DataArrayWithDimensions[" pressure"] = (
        slab_cloud_model_builder.build_temperature_profile(
            temperature_model_constructor=temperature_model_constructor,
            temperature_model_parameters=model_inputs.temperature_profile.model_parameters,
            pressure_profile=pressure_profile,
        )
    )

    return temperature_profile


def build_model_from_inputs(
    model_inputs: ModelInputs,
    case_directory: Path,
    case_specification: CaseSpecification,
    gas_crosssection_catalog: DatasetWithDimensions["pressure temperature wavelength"]
    | None = None,
) -> xr.DataTree:
    if gas_crosssection_catalog is None:
        gas_crosssection_catalog: DatasetWithDimensions[
            "pressure temperature wavelength"
        ] = load_gas_opacity_catalog(case_specification)

    model_has_clouds: bool = len(model_inputs.cloud_chemistry) > 0

    model_builder = (
        slab_cloud_model_builder if model_has_clouds else cloudfree_model_builder
    )

    fundamental_parameters: DatasetWithDimensions[""] = (
        model_builder.build_default_fundamental_parameters(
            model_inputs.fundamental_parameters
        )
    )

    pressure_profile: DatasetWithDimensions[" pressure"] = (
        model_builder.build_pressure_profile_from_log_pressures(
            model_inputs.pressure_profile
        )
    )

    temperature_profile: DataArrayWithDimensions[" pressure"] = (
        build_temperature_profile_from_model_inputs(model_inputs, pressure_profile)
    )

    gas_chemistry: DatasetWithDimensions[" pressure"] = (
        model_builder.build_uniform_gas_chemistry(
            gas_chemistry_inputs=model_inputs.gas_chemistry,
            pressure_profile=pressure_profile,
        )
    )

    atmospheric_structure: xr.DataTree = (
        slab_cloud_model_builder.compile_vertical_structure_with_clouds(
            fundamental_parameters=fundamental_parameters,
            pressure_profile=pressure_profile,
            temperature_profile=temperature_profile,
            gas_chemistry=gas_chemistry,
            cloud_chemistry=slab_cloud_model_builder.build_uniform_slab_cloud_chemistry(
                multiple_slab_cloud_inputs=model_inputs.cloud_chemistry,
                pressure_profile=pressure_profile,
            ),
            additional_attributes=model_inputs.metadata,
        )
        if model_has_clouds
        else cloudfree_model_builder.compile_vertical_structure(
            fundamental_parameters=fundamental_parameters,
            pressure_profile=pressure_profile,
            temperature_profile=temperature_profile,
            gas_chemistry=gas_chemistry,
            additional_attributes=model_inputs.metadata,
        )
    )

    collision_induced_absorption_filename: str | None = (
        case_specification.data.H2_collision_induced_absorption_filename
    )
    H2_collision_induced_absorption_filepath: Path | None = (
        Path(case_specification.data.gas_opacity_catalog_directory)
        / collision_induced_absorption_filename
        if collision_induced_absorption_filename is not None
        else None
    )

    reference_model_filepath: Path = Path(
        model_inputs.reference_data["reference_wavelength_filename"]
    )
    if not reference_model_filepath.is_absolute():
        reference_model_filepath: Path = case_directory / reference_model_filepath

    reference_model: DatasetWithDimensions[" wavelength"] = xr.open_dataset(
        reference_model_filepath, engine="h5netcdf"
    )

    observable_inputs: DatasetWithDimensions[" wavelength"] = (
        model_builder.build_observable_inputs_by_spectral_groups(
            observable_inputs=model_inputs.observable_inputs,
            spectral_groups=reference_model.spectral_group,
        )
    )

    if check_for_line_spread_functions(reference_model):
        observable_inputs: DatasetWithDimensions[" wavelength"] = (
            observable_inputs.assign(
                {
                    variable_name: (
                        ("wavelength",),
                        reference_model[variable_name].values,
                        reference_model[variable_name].attrs,
                    )
                    for variable_name in LINE_SPREAD_VARIABLE_NAMES
                }
            )
        )

    if model_has_clouds:
        cloud_crosssection_catalog: xr.DataTree = xr.open_datatree(
            resolve_cloud_opacity_catalog(
                model_inputs.reference_data["cloud_opacity_catalog_filepath"]
            )
        )

        forward_model_structure: xr.DataTree = (
            slab_cloud_model_builder.build_forward_model_with_clouds(
                atmospheric_structure_by_layer=atmospheric_structure,
                temperature_profile=temperature_profile,
                gas_crosssection_catalog=gas_crosssection_catalog,
                cloud_crosssection_catalog=cloud_crosssection_catalog,
                observable_inputs=observable_inputs,
                H2_collision_induced_absorption_filepath=(
                    H2_collision_induced_absorption_filepath
                ),
            )
        )
    else:
        forward_model_structure: xr.DataTree = (
            cloudfree_model_builder.build_forward_model(
                atmospheric_structure_by_layer=atmospheric_structure,
                temperature_profile=temperature_profile,
                crosssection_catalog=gas_crosssection_catalog,
                observable_inputs=observable_inputs,
                H2_collision_induced_absorption_filepath=(
                    H2_collision_induced_absorption_filepath
                ),
            )
        )

    forward_model_structure.attrs["emission_solver"] = (
        case_specification.radiative_transfer.emission_solver
    )

    return forward_model_structure


def evaluate_emission_spectrum(
    model_inputs: ModelInputs,
    case_directory: Path,
    case_specification: CaseSpecification,
    resampling_FWHM_fraction: float | None = None,
) -> DataArrayWithDimensions[" wavelength"]:
    forward_model: xr.DataTree = build_model_from_inputs(
        model_inputs, case_directory, case_specification
    )

    calculate_emission_model = (
        slab_cloud_model_builder.calculate_material_cloudy_emission_model_with_spectral_groups
        if len(model_inputs.cloud_chemistry) > 0
        else cloudfree_model_builder.calculate_cloudfree_emission_model_with_spectral_groups
    )

    emission_model_spectrum: DataArrayWithDimensions[" wavelength"] = (
        calculate_emission_model(
            forward_model_inputs=forward_model,
            resampling_FWHM_fraction=resampling_FWHM_fraction,
            resolving_power=case_specification.data.resolving_power,
        )
    )

    del forward_model

    return emission_model_spectrum
