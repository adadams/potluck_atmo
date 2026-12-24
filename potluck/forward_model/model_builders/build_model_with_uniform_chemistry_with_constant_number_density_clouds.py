from collections.abc import Iterable
from pathlib import Path
from typing import Any, Final, TypeAlias

import msgspec
import numpy as np
import xarray as xr
from jax import numpy as jnp
from jaxtyping import Float
from pint import UnitRegistry
from xarray.core.groupby import DataArrayGroupBy

from potluck.common.basic_types import (
    DataArrayWithDimensions,
    DatasetWithDimensions,
    LogPressureValue,
    NonnegativeValue,
    NormalizedValue,
    PositiveValue,
    PressureDimension,
)
from potluck.common.constants_and_conversions import AMU_IN_GRAMS
from potluck.common.package_paths import (
    ADDITIONAL_UNITS_FILEPATH,
    MOLECULAR_REFERENCE_DATA_FILEPATH,
)
from potluck.common.xarray_functional_wrappers import (
    Dimensionalize,
    XarrayStructure,
    convert_units,
    set_dimensionless_quantity,
    set_result_name_and_units,
)
from potluck.common.xarray_serialization import AttrsType
from potluck.forward_model.spectrum.bin import (
    resample_spectral_quantity_to_new_wavelengths,
)
from potluck.opacities.compile_crosssection_data import curate_gas_crosssection_catalog
from potluck.physics.material.absorbing.Hminus_functions import (
    calculate_h_minus_mixing_ratios,
    calculate_h_minus_opacity_factors,
    compile_anionic_opacity_crosssections,
)
from potluck.physics.material.clouds.cloud_metrics import (
    convert_cloud_remaining_fraction_to_thickness,
)
from potluck.physics.material.gases.molecular_metrics import (
    calculate_C_to_O_ratio_by_xarray,
    calculate_mean_molecular_weight,
    calculate_metallicity_by_xarray,
    calculate_total_number_density,
    mixing_ratios_to_number_densities_by_species,
)
from potluck.physics.material.mixing_ratios import (
    UniformLogMixingRatios,
    convert_two_level_mixing_ratios_by_species_from_levels_to_layers,
    generate_uniform_mixing_ratios,
)
from potluck.physics.radiative_transfer.calculate_RT import (
    calculate_observed_fluxes_with_constant_number_density_clouds_via_two_stream,
)
from potluck.physics.temperature.protocols import (
    TemperatureModel,
    TemperatureModelConstructor,
    TemperatureModelParameters,
)
from potluck.physics.vertical.altitude import (
    altitudes_by_level_to_path_lengths,
    calculate_altitude_profile,
    convert_datatree_by_pressure_levels_to_pressure_layers,
)
from potluck.physics.vertical.density import (
    calculate_mass_from_radius_and_surface_gravity,
)

DEFAULT_UNITS_SYSTEM: Final[str] = "cgs"
ureg: UnitRegistry = UnitRegistry(system=DEFAULT_UNITS_SYSTEM)
ureg.load_definitions(str(ADDITIONAL_UNITS_FILEPATH))


FundamentalParameters: TypeAlias = DatasetWithDimensions[""]
PressureProfile: TypeAlias = DatasetWithDimensions[" pressure"]
TemperatureProfile: TypeAlias = DataArrayWithDimensions[" pressure"]
GasChemistryProfile: TypeAlias = DatasetWithDimensions[" pressure"]
CloudChemistryProfile: TypeAlias = DatasetWithDimensions[" pressure"]
CloudPrescribedProfile: TypeAlias = DatasetWithDimensions[" pressure"]


class DefaultFundamentalParameterInputs(msgspec.Struct):
    planet_radius: PositiveValue
    radius_units: str
    log10_planet_gravity: float
    gravity_units: str
    additional_attributes: AttrsType | None = msgspec.field(default_factory=dict)


def build_default_fundamental_parameters(
    fundamental_parameter_inputs: DefaultFundamentalParameterInputs,
) -> FundamentalParameters:
    planet_radius_in_cm = (
        fundamental_parameter_inputs.planet_radius
        * ureg(fundamental_parameter_inputs.radius_units).to("cm").magnitude
    )
    planet_gravity_in_cgs = (
        10**fundamental_parameter_inputs.log10_planet_gravity
        * ureg(fundamental_parameter_inputs.gravity_units).to("cm/s^2").magnitude
    )

    additional_attributes: dict[str, Any] = (
        fundamental_parameter_inputs.additional_attributes
        if fundamental_parameter_inputs.additional_attributes is not None
        else {}
    )

    planet_radius_in_cm_as_xarray: DataArrayWithDimensions[""] = xr.DataArray(
        data=planet_radius_in_cm,
        dims=set_dimensionless_quantity(),
        attrs={"units": "cm"},
    )
    planet_gravity_in_cgs_as_xarray: DataArrayWithDimensions[""] = xr.DataArray(
        data=planet_gravity_in_cgs,
        dims=set_dimensionless_quantity(),
        attrs={"units": "cm/s^2"},
    )

    fundamental_parameter_dataset: DatasetWithDimensions[""] = xr.Dataset(
        data_vars={
            "planet_radius": planet_radius_in_cm_as_xarray,
            "planet_gravity": planet_gravity_in_cgs_as_xarray,
        },
        coords={},
        attrs=additional_attributes,
    )

    return fundamental_parameter_dataset


class EvenlyLogSpacedPressureProfileInputs(msgspec.Struct):
    shallowest_log10_pressure: float
    deepest_log10_pressure: float
    units: str
    number_of_levels: int
    additional_attributes: AttrsType | None = msgspec.field(default_factory=dict)


def build_pressure_profile_from_log_pressures(
    pressure_profile_inputs: EvenlyLogSpacedPressureProfileInputs,
) -> PressureProfile:
    log_pressures_by_level: Float[np.ndarray, " level"] = np.linspace(
        pressure_profile_inputs.shallowest_log10_pressure,
        pressure_profile_inputs.deepest_log10_pressure,
        pressure_profile_inputs.number_of_levels,
    )

    pressures_by_level: Float[np.ndarray, " level"] = 10**log_pressures_by_level

    pressures_by_level_in_cgs: Float[np.ndarray, " level"] = (
        pressures_by_level * ureg(pressure_profile_inputs.units).to("barye").magnitude
    )

    log_pressures_by_level_in_cgs: Float[np.ndarray, " level"] = np.log10(
        pressures_by_level_in_cgs
    )

    additional_attributes: dict[str, Any] = (
        pressure_profile_inputs.additional_attributes
        if pressure_profile_inputs.additional_attributes is not None
        else {}
    )

    pressures_by_level_as_xarray: DataArrayWithDimensions[" pressure"] = xr.DataArray(
        name="pressure",
        data=jnp.array(pressures_by_level_in_cgs),
        dims=("pressure",),
        attrs={"units": "barye"},
    )

    log_pressures_by_level_as_xarray: DataArrayWithDimensions[" pressure"] = (
        xr.DataArray(
            name="log10_pressure",
            data=jnp.array(log_pressures_by_level_in_cgs),
            dims=("pressure",),
            coords={"pressure": pressures_by_level_as_xarray},
            attrs={"units": "log10(barye)"},
        )
    )

    pressure_profile_dataset: DatasetWithDimensions[" pressure"] = xr.Dataset(
        data_vars={"log_pressures_by_level": log_pressures_by_level_as_xarray},
        coords={"pressure": pressures_by_level_as_xarray},
        attrs=additional_attributes,
    )

    return pressure_profile_dataset


class UniformGasChemistryInputs(msgspec.Struct):
    uniform_log_mixing_ratios: UniformLogMixingRatios
    filler_species: str | None = None
    additional_attributes: AttrsType | None = msgspec.field(default_factory=dict)


def build_uniform_gas_chemistry(
    gas_chemistry_inputs: UniformGasChemistryInputs, pressure_profile: PressureProfile
) -> GasChemistryProfile:
    log_mixing_ratios: UniformLogMixingRatios = (
        gas_chemistry_inputs.uniform_log_mixing_ratios
    )
    filler_species: str = gas_chemistry_inputs.filler_species

    number_of_pressure_levels: int = len(pressure_profile.pressure)

    uniform_mixing_ratios_by_level: dict[str, Float[np.ndarray, " level"]] = (
        generate_uniform_mixing_ratios(
            uniform_log_abundances=log_mixing_ratios,
            number_of_pressure_levels=number_of_pressure_levels,
            filler_species=filler_species,
        )
    )

    additional_attributes: AttrsType = (
        gas_chemistry_inputs.additional_attributes
        if gas_chemistry_inputs.additional_attributes is not None
        else {}
    )

    mixing_ratios_by_level_as_xarray: DatasetWithDimensions[" pressure"] = xr.Dataset(
        data_vars={
            mixing_ratio_name: xr.DataArray(
                data=uniform_mixing_ratio_by_level,
                dims=("pressure",),
                attrs={"units": "mol/mol"},
            )
            for mixing_ratio_name, uniform_mixing_ratio_by_level in uniform_mixing_ratios_by_level.items()
        },
        coords=pressure_profile.coords,
        attrs=additional_attributes,
    )

    return mixing_ratios_by_level_as_xarray


class ConstantNumberDensitySlabCloudInputs(msgspec.Struct):
    cloud_top_log10_pressure: LogPressureValue
    cloud_log10_thickness: NonnegativeValue
    pressure_units: str
    power_law_exponent: float
    single_scattering_albedo: NormalizedValue
    cloud_opacity_per_pressure_decade: NonnegativeValue
    reference_wavelength_in_microns: NonnegativeValue = 1.00
    areal_filling_fraction: NormalizedValue = 1.00
    scattering_asymmetry_parameter: float = 0.00
    single_scattering_albedo_log_wavelength_slope: float = 0.00
    scattering_asymmetry_parameter_log_wavelength_slope: float = 0.00


class SingleLayerConstantNumberDensitySlabCloudInputs(msgspec.Struct):
    layer_1: ConstantNumberDensitySlabCloudInputs


MultipleConstantNumberDensitySlabCloudInputs: TypeAlias = dict[
    str, ConstantNumberDensitySlabCloudInputs
]


class ConstantNumberDensitySlabCloudSamples(msgspec.Struct):
    cloud_top_log10_pressure: LogPressureValue
    cloud_thickness_relative_to_remaining_pressures: NormalizedValue
    pressure_units: str
    power_law_exponent: float
    single_scattering_albedo: NormalizedValue
    cloud_opacity_per_pressure_decade: NonnegativeValue
    reference_wavelength_in_microns: NonnegativeValue = 1.00
    areal_filling_fraction: NormalizedValue = 1.00
    scattering_asymmetry_parameter: float = 0.00
    single_scattering_albedo_log_wavelength_slope: float = 0.00
    scattering_asymmetry_parameter_log_wavelength_slope: float = 0.00


def create_constant_number_density_cloud_inputs_from_samples(
    cloud_top_log10_pressure: LogPressureValue,
    cloud_thickness_relative_to_remaining_pressures: NormalizedValue,
    pressure_units: str,
    power_law_exponent: float,
    single_scattering_albedo: NormalizedValue,
    cloud_opacity_per_pressure_decade: NonnegativeValue,
    reference_wavelength_in_microns: NonnegativeValue,
    areal_filling_fraction: NormalizedValue,
    maximum_log10_pressure: float,
    scattering_asymmetry_parameter: float = 0.00,
    single_scattering_albedo_log_wavelength_slope: float = 0.00,
    scattering_asymmetry_parameter_log_wavelength_slope: float = 0.00,
) -> ConstantNumberDensitySlabCloudInputs:
    cloud_log10_thickness: PositiveValue = (
        convert_cloud_remaining_fraction_to_thickness(
            cloud_top_log10_pressure=cloud_top_log10_pressure,
            cloud_remaining_fraction=cloud_thickness_relative_to_remaining_pressures,
            maximum_log10_pressure=maximum_log10_pressure,
        )
    )

    return ConstantNumberDensitySlabCloudInputs(
        cloud_top_log10_pressure=cloud_top_log10_pressure,
        cloud_log10_thickness=cloud_log10_thickness,
        pressure_units=pressure_units,
        power_law_exponent=power_law_exponent,
        single_scattering_albedo=single_scattering_albedo,
        cloud_opacity_per_pressure_decade=cloud_opacity_per_pressure_decade,
        reference_wavelength_in_microns=reference_wavelength_in_microns,
        areal_filling_fraction=areal_filling_fraction,
        scattering_asymmetry_parameter=scattering_asymmetry_parameter,
        single_scattering_albedo_log_wavelength_slope=single_scattering_albedo_log_wavelength_slope,
        scattering_asymmetry_parameter_log_wavelength_slope=scattering_asymmetry_parameter_log_wavelength_slope,
    )


def calculate_constant_number_density_cloud_opacity_at_reference_wavelength(
    log10_pressures_by_level: DataArrayWithDimensions[" pressure"],
    constant_number_density_slab_cloud_inputs: ConstantNumberDensitySlabCloudInputs,
) -> xr.DataArray:
    cloud_top_pressure: NonnegativeValue = (
        10**constant_number_density_slab_cloud_inputs.cloud_top_log10_pressure
    )

    cloud_base_log10_pressure: LogPressureValue = (
        constant_number_density_slab_cloud_inputs.cloud_top_log10_pressure
        + constant_number_density_slab_cloud_inputs.cloud_log10_thickness
    )

    cloud_opacity_per_pressure_decade: NonnegativeValue = (
        constant_number_density_slab_cloud_inputs.cloud_opacity_per_pressure_decade
    )

    cloudy_pressures: DataArrayWithDimensions[" pressure"] = 10 ** (
        log10_pressures_by_level.where(
            (
                log10_pressures_by_level
                >= constant_number_density_slab_cloud_inputs.cloud_top_log10_pressure
            )
            & (log10_pressures_by_level <= cloud_base_log10_pressure)
        )
    )

    cloud_optical_depth_at_reference_wavelength: DataArrayWithDimensions[
        " pressure"
    ] = (
        (
            cloud_opacity_per_pressure_decade
            * np.log(cloudy_pressures / cloud_top_pressure)
        )
        .fillna(0.0)
        .rename("cloud_optical_depth_at_reference_wavelength")
    ).assign_attrs(
        units="dimensionless",
        reference_wavelength_in_microns=constant_number_density_slab_cloud_inputs.reference_wavelength_in_microns,
        power_law_exponent=constant_number_density_slab_cloud_inputs.power_law_exponent,
        single_scattering_albedo=constant_number_density_slab_cloud_inputs.single_scattering_albedo,
        areal_filling_fraction=constant_number_density_slab_cloud_inputs.areal_filling_fraction,
        scattering_asymmetry_parameter=constant_number_density_slab_cloud_inputs.scattering_asymmetry_parameter,
        single_scattering_albedo_log_wavelength_slope=constant_number_density_slab_cloud_inputs.single_scattering_albedo_log_wavelength_slope,
        scattering_asymmetry_parameter_log_wavelength_slope=constant_number_density_slab_cloud_inputs.scattering_asymmetry_parameter_log_wavelength_slope,
        cloud_opacity_per_pressure_decade=constant_number_density_slab_cloud_inputs.cloud_opacity_per_pressure_decade,
    )

    return cloud_optical_depth_at_reference_wavelength


def build_constant_number_density_cloud_profiles(
    multiple_constant_number_density_slab_cloud_inputs: MultipleConstantNumberDensitySlabCloudInputs,
    pressure_profile: PressureProfile,
) -> CloudPrescribedProfile:
    multiple_constant_number_density_slab_cloud_inputs_as_dict: dict[
        str, ConstantNumberDensitySlabCloudInputs
    ] = (
        (msgspec.structs.asdict(multiple_constant_number_density_slab_cloud_inputs))
        if isinstance(
            multiple_constant_number_density_slab_cloud_inputs, msgspec.Struct
        )
        else multiple_constant_number_density_slab_cloud_inputs
    )

    cloud_mixing_ratios_by_level: DatasetWithDimensions[" pressure"] = xr.Dataset(
        data_vars={
            cloud_layer_name: calculate_constant_number_density_cloud_opacity_at_reference_wavelength(
                log10_pressures_by_level=pressure_profile.log_pressures_by_level,
                constant_number_density_slab_cloud_inputs=slab_cloud_inputs,
            )
            for cloud_layer_name, slab_cloud_inputs in multiple_constant_number_density_slab_cloud_inputs_as_dict.items()
        },
        coords=pressure_profile.coords,
    )

    return cloud_mixing_ratios_by_level


def build_temperature_profile(
    temperature_model_constructor: TemperatureModelConstructor,
    temperature_model_parameters: TemperatureModelParameters,
    pressure_profile: PressureProfile,
) -> TemperatureProfile:
    temperature_model: TemperatureModel = temperature_model_constructor(
        model_parameters=temperature_model_parameters
    )

    temperature_model_for_xarray: TemperatureModel = set_result_name_and_units(
        result_names="temperature", units="K"
    )(
        Dimensionalize(
            argument_dimensions=((PressureDimension,),),
            result_dimensions=((PressureDimension,),),
        )(temperature_model),
    )

    temperatures_by_level_as_xarray: DataArrayWithDimensions[" pressure"] = (
        temperature_model_for_xarray(pressure_profile.log_pressures_by_level)
    )

    return temperatures_by_level_as_xarray


def compile_vertical_structure_with_constant_number_density_clouds(
    fundamental_parameters: DatasetWithDimensions[""],
    pressure_profile: DatasetWithDimensions[" pressure"],
    temperature_profile: DataArrayWithDimensions[" pressure"],
    gas_chemistry: DatasetWithDimensions[" pressure"],
    cloud_profile: MultipleConstantNumberDensitySlabCloudInputs,
    additional_attributes: AttrsType | None = None,
) -> xr.DataTree:
    planet_mass_in_g: float = calculate_mass_from_radius_and_surface_gravity(
        fundamental_parameters.planet_radius,
        fundamental_parameters.planet_gravity,
    )

    total_number_density: DataArrayWithDimensions[" pressure"] = (
        calculate_total_number_density(pressure_profile.pressure, temperature_profile)
    )

    if "h2" in gas_chemistry.data_vars:
        h2_filler_species: str = "h2"
        h2_filler_fraction: float = 1.00

    elif "h2he" in gas_chemistry.data_vars:
        h2_filler_species: str = "h2he"
        h2_filler_fraction: float = 0.83

    else:
        raise NotImplementedError(
            "h2 or h2he are currently the only filler species implemented for H minus opacities."
        )

    hminus_mixing_ratios_by_level: DatasetWithDimensions[" pressure"] = (
        calculate_h_minus_mixing_ratios(
            gas_chemistry,
            temperature_profile,
            total_number_density,
            h2_filler_species,
            h2_filler_fraction,
        )
    )

    gas_chemistry_with_non_reference_table_species: DatasetWithDimensions[
        " pressure"
    ] = xr.merge([gas_chemistry, hminus_mixing_ratios_by_level])

    mean_molecular_weight_in_g: float = (
        calculate_mean_molecular_weight(gas_chemistry_with_non_reference_table_species)
        * AMU_IN_GRAMS
    )

    altitudes_by_level_in_cm: DataArrayWithDimensions[" pressure"] = (
        calculate_altitude_profile(
            pressure_profile.log_pressures_by_level,
            temperature_profile,
            mean_molecular_weight_in_g,
            fundamental_parameters.planet_radius,
            planet_mass_in_g,
        ).assign_coords(pressure=pressure_profile.pressure)
    )

    additional_attributes: AttrsType = (
        additional_attributes if additional_attributes is not None else {}
    )

    vertical_structure_by_level: DatasetWithDimensions[" pressure"] = xr.Dataset(
        data_vars={
            "planet_radius": fundamental_parameters.planet_radius,
            "planet_gravity": fundamental_parameters.planet_gravity,
            "pressures_by_level": pressure_profile.pressure,
            "log_pressures_by_level": pressure_profile.log_pressures_by_level,
            "temperatures_by_level": temperature_profile,
            "altitudes_by_level": altitudes_by_level_in_cm,
        },
        coords={
            "pressure": pressure_profile.pressure,
        },
        attrs=additional_attributes,
    )
    vertical_structure_by_level_node: xr.DataTree = xr.DataTree(
        name="vertical_structure", dataset=vertical_structure_by_level
    )

    mixing_ratios_by_level: DatasetWithDimensions[" pressure"] = (
        gas_chemistry_with_non_reference_table_species
    )

    mixing_ratios_by_level_node: xr.DataTree = xr.DataTree(
        name="mixing_ratios", dataset=mixing_ratios_by_level
    )

    cloud_reference_optical_depths_by_level: DatasetWithDimensions[" pressure"] = (
        build_constant_number_density_cloud_profiles(
            multiple_constant_number_density_slab_cloud_inputs=cloud_profile,
            pressure_profile=pressure_profile,
        )
    )

    cloud_reference_optical_depths_by_level_node: xr.DataTree = xr.DataTree(
        name="cloud_reference_optical_depths",
        dataset=cloud_reference_optical_depths_by_level,
    )

    atmospheric_structure_by_level: xr.DataTree = xr.DataTree(
        name="atmospheric_structure",
        children={
            "vertical_structure": vertical_structure_by_level_node,
            "gas_mixing_ratios": mixing_ratios_by_level_node,
            "cloud_reference_optical_depths": cloud_reference_optical_depths_by_level_node,
        },
    )

    atmospheric_structure_by_layer: xr.DataTree = (
        convert_datatree_by_pressure_levels_to_pressure_layers(
            atmospheric_structure_by_level
        )
    )

    species_with_discrete_boundaries: list[str] = [
        species_name
        for species_name in gas_chemistry.data_vars
        if "boundary_log_pressure" in gas_chemistry[species_name].attrs
    ]

    if species_with_discrete_boundaries:
        for species in species_with_discrete_boundaries:
            species_mixing_ratios: DataArrayWithDimensions[" pressure"] = (
                atmospheric_structure_by_layer["gas_mixing_ratios"][species]
            )

            species_boundary_log_pressure: float = species_mixing_ratios.attrs[
                "boundary_log_pressure"
            ]
            species_shallow_log_mixing_ratio: float = species_mixing_ratios.attrs[
                "shallow_log_mixing_ratio"
            ]
            species_deep_log_mixing_ratio: float = species_mixing_ratios.attrs[
                "deep_log_mixing_ratio"
            ]

            species_mixing_ratio_values: Float[np.ndarray, " layer"] = (
                species_mixing_ratios.values
            )

            species_mixing_ratio_values: Float[np.ndarray, " layer"] = (
                convert_two_level_mixing_ratios_by_species_from_levels_to_layers(
                    species_mixing_ratio_values,
                    species_shallow_log_mixing_ratio,
                    species_deep_log_mixing_ratio,
                    species_boundary_log_pressure,
                    pressure_profile.log_pressures_by_level,
                )
            )

    gas_number_densities_by_layer: DatasetWithDimensions[" pressure"] = xr.apply_ufunc(
        mixing_ratios_to_number_densities_by_species,
        atmospheric_structure_by_layer["gas_mixing_ratios"],
        atmospheric_structure_by_layer["vertical_structure"].pressures_by_layer,
        atmospheric_structure_by_layer["vertical_structure"].temperatures_by_layer,
        dask="parallelized",
    )

    molecular_reference_dataset_filepath: Path = MOLECULAR_REFERENCE_DATA_FILEPATH

    molecular_reference_dataset: xr.Dataset = xr.open_dataset(
        molecular_reference_dataset_filepath, engine="h5netcdf"
    )

    metallicity: float = calculate_metallicity_by_xarray(
        gas_number_densities_by_layer, molecular_reference_dataset
    )
    gas_number_densities_by_layer.attrs["metallicity"] = metallicity

    c_to_o_ratio: NonnegativeValue = calculate_C_to_O_ratio_by_xarray(
        gas_number_densities_by_layer, molecular_reference_dataset
    )
    gas_number_densities_by_layer.attrs["c_to_o"] = c_to_o_ratio

    for species in gas_chemistry.data_vars:
        gas_number_densities_by_layer[species].attrs = gas_chemistry[species].attrs
        gas_number_densities_by_layer[species].attrs["units"] = "cm^-3"

    gas_species_calculated_from_reference_data: list[str] = list(
        gas_chemistry.data_vars
    )
    other_gas_species: list[str] = list(hminus_mixing_ratios_by_level.data_vars)

    gas_number_densities_by_layer_node: xr.DataTree = xr.DataTree(
        name="gas_number_densities",
        dataset=gas_number_densities_by_layer.get(
            gas_species_calculated_from_reference_data
        ),
    )

    hminus_number_densities_by_layer_node: xr.DataTree = xr.DataTree(
        name="hminus_number_densities",
        dataset=gas_number_densities_by_layer.get(other_gas_species),
    )

    atmospheric_structure_by_layer: xr.DataTree = atmospheric_structure_by_layer.assign(
        {
            "gas_number_densities": gas_number_densities_by_layer_node,
            "hminus_number_densities": hminus_number_densities_by_layer_node,
        }
    )

    path_lengths_by_layer_in_cm: DataArrayWithDimensions[" pressure"] = (
        altitudes_by_level_to_path_lengths(altitudes_by_level_in_cm)
    )

    atmospheric_structure_by_layer["vertical_structure"] = (
        atmospheric_structure_by_layer["vertical_structure"].assign(
            {"path_lengths": path_lengths_by_layer_in_cm}
        )
    )

    return atmospheric_structure_by_layer


class DefaultObservableInputs(msgspec.Struct):
    distance_to_system: PositiveValue
    stellar_radius: PositiveValue
    distance_units: str
    radius_units: str


def build_observable_inputs_by_spectral_groups(
    observable_inputs: DefaultObservableInputs,
    spectral_groups: xr.DataArray,
    additional_attributes: AttrsType | None = None,
) -> xr.Dataset:
    distance_to_system_in_cm_as_xarray: DataArrayWithDimensions[""] = xr.DataArray(
        data=observable_inputs.distance_to_system,
        dims=set_dimensionless_quantity(),
        attrs={"units": observable_inputs.distance_units},
        name="distance_to_system",
    )

    stellar_radius_in_cm_as_xarray: DataArrayWithDimensions[""] = xr.DataArray(
        data=observable_inputs.stellar_radius,
        dims=set_dimensionless_quantity(),
        attrs={"units": observable_inputs.radius_units},
        name="stellar_radius",
    )

    observable_input_dataarrays: tuple[XarrayStructure, ...] = (
        convert_units(distance_to_system_in_cm_as_xarray, {"distance_to_system": "cm"}),
        convert_units(stellar_radius_in_cm_as_xarray, {"stellar_radius": "cm"}),
    )

    spectral_groups_in_cm: xr.DataArray = convert_units(
        spectral_groups, {"wavelength": "cm"}
    )

    additional_attributes: AttrsType = (
        additional_attributes if additional_attributes is not None else {}
    )

    observable_input_dataset: xr.Dataset = (
        xr.merge(observable_input_dataarrays)
        .assign_coords(wavelength=xr.as_variable(spectral_groups_in_cm.wavelength))
        .assign_coords(
            spectral_group=xr.as_variable(spectral_groups_in_cm.spectral_group)
        )
        .assign_attrs(**additional_attributes)
    )

    return observable_input_dataset


def build_forward_model(
    atmospheric_structure_by_layer: xr.DataTree,
    temperature_profile: DataArrayWithDimensions[" pressure"],
    crosssection_catalog: xr.Dataset,
    observable_inputs: xr.Dataset,
    crosssection_catalog_ready_to_use: bool = False,
    filler_species: str | None = "h2he",
    h2_filler_fraction: float | None = 0.83,
) -> xr.DataTree:
    observable_parameter_node: xr.DataTree = xr.DataTree(
        name="observable_parameters", dataset=observable_inputs
    )

    crosssection_catalog_with_wavelengths_in_cm = convert_units(
        crosssection_catalog, {"wavelength": "cm", "pressure": "barye"}
    )

    pressures_by_layer: DataArrayWithDimensions[" pressure"] = (
        atmospheric_structure_by_layer.vertical_structure.pressures_by_layer
    )

    temperatures_by_layer: DataArrayWithDimensions[" pressure"] = (
        atmospheric_structure_by_layer.vertical_structure.temperatures_by_layer
    )

    if crosssection_catalog_ready_to_use:
        crosssection_catalog_interpolated_to_model: DatasetWithDimensions[
            "wavelength pressure"
        ] = crosssection_catalog_with_wavelengths_in_cm

    else:
        species_present_in_model: Iterable[str] = (
            atmospheric_structure_by_layer.gas_number_densities.data_vars.keys()
        )

        crosssection_catalog_interpolated_to_model: DatasetWithDimensions[
            "wavelength pressure"
        ] = curate_gas_crosssection_catalog(
            crosssection_catalog=crosssection_catalog_with_wavelengths_in_cm,
            temperatures_by_layer=temperatures_by_layer,
            pressures_by_layer=pressures_by_layer,
            species_present_in_model=species_present_in_model,
        )

    if "hminus_number_densities" in atmospheric_structure_by_layer:
        h_minus_opacity_factors: DatasetWithDimensions[" pressure"] = (
            calculate_h_minus_opacity_factors(
                atmospheric_structure_by_layer["hminus_number_densities"].to_dataset(),
                atmospheric_structure_by_layer["gas_number_densities"].get(
                    filler_species
                ),
                h2_filler_fraction,
            )
        )

        h_minus_opacity_crosssections: DataArrayWithDimensions[
            "pressure wavelength"
        ] = (
            compile_anionic_opacity_crosssections(
                h_minus_opacity_factors,
                temperatures_by_layer,
                crosssection_catalog.wavelength,
            )
        ).assign_coords(
            wavelength=crosssection_catalog_with_wavelengths_in_cm.wavelength
        )

        crosssection_catalog_interpolated_to_model[filler_species] += (
            h_minus_opacity_crosssections
        )

    crosssection_catalog_node: xr.DataTree = xr.DataTree(
        name="crosssection_catalog",
        dataset=crosssection_catalog_interpolated_to_model,
    )

    reference_data_node: xr.DataTree = xr.DataTree(
        name="reference_data",
        children={"gas_crosssection_catalog": crosssection_catalog_node},
    )

    temperature_profile_node: xr.DataTree = xr.DataTree(
        name="temperature_profile_by_level",
        dataset=temperature_profile.to_dataset(name="temperature"),
    )

    atmospheric_model: xr.DataTree = xr.DataTree(
        name="atmospheric_model",
        children={
            "atmospheric_structure_by_layer": atmospheric_structure_by_layer,
            "temperature_profile_by_level": temperature_profile_node,
            "observable_parameters": observable_parameter_node,
            "reference_data": reference_data_node,
        },
    )

    return atmospheric_model


def compile_crosssection_catalog_for_forward_model(
    crosssection_catalog: xr.Dataset,
    atmospheric_structure_by_layer: xr.DataTree,
    crosssection_catalog_ready_to_use: bool = False,
    filler_species: str | None = "h2he",
    h2_filler_fraction: float | None = 0.83,
) -> xr.DataTree:
    crosssection_catalog_with_wavelengths_in_cm = convert_units(
        crosssection_catalog, {"wavelength": "cm", "pressure": "barye"}
    )

    pressures_by_layer: DataArrayWithDimensions[" pressure"] = (
        atmospheric_structure_by_layer.vertical_structure.pressures_by_layer
    )

    temperatures_by_layer: DataArrayWithDimensions[" pressure"] = (
        atmospheric_structure_by_layer.vertical_structure.temperatures_by_layer
    )

    if crosssection_catalog_ready_to_use:
        crosssection_catalog_interpolated_to_model: DatasetWithDimensions[
            "wavelength pressure"
        ] = crosssection_catalog_with_wavelengths_in_cm

    else:
        species_present_in_model: Iterable[str] = (
            atmospheric_structure_by_layer.gas_number_densities.data_vars.keys()
        )

        crosssection_catalog_interpolated_to_model: DatasetWithDimensions[
            "wavelength pressure"
        ] = curate_gas_crosssection_catalog(
            crosssection_catalog=crosssection_catalog_with_wavelengths_in_cm,
            temperatures_by_layer=temperatures_by_layer,
            pressures_by_layer=pressures_by_layer,
            species_present_in_model=species_present_in_model,
        )

    if "hminus_number_densities" in atmospheric_structure_by_layer:
        h_minus_opacity_factors: DatasetWithDimensions[" pressure"] = (
            calculate_h_minus_opacity_factors(
                atmospheric_structure_by_layer["hminus_number_densities"].to_dataset(),
                atmospheric_structure_by_layer["gas_number_densities"].get(
                    filler_species
                ),
                h2_filler_fraction,
            )
        )

        h_minus_opacity_crosssections: DataArrayWithDimensions[
            "pressure wavelength"
        ] = (
            compile_anionic_opacity_crosssections(
                h_minus_opacity_factors,
                temperatures_by_layer,
                crosssection_catalog.wavelength,
            )
        ).assign_coords(
            wavelength=crosssection_catalog_with_wavelengths_in_cm.wavelength
        )

        crosssection_catalog_interpolated_to_model[filler_species] += (
            h_minus_opacity_crosssections
        )

    crosssection_catalog_node: xr.DataTree = xr.DataTree(
        name="crosssection_catalog",
        dataset=crosssection_catalog_interpolated_to_model,
    )

    return crosssection_catalog_node


def calculate_constant_number_density_cloudy_emission_model_with_spectral_groups(
    forward_model_inputs: xr.DataTree, resampling_FWHM_fraction: float
) -> DataArrayWithDimensions[" wavelength"]:
    emission_fluxes: DataArrayWithDimensions[" wavelength"] = (
        calculate_observed_fluxes_with_constant_number_density_clouds_via_two_stream(
            forward_model_inputs=forward_model_inputs
        )
    )

    observable_parameters: xr.Dataset = forward_model_inputs[
        "observable_parameters"
    ].to_dataset()

    reference_model_wavelengths: DataArrayGroupBy = (
        observable_parameters.wavelength.groupby("spectral_group")
    )

    emission_fluxes_cut_to_data: DataArrayWithDimensions[" wavelength"] = (
        emission_fluxes.sel(
            wavelength=slice(
                observable_parameters.wavelength.min() - 1e-4,
                observable_parameters.wavelength.max() + 1e-4,
            )
        )
    )

    def resample_spectrum_per_group(
        spectral_group_wavelengths: DataArrayWithDimensions[" wavelength"],
        model_wavelengths: DataArrayWithDimensions[
            " wavelength"
        ] = emission_fluxes_cut_to_data.wavelength,
        model_fluxes: DataArrayWithDimensions[
            " wavelength"
        ] = emission_fluxes_cut_to_data,
        resampling_FWHM_fraction: float = resampling_FWHM_fraction,
    ) -> DataArrayWithDimensions[" wavelength"]:
        return resample_spectral_quantity_to_new_wavelengths(
            spectral_group_wavelengths,
            model_wavelengths,
            model_fluxes,
            FWHM=resampling_FWHM_fraction,
        )

    emission_fluxes_sampled_to_data: DataArrayWithDimensions[" wavelength"] = (
        (reference_model_wavelengths.map(resample_spectrum_per_group))
        .rename("resampled_emission_flux")
        .assign_attrs(**emission_fluxes.attrs)
    )

    return emission_fluxes_sampled_to_data
