import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import msgspec
import numpy as np
import xarray as xr
from jax import Array
from jax import numpy as jnp
from jaxtyping import Bool, Complex, Float
from nautilus import Prior
from scipy.stats import truncnorm

from potluck.common.basic_types import DatasetWithDimensions
from potluck.common.constants_and_conversions import MICRONS_TO_CM
from potluck.common.xarray_functional_wrappers import convert_units
from potluck.forward_model.model_builders.build_model_with_uniform_chemistry_jax import (
    DEEPER_TEMPERATURE_PARAMETER_NAMES,
    DEFAULT_LOG10_PRESSURE_NODES_IN_CGS,
    PHOTOSPHERIC_TEMPERATURE_PARAMETER_NAME,
    SHALLOWER_TEMPERATURE_PARAMETER_NAMES,
    TEMPERATURE_BUMP_PARAMETER_NAMES,
    FixedVerticalStructureInputs,
    generate_vertical_structure_model,
)
from potluck.forward_model.model_builders.build_model_with_uniform_chemistry_with_material_slab_clouds_jax import (
    CloudReferenceExtinctionInputs,
    generate_vertical_structure_model_with_clouds,
)
from potluck.forward_model.spectrum.bin import (
    LINE_SPREAD_VARIABLE_NAMES,
    check_for_line_spread_functions,
    make_line_spread_resampling_matrix_for_data,
)
from potluck.forward_model.spectrum.bin_jax import (
    make_resampling_matrix_by_spectral_group,
)
from potluck.forward_model.spectrum.convolve import (
    calculate_minimum_kernel_margin_in_standard_deviations,
    convert_resolving_power_to_FWHM_in_model_pixels,
)
from potluck.forward_model.spectrum.convolve_jax import make_convolution_kernel
from potluck.inference.model_statistics.flux_calibration_jax import (
    FLUX_CALIBRATION_FUNCTIONS_BY_FORM,
    BandFluxCalibrationInputs,
    FluxCalibrationForm,
)
from potluck.inference.retrieval.case_reference_model import (
    ModelInputs,
    build_model_from_inputs,
    load_gas_opacity_catalog,
    load_model_inputs,
)
from potluck.inference.retrieval.case_specification import (
    CaseSpecification,
    CloudSpecification,
)
from potluck.inference.retrieval.compile_jax_inputs_from_forward_model import (
    extract_cloud_static_inputs_from_datatree,
    extract_dynamic_inputs_from_datatree,
    extract_static_inputs_from_catalog,
    replace_catalog_filler_with_H2_collision_induced_absorption_tables,
)
from potluck.inference.retrieval.likelihood_jax import JAXLikelihood
from potluck.inference.retrieval.nautilus_retrieval_jax import (
    make_nautilus_likelihood,
    register_worker_likelihood,
    run_jax_nautilus_retrieval,
)
from potluck.inference.retrieval.parameters import ParameterSpecification
from potluck.physics.material.gases.molecular_metrics import (
    MOLECULAR_WEIGHTS,
    calculate_filler_molecular_weight_in_amu,
)
from potluck.physics.radiative_transfer.calculate_RT_jax import (
    JAXCloudStaticInputs,
    JAXDynamicInputs,
    JAXStaticInputs,
    evaluate_observed_fluxes_without_clouds,
)
from potluck.physics.temperature.models import PietteHD106906bTemperatureModelParameters

DEFAULT_SCALED_TEMPERATURE_INITIAL_VALUE: Final[float] = 0.5
TEMPERATURE_BUMP_PARAMETER_SETTINGS: Final[dict[str, tuple[float, float, float]]] = {
    "temperature_bump_increase": (0.0, 0.0, 1000.0),
    "temperature_bump_log10_pressure": (5.0, 2.0, 6.0),
    "temperature_bump_log10_pressure_width": (0.5, 0.15, 1.0),
}
DEFAULT_GAS_INITIAL_LOG_ABUNDANCE: Final[float] = -6.0

CLOUD_PARAMETER_DEFAULTS: Final[dict[str, tuple[float, float, float]]] = {
    "uniform_log_mixing_ratio": (-8.71, -25.0, -1.0),
    "top_log10_pressure": (5.34, 2.0, 7.5),
    "thickness_relative_to_remaining_pressures": (0.15, 0.0, 1.0),
    "log10_mean_particle_radius": (-5.84, -7.0, -2.0),
    # typo that needs fixing once I'm done with these runs; this is actually ln, not log10
    "log10_particle_distribution_standard_deviation": (0.23, 0.1, 1.0),
}

UNIT_OPTICAL_DEPTH_CLOUD_PARAMETER_DEFAULTS: Final[
    dict[str, tuple[float, float, float]]
] = {
    "log10_unit_optical_depth_pressure": (6.0, 2.0, 10.0),
    "top_pressure_fraction": (0.5, 0.001, 0.999),
    **{
        parameter_suffix: defaults
        for parameter_suffix, defaults in CLOUD_PARAMETER_DEFAULTS.items()
        if parameter_suffix not in ("uniform_log_mixing_ratio", "top_log10_pressure")
    },
}
CLOUD_PARAMETER_DEFAULTS_BY_DENSITY_PARAMETERIZATION: Final[
    dict[str, dict[str, tuple[float, float, float]]]
] = {
    "log10_mixing_ratio": CLOUD_PARAMETER_DEFAULTS,
    "log10_unit_optical_depth_pressure": UNIT_OPTICAL_DEPTH_CLOUD_PARAMETER_DEFAULTS,
}
AREAL_FILLING_FRACTION_DEFAULTS: Final[tuple[float, float, float]] = (0.29, 0.0, 1.0)

ERROR_INFLATION_PARAMETER_NAMES: Final[tuple[str, str]] = (
    "flux_scaled_error_inflation_factor",
    "log10_constant_error_inflation_term",
)

# Each form's parameters, in the order its calibration function unpacks them.
FLUX_CALIBRATION_PARAMETER_NAME_TEMPLATES_BY_FORM: Final[
    dict[FluxCalibrationForm, tuple[str, ...]]
] = {
    "constant": ("flux_calibration_{spectral_group}_band",),
    "linear_slope": (
        "flux_calibration_{spectral_group}_band",
        "flux_calibration_slope_{spectral_group}_band",
    ),
}

CLOUD_INDEX_KEYS_BY_PARAMETER_SUFFIX: Final[dict[str, str]] = {
    "uniform_log_mixing_ratio": "uniform_log_mixing_ratio",
    "top_log10_pressure": "cloud_top_log10_pressure",
    "thickness_relative_to_remaining_pressures": (
        "cloud_thickness_relative_to_remaining_pressures"
    ),
    "log10_mean_particle_radius": "cloud_log10_mean_particle_radius",
    "log10_particle_distribution_standard_deviation": (
        "cloud_log10_particle_distribution_standard_deviation"
    ),
    "log10_unit_optical_depth_pressure": "log10_unit_optical_depth_pressure",
    "top_pressure_fraction": "top_pressure_fraction",
}

PHOTOSPHERIC_NODE_INDEX: Final[int] = 5
TEMPERATURE_SMOOTHING_PARAMETER: Final[float] = 0.3


@dataclass(frozen=True)
class TemperatureProfileNodes:
    temperature_names: tuple[str, ...]
    log10_pressures_in_cgs: tuple[float, ...]
    smoothing_parameter: float


CASE_TEMPERATURE_PROFILE_NODES: Final[TemperatureProfileNodes] = (
    TemperatureProfileNodes(
        temperature_names=tuple(
            field.name
            for field in msgspec.structs.fields(
                PietteHD106906bTemperatureModelParameters
            )
        ),
        log10_pressures_in_cgs=DEFAULT_LOG10_PRESSURE_NODES_IN_CGS,
        smoothing_parameter=TEMPERATURE_SMOOTHING_PARAMETER,
    )
)


# TODO: docstring (no description yet).
def find_initial_value(
    case_specification: CaseSpecification,
    parameter_name: str,
    default_value: float | None = None,
) -> float:
    if parameter_name in case_specification.initial_values:
        return case_specification.initial_values[parameter_name]

    if default_value is None:
        raise ValueError(
            f"Case {case_specification.name!r} needs an initial value for "
            f"{parameter_name!r} in its initial_values table."
        )

    return default_value


# TODO: docstring (no description yet).
def build_atmospheric_parameter_specifications(
    case_specification: CaseSpecification,
) -> list[ParameterSpecification]:
    gravity_mean: float = case_specification.priors.log10_planet_gravity_mean
    gravity_standard_deviation: float = (
        case_specification.priors.log10_planet_gravity_standard_deviation
    )

    radius_mean: float | None = (
        case_specification.priors.planet_radius_relative_to_jupiter_mean
    )
    radius_standard_deviation: float | None = (
        case_specification.priors.planet_radius_relative_to_jupiter_standard_deviation
    )

    if (radius_mean is None) != (radius_standard_deviation is None):
        raise ValueError(
            "A normal radius prior needs both planet_radius_relative_to_jupiter_mean "
            "and planet_radius_relative_to_jupiter_standard_deviation."
        )

    radius_initial_value: float = find_initial_value(
        case_specification, "planet_radius_relative_to_jupiter"
    )

    truncation_in_standard_deviations: float = (
        case_specification.priors.gravity_and_radius_truncation_in_standard_deviations
    )

    radius_parameter_specification: ParameterSpecification = (
        ParameterSpecification(
            "planet_radius_relative_to_jupiter",
            radius_initial_value,
            0.5,
            5.0,
        )
        if radius_mean is None
        else ParameterSpecification(
            "planet_radius_relative_to_jupiter",
            radius_initial_value,
            max(
                radius_mean
                - truncation_in_standard_deviations * radius_standard_deviation,
                0.5,
            ),
            min(
                radius_mean
                + truncation_in_standard_deviations * radius_standard_deviation,
                5.0,
            ),
            prior_kind="normal",
            prior_mean=radius_mean,
            prior_standard_deviation=radius_standard_deviation,
        )
    )

    parameter_specifications: list[ParameterSpecification] = [
        radius_parameter_specification,
        ParameterSpecification(
            "log10_planet_gravity",
            find_initial_value(case_specification, "log10_planet_gravity"),
            gravity_mean
            - truncation_in_standard_deviations * gravity_standard_deviation,
            gravity_mean
            + truncation_in_standard_deviations * gravity_standard_deviation,
            prior_kind="normal",
            prior_mean=gravity_mean,
            prior_standard_deviation=gravity_standard_deviation,
        ),
        ParameterSpecification(
            PHOTOSPHERIC_TEMPERATURE_PARAMETER_NAME,
            find_initial_value(
                case_specification, PHOTOSPHERIC_TEMPERATURE_PARAMETER_NAME
            ),
            75.0,
            3975.0,
        ),
    ]

    parameter_specifications += [
        ParameterSpecification(
            scaled_temperature_name,
            find_initial_value(
                case_specification,
                scaled_temperature_name,
                DEFAULT_SCALED_TEMPERATURE_INITIAL_VALUE,
            ),
            0.0,
            1.0,
        )
        for scaled_temperature_name in (
            SHALLOWER_TEMPERATURE_PARAMETER_NAMES + DEEPER_TEMPERATURE_PARAMETER_NAMES
        )
    ]

    if case_specification.atmosphere.temperature_model_name == "monotonic_with_bump":
        parameter_specifications += [
            ParameterSpecification(
                bump_parameter_name,
                find_initial_value(
                    case_specification,
                    bump_parameter_name,
                    TEMPERATURE_BUMP_PARAMETER_SETTINGS[bump_parameter_name][0],
                ),
                *TEMPERATURE_BUMP_PARAMETER_SETTINGS[bump_parameter_name][1:],
            )
            for bump_parameter_name in TEMPERATURE_BUMP_PARAMETER_NAMES
        ]

    parameter_specifications += [
        ParameterSpecification(
            f"uniform_{gas_species}_log_abundance",
            find_initial_value(
                case_specification,
                f"uniform_{gas_species}_log_abundance",
                DEFAULT_GAS_INITIAL_LOG_ABUNDANCE,
            ),
            -12.0,
            -1.0,
        )
        for gas_species in case_specification.atmosphere.gas_species
    ]

    for cloud_specification in case_specification.clouds:
        cloud_parameter_defaults: dict[str, tuple[float, float, float]] = (
            find_cloud_parameter_defaults(cloud_specification)
        )
        unknown_parameter_suffixes: set[str] = set(
            cloud_specification.parameter_bounds
        ) - set(cloud_parameter_defaults)
        if unknown_parameter_suffixes:
            raise ValueError(
                f"The parameter_bounds of cloud {cloud_specification.species!r} name "
                f"{sorted(unknown_parameter_suffixes)}, which are not cloud parameters; "
                f"use any of {list(cloud_parameter_defaults)}."
            )

        for parameter_suffix, (
            default_initial_value,
            default_lower_bound,
            default_upper_bound,
        ) in cloud_parameter_defaults.items():
            parameter_name: str = (
                f"{cloud_specification.parameter_prefix}_{parameter_suffix}"
            )

            lower_bound, upper_bound = cloud_specification.parameter_bounds.get(
                parameter_suffix, (default_lower_bound, default_upper_bound)
            )
            if not lower_bound <= default_initial_value <= upper_bound:
                default_initial_value: float = 0.5 * (lower_bound + upper_bound)

            parameter_specifications.append(
                ParameterSpecification(
                    parameter_name,
                    find_initial_value(
                        case_specification, parameter_name, default_initial_value
                    ),
                    lower_bound,
                    upper_bound,
                )
            )

        if cloud_specification.areal_filling_fraction_parameter_name is not None:
            default_initial_value, lower_bound, upper_bound = (
                AREAL_FILLING_FRACTION_DEFAULTS
            )

            parameter_specifications.append(
                ParameterSpecification(
                    cloud_specification.areal_filling_fraction_parameter_name,
                    find_initial_value(
                        case_specification,
                        cloud_specification.areal_filling_fraction_parameter_name,
                        default_initial_value,
                    ),
                    lower_bound,
                    upper_bound,
                )
            )

    return parameter_specifications


# TODO: docstring (no description yet).
def find_flux_calibration_form(
    case_specification: CaseSpecification, spectral_group: str
) -> FluxCalibrationForm:
    flux_calibration_form: FluxCalibrationForm = (
        case_specification.data.flux_calibration_forms.get(spectral_group, "constant")
    )

    if (
        flux_calibration_form == "linear_slope"
        and spectral_group
        not in case_specification.priors.flux_calibration_slope_standard_deviations
    ):
        raise ValueError(
            f"Spectral group {spectral_group!r} has a linear-slope flux calibration, "
            "so the priors need its flux_calibration_slope_standard_deviations."
        )

    return flux_calibration_form


# TODO: docstring (no description yet).
def build_band_flux_calibration_inputs(
    case_specification: CaseSpecification,
    data_wavelengths_in_cm: Float[np.ndarray, " data_point"],
    data_spectral_groups: np.ndarray,
) -> list[BandFluxCalibrationInputs]:
    unknown_spectral_groups: set[str] = set(
        case_specification.data.flux_calibration_forms
    ) - set(case_specification.data.flux_calibration_spectral_groups)
    if unknown_spectral_groups:
        raise ValueError(
            f"The flux_calibration_forms name {sorted(unknown_spectral_groups)}, "
            "which are not in flux_calibration_spectral_groups."
        )

    band_flux_calibration_inputs: list[BandFluxCalibrationInputs] = []
    parameter_start_index: int = 0
    for spectral_group in case_specification.data.flux_calibration_spectral_groups:
        flux_calibration_form: FluxCalibrationForm = find_flux_calibration_form(
            case_specification, spectral_group
        )
        number_of_band_parameters: int = len(
            FLUX_CALIBRATION_PARAMETER_NAME_TEMPLATES_BY_FORM[flux_calibration_form]
        )

        in_spectral_group: Bool[np.ndarray, " data_point"] = (
            data_spectral_groups == spectral_group
        )
        band_wavelengths_in_cm: Float[np.ndarray, " band_data_point"] = (
            data_wavelengths_in_cm[in_spectral_group]
        )
        band_center_in_cm: float = 0.5 * (
            band_wavelengths_in_cm.min() + band_wavelengths_in_cm.max()
        )
        band_width_in_cm: float = (
            band_wavelengths_in_cm.max() - band_wavelengths_in_cm.min()
        )

        # Zero outside the band, and from -0.5 at the band's bluest data point to
        # +0.5 at its reddest, so a slope is a fractional change across the band.
        band_wavelength_coordinates: Float[np.ndarray, " data_point"] = np.where(
            in_spectral_group,
            (data_wavelengths_in_cm - band_center_in_cm) / band_width_in_cm,
            0.0,
        )

        band_flux_calibration_inputs.append(
            BandFluxCalibrationInputs(
                flux_calibration_mask=jnp.array(in_spectral_group.astype(np.float64)),
                band_wavelength_coordinates=jnp.array(band_wavelength_coordinates),
                flux_calibration_function=FLUX_CALIBRATION_FUNCTIONS_BY_FORM[
                    flux_calibration_form
                ],
                flux_calibration_parameter_slice=slice(
                    parameter_start_index,
                    parameter_start_index + number_of_band_parameters,
                ),
            )
        )
        parameter_start_index += number_of_band_parameters

    return band_flux_calibration_inputs


# TODO: docstring (no description yet).
def build_parameter_specifications(
    case_specification: CaseSpecification,
) -> tuple[list[ParameterSpecification], list[ParameterSpecification]]:
    atmospheric_parameter_specifications: list[ParameterSpecification] = (
        build_atmospheric_parameter_specifications(case_specification)
    )

    flux_scaled_parameter_name, constant_term_parameter_name = (
        ERROR_INFLATION_PARAMETER_NAMES
    )
    error_inflation_specifications: list[ParameterSpecification] = (
        [
            ParameterSpecification(
                flux_scaled_parameter_name,
                find_initial_value(case_specification, flux_scaled_parameter_name, 0.0),
                0.0,
                1.0,
            ),
            ParameterSpecification(
                constant_term_parameter_name,
                find_initial_value(
                    case_specification, constant_term_parameter_name, -22.0
                ),
                -26.0,
                -18.0,
            ),
        ]
        if case_specification.data.include_error_inflation
        else []
    )

    flux_calibration_specifications: list[ParameterSpecification] = []
    for spectral_group in case_specification.data.flux_calibration_spectral_groups:
        if spectral_group not in (
            case_specification.priors.flux_calibration_standard_deviations
        ) or spectral_group not in (
            case_specification.priors.flux_calibration_upper_bounds_in_standard_deviations
        ):
            raise ValueError(
                f"Spectral group {spectral_group!r} is flux-calibrated, so the priors "
                "need its flux_calibration_standard_deviations and "
                "flux_calibration_upper_bounds_in_standard_deviations."
            )

        calibration_standard_deviation: float = (
            case_specification.priors.flux_calibration_standard_deviations[
                spectral_group
            ]
        )
        upper_bound_in_standard_deviations: float = case_specification.priors.flux_calibration_upper_bounds_in_standard_deviations[
            spectral_group
        ]

        flux_calibration_specifications.append(
            ParameterSpecification(
                f"flux_calibration_{spectral_group}_band",
                find_initial_value(
                    case_specification, f"flux_calibration_{spectral_group}_band", 0.0
                ),
                -3 * calibration_standard_deviation,
                upper_bound_in_standard_deviations * calibration_standard_deviation,
                prior_kind="normal",
                prior_mean=0.0,
                prior_standard_deviation=calibration_standard_deviation,
            )
        )

        if find_flux_calibration_form(case_specification, spectral_group) == (
            "linear_slope"
        ):
            slope_standard_deviation: float = (
                case_specification.priors.flux_calibration_slope_standard_deviations[
                    spectral_group
                ]
            )
            _, slope_parameter_name_template = (
                FLUX_CALIBRATION_PARAMETER_NAME_TEMPLATES_BY_FORM["linear_slope"]
            )
            slope_parameter_name: str = slope_parameter_name_template.format(
                spectral_group=spectral_group
            )

            flux_calibration_specifications.append(
                ParameterSpecification(
                    slope_parameter_name,
                    find_initial_value(case_specification, slope_parameter_name, 0.0),
                    -3 * slope_standard_deviation,
                    3 * slope_standard_deviation,
                    prior_kind="normal",
                    prior_mean=0.0,
                    prior_standard_deviation=slope_standard_deviation,
                )
            )

    all_parameter_specifications: list[ParameterSpecification] = (
        atmospheric_parameter_specifications
        + error_inflation_specifications
        + flux_calibration_specifications
    )

    parameter_bounds: dict[str, tuple[float, float]] = (
        case_specification.priors.parameter_bounds
    )
    unknown_bounded_parameter_names: set[str] = set(parameter_bounds) - {
        parameter_specification.name
        for parameter_specification in all_parameter_specifications
    }
    if unknown_bounded_parameter_names:
        raise ValueError(
            f"The parameter_bounds name {sorted(unknown_bounded_parameter_names)}, "
            "which are not parameters of this case."
        )

    atmospheric_parameter_specifications: list[ParameterSpecification] = [
        bound_parameter_specification(parameter_specification, parameter_bounds)
        for parameter_specification in atmospheric_parameter_specifications
    ]
    all_parameter_specifications: list[ParameterSpecification] = [
        bound_parameter_specification(parameter_specification, parameter_bounds)
        for parameter_specification in all_parameter_specifications
    ]

    fixed_values: dict[str, float] = case_specification.priors.fixed_values
    unknown_fixed_parameter_names: set[str] = set(fixed_values) - {
        parameter_specification.name
        for parameter_specification in all_parameter_specifications
    }
    if unknown_fixed_parameter_names:
        raise ValueError(
            f"The fixed_values name {sorted(unknown_fixed_parameter_names)}, which are "
            "not parameters of this case."
        )

    atmospheric_parameter_specifications: list[ParameterSpecification] = [
        fix_parameter_specification(parameter_specification, fixed_values)
        for parameter_specification in atmospheric_parameter_specifications
    ]
    all_parameter_specifications: list[ParameterSpecification] = [
        fix_parameter_specification(parameter_specification, fixed_values)
        for parameter_specification in all_parameter_specifications
    ]

    return atmospheric_parameter_specifications, all_parameter_specifications


# TODO: docstring (no description yet).
def bound_parameter_specification(
    parameter_specification: ParameterSpecification,
    parameter_bounds: Mapping[str, tuple[float, float]],
) -> ParameterSpecification:
    if parameter_specification.name not in parameter_bounds:
        return parameter_specification

    lower_bound, upper_bound = parameter_bounds[parameter_specification.name]
    if not lower_bound < upper_bound:
        raise ValueError(
            f"The parameter_bounds of {parameter_specification.name!r} must have its "
            f"lower bound below its upper bound, not {lower_bound} and {upper_bound}."
        )
    if not lower_bound <= parameter_specification.initial_value <= upper_bound:
        raise ValueError(
            f"The initial value {parameter_specification.initial_value} of "
            f"{parameter_specification.name!r} is outside its parameter_bounds "
            f"({lower_bound}, {upper_bound}); set it in initial_values."
        )

    bounded_parameter_specification: ParameterSpecification = replace(
        parameter_specification,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )

    return bounded_parameter_specification


def fix_parameter_specification(
    parameter_specification: ParameterSpecification,
    fixed_values: Mapping[str, float],
) -> ParameterSpecification:
    if parameter_specification.name not in fixed_values:
        return parameter_specification

    fixed_value: float = fixed_values[parameter_specification.name]
    fixed_parameter_specification: ParameterSpecification = replace(
        parameter_specification,
        initial_value=fixed_value,
        lower_bound=fixed_value,
        upper_bound=fixed_value,
        prior_kind="fixed",
    )

    return fixed_parameter_specification


# TODO: docstring (no description yet).
def build_prior_from_parameter_specifications(
    parameter_specifications: Sequence[ParameterSpecification],
) -> Prior:
    prior: Prior = Prior()

    for parameter_specification in parameter_specifications:
        if parameter_specification.prior_kind == "fixed":
            prior.add_parameter(
                parameter_specification.name,
                dist=float(parameter_specification.initial_value),
            )
        elif parameter_specification.prior_kind == "normal":
            prior.add_parameter(
                parameter_specification.name,
                dist=truncnorm(
                    (
                        parameter_specification.lower_bound
                        - parameter_specification.prior_mean
                    )
                    / parameter_specification.prior_standard_deviation,
                    (
                        parameter_specification.upper_bound
                        - parameter_specification.prior_mean
                    )
                    / parameter_specification.prior_standard_deviation,
                    loc=parameter_specification.prior_mean,
                    scale=parameter_specification.prior_standard_deviation,
                ),
            )
        else:
            prior.add_parameter(
                parameter_specification.name,
                dist=(
                    parameter_specification.lower_bound,
                    parameter_specification.upper_bound,
                ),
            )

    return prior


# TODO: docstring (no description yet).
def find_cloud_parameter_defaults(
    cloud_specification: CloudSpecification,
) -> dict[str, tuple[float, float, float]]:
    if (
        cloud_specification.density_parameterization
        not in CLOUD_PARAMETER_DEFAULTS_BY_DENSITY_PARAMETERIZATION
    ):
        raise ValueError(
            f"Cloud {cloud_specification.species!r} has density_parameterization "
            f"{cloud_specification.density_parameterization!r}; use one of "
            f"{list(CLOUD_PARAMETER_DEFAULTS_BY_DENSITY_PARAMETERIZATION)}."
        )
    if (
        cloud_specification.density_parameterization
        == "log10_unit_optical_depth_pressure"
        and cloud_specification.reference_wavelength_in_microns is None
    ):
        raise ValueError(
            f"Cloud {cloud_specification.species!r} is placed by its unit-optical-depth "
            "pressure, so it needs reference_wavelength_in_microns."
        )

    cloud_parameter_defaults: dict[str, tuple[float, float, float]] = (
        CLOUD_PARAMETER_DEFAULTS_BY_DENSITY_PARAMETERIZATION[
            cloud_specification.density_parameterization
        ]
    )

    return cloud_parameter_defaults


# TODO: docstring (no description yet).
def build_cloud_reference_extinction_inputs(
    cloud_static_inputs: JAXCloudStaticInputs,
    cloud_specifications: Sequence[CloudSpecification],
) -> CloudReferenceExtinctionInputs:
    log_cloud_wavelengths: Float[np.ndarray, " cloud_wavelength"] = np.log(
        np.array(cloud_static_inputs.cloud_wavelengths_in_cm)
    )
    extinction_crosssections_by_species: Float[
        np.ndarray, "cloud_species particle_radius cloud_wavelength"
    ] = np.array(cloud_static_inputs.cloud_absorption_opacities) + np.array(
        cloud_static_inputs.cloud_scattering_opacities
    )

    extinction_crosssections_at_reference_wavelengths: Float[
        np.ndarray, "cloud_species particle_radius"
    ] = np.array(
        [
            [
                np.interp(
                    np.log(
                        cloud_specification.reference_wavelength_in_microns
                        * MICRONS_TO_CM
                    ),
                    log_cloud_wavelengths,
                    extinction_crosssections_at_radius,
                )
                for extinction_crosssections_at_radius in extinction_crosssections
            ]
            for cloud_specification, extinction_crosssections in zip(
                cloud_specifications, extinction_crosssections_by_species
            )
        ]
    )

    cloud_reference_extinction_inputs: CloudReferenceExtinctionInputs = (
        CloudReferenceExtinctionInputs(
            particle_radii_in_cm=jnp.array(cloud_static_inputs.particle_radii),
            particle_radius_bin_widths_in_cm=jnp.array(
                cloud_static_inputs.particle_radius_bin_widths
            ),
            extinction_crosssections_in_cm2=jnp.array(
                extinction_crosssections_at_reference_wavelengths
            ),
        )
    )

    return cloud_reference_extinction_inputs


# TODO: docstring (no description yet).
def compile_cloud_parameter_indices(
    cloud_specifications: Sequence[CloudSpecification],
    parameter_indices: Mapping[str, int],
) -> dict[str, dict[str, int]]:
    cloud_parameter_indices: dict[str, dict[str, int]] = {}

    for cloud_specification in cloud_specifications:
        indices_for_species: dict[str, int] = {
            CLOUD_INDEX_KEYS_BY_PARAMETER_SUFFIX[parameter_suffix]: parameter_indices[
                f"{cloud_specification.parameter_prefix}_{parameter_suffix}"
            ]
            for parameter_suffix in find_cloud_parameter_defaults(cloud_specification)
        }

        if cloud_specification.areal_filling_fraction_parameter_name is not None:
            indices_for_species["areal_filling_fraction"] = parameter_indices[
                cloud_specification.areal_filling_fraction_parameter_name
            ]

        cloud_parameter_indices[cloud_specification.species] = indices_for_species

    return cloud_parameter_indices


# TODO: docstring (no description yet).
def load_data_for_likelihood(
    data_filepath: Path,
) -> DatasetWithDimensions[" wavelength"]:
    data: DatasetWithDimensions[" wavelength"] = xr.open_dataset(
        data_filepath, engine="h5netcdf"
    ).load()

    data_in_cgs: DatasetWithDimensions[" wavelength"] = convert_units(
        data, {"wavelength": "cm"}
    )

    return data_in_cgs


# TODO: docstring (no description yet).
def build_jax_likelihood_from_case(
    case_directory: Path,
    case_specification: CaseSpecification,
    model_inputs_filepath: Path,
) -> tuple[JAXLikelihood, str]:
    print(f"Loading model inputs from {model_inputs_filepath}")
    model_inputs: ModelInputs = load_model_inputs(model_inputs_filepath)

    data_filepath: Path = case_directory / case_specification.data.data_filename
    model_inputs.reference_data["reference_wavelength_filename"] = str(data_filepath)

    save_name: str = (
        f"{model_inputs.metadata['model_ID']}_{model_inputs.metadata['run_date']}"
    )

    print("\nBuilding reference forward model...")
    start_time: float = time.time()
    reference_forward_model: xr.DataTree = build_model_from_inputs(
        model_inputs, case_directory, case_specification
    )
    print(f"  Built in {time.time() - start_time:.2f}s")

    species_order: list[str] = sorted(
        reference_forward_model["atmospheric_structure_by_layer"][
            "gas_number_densities"
        ].data_vars.keys()
    )
    filler_species: str = model_inputs.gas_chemistry.filler_species

    gas_opacity_catalog: DatasetWithDimensions["pressure temperature wavelength"] = (
        load_gas_opacity_catalog(case_specification)
    )
    static_inputs: JAXStaticInputs = replace(
        extract_static_inputs_from_catalog(
            crosssection_catalog=gas_opacity_catalog,
            species_order=species_order,
            filler_species=filler_species,
            h2_filler_fraction=case_specification.atmosphere.h2_filler_fraction,
        ),
        emission_solver_name=case_specification.radiative_transfer.emission_solver,
    )
    print(f"  Emission solver: {static_inputs.emission_solver_name}")
    h2_filler_fraction: float = static_inputs.h2_filler_fraction

    collision_induced_absorption_filename: str | None = (
        case_specification.data.H2_collision_induced_absorption_filename
    )
    catalog_h2_filler_fraction: float | None = gas_opacity_catalog[
        filler_species
    ].attrs.get("H2_volume_mixing_ratio")
    if (
        collision_induced_absorption_filename is None
        and catalog_h2_filler_fraction is not None
        and not np.isclose(catalog_h2_filler_fraction, h2_filler_fraction)
    ):
        raise ValueError(
            f"The catalog's {filler_species} has an H2 fraction of "
            f"{catalog_h2_filler_fraction}, not {h2_filler_fraction}; set "
            "H2_collision_induced_absorption_filename to use another H2 fraction."
        )

    reference_dynamic_inputs: JAXDynamicInputs = extract_dynamic_inputs_from_datatree(
        forward_model_inputs=reference_forward_model,
        species_order=species_order,
        filler_species=filler_species,
    )

    cloud_static_inputs: JAXCloudStaticInputs | None = (
        extract_cloud_static_inputs_from_datatree(
            forward_model_inputs=reference_forward_model,
            cloud_species_order=[
                cloud_specification.species
                for cloud_specification in case_specification.clouds
            ],
        )
        if case_specification.clouds
        else None
    )

    reference_fluxes: Float[np.ndarray, " wavelength"] = (
        evaluate_observed_fluxes_without_clouds(static_inputs, reference_dynamic_inputs)
    )
    finite_flux_mask: Bool[np.ndarray, " wavelength"] = np.isfinite(reference_fluxes)
    model_wavelengths_in_cm: Float[np.ndarray, " wavelength"] = np.array(
        static_inputs.wavelengths_in_cm
    )[finite_flux_mask]
    print(
        f"  High-res: {len(model_wavelengths_in_cm)} finite wavelengths "
        f"out of {len(reference_fluxes)}"
    )

    static_inputs_on_finite_wavelengths: JAXStaticInputs = replace(
        static_inputs,
        crosssection_catalog=static_inputs.crosssection_catalog[
            :, finite_flux_mask, :, :
        ],
        wavelengths_in_cm=jnp.array(model_wavelengths_in_cm),
    )
    if collision_induced_absorption_filename is not None:
        collision_induced_absorption_filepath: Path = (
            Path(case_specification.data.gas_opacity_catalog_directory)
            / collision_induced_absorption_filename
        )
        print(
            "  H2-H2 and H2-He collision-induced absorption from "
            f"{collision_induced_absorption_filepath}, at an H2 fraction of "
            f"{h2_filler_fraction:g}"
        )
        static_inputs_on_finite_wavelengths = (
            replace_catalog_filler_with_H2_collision_induced_absorption_tables(
                static_inputs_on_finite_wavelengths,
                collision_induced_absorption_filepath,
            )
        )

    data: DatasetWithDimensions[" wavelength"] = load_data_for_likelihood(data_filepath)
    data_wavelengths_in_cm: Float[np.ndarray, " data_point"] = np.array(
        data.wavelength.values, dtype=np.float64
    )
    data_fluxes: Float[np.ndarray, " data_point"] = np.array(
        data.emission_flux.values, dtype=np.float64
    )
    data_errors: Float[np.ndarray, " data_point"] = np.array(
        data.emission_flux_uncertainty.values, dtype=np.float64
    )
    print(f"  Data: {len(data_wavelengths_in_cm)} wavelengths")

    band_flux_calibration_inputs: list[BandFluxCalibrationInputs] | None = (
        build_band_flux_calibration_inputs(
            case_specification,
            data_wavelengths_in_cm,
            np.array(data.spectral_group.values),
        )
        if case_specification.data.flux_calibration_spectral_groups
        else None
    )

    resolving_power: float | None = case_specification.data.resolving_power
    resampling_kernel: Complex[Array, " wavelength"] | None

    if resolving_power is None:
        if not check_for_line_spread_functions(data):
            raise ValueError(
                "The case specification has no data.resolving_power, so the data file "
                f"must carry {', '.join(LINE_SPREAD_VARIABLE_NAMES)}."
            )

        resampling_matrix: Float[Array, "data_point wavelength"] = jnp.array(
            make_line_spread_resampling_matrix_for_data(model_wavelengths_in_cm, data)
        )
        resampling_kernel = None
        print(
            "  Resampling: each data point's line-spread function (R "
            f"{float(data.line_spread_resolving_power.min()):.0f}-"
            f"{float(data.line_spread_resolving_power.max()):.0f}) and bin, from the "
            "data file"
        )

    else:
        resampling_matrix: Float[Array, "data_point wavelength"] = jnp.array(
            make_resampling_matrix_by_spectral_group(
                model_wavelengths_in_cm,
                data_wavelengths_in_cm,
                np.array(data.spectral_group.values),
            )
        )

        resampling_FWHM_in_model_pixels: float = (
            convert_resolving_power_to_FWHM_in_model_pixels(
                model_wavelengths_in_cm, resolving_power
            )
        )
        minimum_kernel_margin_in_standard_deviations: float = (
            calculate_minimum_kernel_margin_in_standard_deviations(
                model_wavelengths_in_cm, data_wavelengths_in_cm, resolving_power
            )
        )
        print(
            f"  Resampling kernel: R = {resolving_power:g}, "
            f"FWHM = {resampling_FWHM_in_model_pixels:.2f} model pixels; data are at "
            f"least {minimum_kernel_margin_in_standard_deviations:.1f} kernel sigma "
            "inside the finest part of the model grid"
        )
        if minimum_kernel_margin_in_standard_deviations < 5:
            print(
                "  Warning: the kernel reaches past the finest part of the model grid, "
                "so it is not a constant-R line-spread function near the data edges."
            )

        resampling_kernel: Complex[Array, " wavelength"] = jnp.array(
            make_convolution_kernel(
                model_wavelengths_in_cm, FWHM=resampling_FWHM_in_model_pixels
            )
        )

    fixed_vertical_structure_inputs: FixedVerticalStructureInputs = (
        FixedVerticalStructureInputs(
            log_pressures_by_level=jnp.array(
                np.log10(np.array(reference_dynamic_inputs.pressures_by_level))
            ),
            pressures_by_level=jnp.array(reference_dynamic_inputs.pressures_by_level),
            pressures_by_layer=jnp.array(reference_dynamic_inputs.pressures_by_layer),
            log_pressures_by_layer=jnp.array(
                np.log10(np.array(reference_dynamic_inputs.pressures_by_layer))
            ),
            log_pressure_nodes=jnp.array(np.array(DEFAULT_LOG10_PRESSURE_NODES_IN_CGS)),
            lower_temperature_bound=float(
                model_inputs.temperature_profile.model_inputs.lower_temperature_bound
            ),
            upper_temperature_bound=float(
                model_inputs.temperature_profile.model_inputs.upper_temperature_bound
            ),
            photospheric_index=PHOTOSPHERIC_NODE_INDEX,
            smoothing_parameter=TEMPERATURE_SMOOTHING_PARAMETER,
            species_molecular_weights_in_amu=jnp.array(
                np.array(
                    [
                        calculate_filler_molecular_weight_in_amu(h2_filler_fraction)
                        if species == filler_species and filler_species == "h2he"
                        else MOLECULAR_WEIGHTS[species]
                        for species in species_order
                    ]
                )
            ),
            filler_molecular_weight_in_amu=(
                calculate_filler_molecular_weight_in_amu(h2_filler_fraction)
                if filler_species == "h2he"
                else MOLECULAR_WEIGHTS[filler_species]
            ),
            filler_species=filler_species,
            h2_filler_fraction=h2_filler_fraction,
            distance_to_system_in_cm=float(
                np.array(reference_dynamic_inputs.distance_to_system_in_cm)
            ),
            temperature_model_name=case_specification.atmosphere.temperature_model_name,
            maximum_temperature_node_step=(
                case_specification.atmosphere.maximum_temperature_node_step
            ),
            species_order=species_order,
        )
    )

    atmospheric_parameter_specifications, all_parameter_specifications = (
        build_parameter_specifications(case_specification)
    )
    parameter_indices: dict[str, int] = {
        parameter_specification.name: parameter_index
        for parameter_index, parameter_specification in enumerate(
            atmospheric_parameter_specifications
        )
    }

    sodium_index: int | None = (
        species_order.index("na") if "na" in species_order else None
    )
    potassium_index: int | None = (
        species_order.index("k") if "k" in species_order else None
    )

    vertical_structure_model: Callable = (
        generate_vertical_structure_model_with_clouds(
            fixed_vertical_structure_inputs=fixed_vertical_structure_inputs,
            parameter_indices=parameter_indices,
            cloud_parameter_indices=compile_cloud_parameter_indices(
                case_specification.clouds, parameter_indices
            ),
            sodium_index=sodium_index,
            potassium_index=potassium_index,
            cloud_reference_extinction_inputs=(
                build_cloud_reference_extinction_inputs(
                    cloud_static_inputs, case_specification.clouds
                )
                if any(
                    cloud_specification.density_parameterization
                    == "log10_unit_optical_depth_pressure"
                    for cloud_specification in case_specification.clouds
                )
                else None
            ),
        )
        if case_specification.clouds
        else generate_vertical_structure_model(
            fixed_vertical_structure_inputs=fixed_vertical_structure_inputs,
            parameter_indices=parameter_indices,
            species_names=species_order,
            sodium_index=sodium_index,
            potassium_index=potassium_index,
        )
    )

    print("\nBuilding JAXLikelihood")
    start_time: float = time.time()
    jax_likelihood: JAXLikelihood = JAXLikelihood(
        parameter_specifications=all_parameter_specifications,
        vertical_structure_model=vertical_structure_model,
        static_inputs=static_inputs_on_finite_wavelengths,
        data_fluxes=data_fluxes,
        data_errors=data_errors,
        pressures_by_level=reference_dynamic_inputs.pressures_by_level,
        pressures_by_layer=reference_dynamic_inputs.pressures_by_layer,
        distance_to_system_in_cm=reference_dynamic_inputs.distance_to_system_in_cm,
        number_of_atmospheric_parameters=len(atmospheric_parameter_specifications),
        resampling_matrix=resampling_matrix,
        resampling_kernel=resampling_kernel,
        cloud_static_inputs=cloud_static_inputs,
        band_flux_calibration_inputs=band_flux_calibration_inputs,
        include_error_inflation=case_specification.data.include_error_inflation,
        gas_parameter_names=[
            f"uniform_{gas_species}_log_abundance"
            for gas_species in case_specification.atmosphere.gas_species
        ],
        gas_species_order=species_order,
    )
    print(f"  Init (JIT warmup): {time.time() - start_time:.2f}s")

    return jax_likelihood, save_name


# TODO: docstring (no description yet).
def initialize_worker_likelihood(
    build_jax_likelihood: Callable[[], tuple[JAXLikelihood, str]],
) -> None:
    worker_rank: int = int(os.environ.get("SLURM_PROCID", -1))
    print(f"[worker {worker_rank}] building JAX likelihood...", flush=True)

    start_time: float = time.time()
    jax_likelihood, _ = build_jax_likelihood()

    register_worker_likelihood(
        make_nautilus_likelihood(
            jax_likelihood=jax_likelihood,
            lower_bounds=jax_likelihood.lower_bounds,
            upper_bounds=jax_likelihood.upper_bounds,
        )
    )
    print(
        f"[worker {worker_rank}] likelihood ready in {time.time() - start_time:.1f}s",
        flush=True,
    )


# TODO: docstring (no description yet).
def run_jax_retrieval_from_case(
    case_directory: Path,
    case_specification: CaseSpecification,
    build_jax_likelihood: Callable[[], tuple[JAXLikelihood, str]],
    worker_initializer: Callable[[], None],
) -> None:
    jax_likelihood, save_name = build_jax_likelihood()

    log_likelihood, effective_temperature, C_to_O_ratio, metallicity = (
        jax_likelihood.evaluate_log_likelihood_with_blobs(jax_likelihood.initial_values)
    )
    print("\nSanity check at the initial parameters:")
    print(f"  {log_likelihood=:.4f}, {effective_temperature=:.2f} K")
    print(f"  {C_to_O_ratio=:.4f}, {metallicity=:.4f}")

    _, all_parameter_specifications = build_parameter_specifications(case_specification)
    prior: Prior = build_prior_from_parameter_specifications(
        all_parameter_specifications
    )
    print(f"\nPrior has {len(prior.keys)} parameters")

    output_directory: Path = Path(
        os.environ.get("RETRIEVAL_OUTDIR", str(case_directory))
    )
    output_directory.mkdir(parents=True, exist_ok=True)

    checkpoint_filepath: Path = output_directory / f"{save_name}_nautilus.hdf5"
    resume: bool = checkpoint_filepath.exists()
    if not resume:
        print(f"No checkpoint at {checkpoint_filepath}, starting fresh run.")

    results_dataset, evidence = run_jax_nautilus_retrieval(
        jax_likelihood=jax_likelihood,
        prior=prior,
        save_name=save_name,
        output_dir=output_directory,
        n_live=case_specification.sampler.n_live,
        n_networks=case_specification.sampler.n_networks,
        resume=resume,
        discard_exploration=case_specification.sampler.discard_exploration,
        worker_initializer=worker_initializer,
    )

    print(f"\nRetrieval complete: {save_name}")
    print(f"  log_z = {evidence:.4f}, {results_dataset.sizes['sample']} samples")
