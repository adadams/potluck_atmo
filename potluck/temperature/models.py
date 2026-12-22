import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent.parent))
import numpy as np
from jaxtyping import Float
from msgspec.structs import asdict, astuple
from scipy.interpolate import PchipInterpolator as monotonic_interpolation
from scipy.ndimage import gaussian_filter1d as gaussian_smoothing

from potluck.basic_types import (
    NormalizedValue,
    PositiveValue,
    TemperatureValue,
)
from potluck.temperature.protocols import (
    TemperatureModel,
    TemperatureModelArguments,
    TemperatureModelInputs,
    TemperatureModelParameters,
    TemperatureModelSamples,
)


class TemperatureBounds(TemperatureModelInputs):
    lower_temperature_bound: TemperatureValue
    upper_temperature_bound: TemperatureValue


class PietteTemperatureModelSamples(TemperatureModelSamples):
    photospheric_temperature_3bar: TemperatureValue
    scaled_temperature_1bar: NormalizedValue
    scaled_temperature_0p1bar: NormalizedValue
    scaled_temperature_0p01bar: NormalizedValue
    scaled_temperature_0p001bar: NormalizedValue
    scaled_temperature_0p0001bar: NormalizedValue
    scaled_temperature_10bar: NormalizedValue
    scaled_temperature_30bar: NormalizedValue
    scaled_temperature_100bar: NormalizedValue
    scaled_temperature_300bar: NormalizedValue


class PietteRossTemperatureModelSamples(TemperatureModelSamples):
    photospheric_temperature_3bar: TemperatureValue
    scaled_temperature_1bar: NormalizedValue
    scaled_temperature_0p1bar: NormalizedValue
    scaled_temperature_0p01bar: NormalizedValue
    scaled_temperature_0p001bar: NormalizedValue
    scaled_temperature_10bar: NormalizedValue
    scaled_temperature_30bar: NormalizedValue
    scaled_temperature_100bar: NormalizedValue


class PietteHD106906bTemperatureModelSamples(TemperatureModelSamples):
    photospheric_temperature_3bar: TemperatureValue
    scaled_temperature_1bar: NormalizedValue
    scaled_temperature_0p1bar: NormalizedValue
    scaled_temperature_0p01bar: NormalizedValue
    scaled_temperature_0p001bar: NormalizedValue
    scaled_temperature_0p0001bar: NormalizedValue
    scaled_temperature_10bar: NormalizedValue
    scaled_temperature_30bar: NormalizedValue
    scaled_temperature_100bar: NormalizedValue


# @njit
def create_monotonic_temperature_nodes_from_samples(
    photospheric_temperature_3bar: TemperatureValue,
    scaled_temperature_1bar: NormalizedValue,
    scaled_temperature_0p1bar: NormalizedValue,
    scaled_temperature_0p01bar: NormalizedValue,
    scaled_temperature_0p001bar: NormalizedValue,
    scaled_temperature_0p0001bar: NormalizedValue,
    scaled_temperature_10bar: NormalizedValue,
    scaled_temperature_30bar: NormalizedValue,
    scaled_temperature_100bar: NormalizedValue,
    scaled_temperature_300bar: NormalizedValue,
    lower_temperature_bound: TemperatureValue,  # TODO: check comment. usually fixed, set by e.g. opacity temperature range
    upper_temperature_bound: TemperatureValue,  # TODO: check comment. usually fixed, set by e.g. opacity temperature range
) -> Float[np.ndarray, " node *shape"]:
    """
    Enforces a temperature profile that does not decrease with increasing pressure.
    """

    number_of_pressure_nodes: int = 10
    photospheric_index: int = 5

    proportions_shallower: Float[np.ndarray, " shallower_node *shape"] = np.array(
        [
            scaled_temperature_1bar,
            scaled_temperature_0p1bar,
            scaled_temperature_0p01bar,
            scaled_temperature_0p001bar,
            scaled_temperature_0p0001bar,
        ]
    )
    proportions_deeper: Float[np.ndarray, " deeper_node *shape"] = np.array(
        [
            scaled_temperature_10bar,
            scaled_temperature_30bar,
            scaled_temperature_100bar,
            scaled_temperature_300bar,
        ]
    )

    temperatures: Float[np.ndarray, " node *shape"] = np.empty(
        (
            number_of_pressure_nodes,
            *np.shape(photospheric_temperature_3bar),
        ),
        dtype=np.float64,
    )

    # TODO: check comment. Back out the physical temperature at 3 bars, which is the fiducial photosphere,
    # given its fractional position between the lower and upper bound of the valid temperatures.
    temperatures[photospheric_index] = photospheric_temperature_3bar

    current_temperature: TemperatureValue = photospheric_temperature_3bar
    remaining_shallower_range: TemperatureValue = (
        current_temperature - lower_temperature_bound
    )

    # TODO: check comment. Sample from the photospheric temperature to the top of the (model) atmosphere
    for i in range(photospheric_index - 1, -1, -1):
        proportion: NormalizedValue = proportions_shallower[photospheric_index - 1 - i]
        decrement: TemperatureValue = np.where(
            remaining_shallower_range > 0, proportion * remaining_shallower_range, 0
        )
        remaining_shallower_range -= decrement

        temperatures[i] = current_temperature - decrement

        current_temperature: TemperatureValue = temperatures[i]

    # TODO: check comment. Sample from the photospheric temperature to the bottom of the (model) atmosphere
    current_temperature: TemperatureValue = photospheric_temperature_3bar
    remaining_upward_range: TemperatureValue = (
        upper_temperature_bound - current_temperature
    )

    for i in range(photospheric_index + 1, number_of_pressure_nodes):
        proportion: NormalizedValue = proportions_deeper[i - (photospheric_index + 1)]
        increment: TemperatureValue = np.where(
            remaining_upward_range > 0, proportion * remaining_upward_range, 0
        )
        remaining_upward_range -= increment

        temperatures[i] = current_temperature + increment

        current_temperature: TemperatureValue = temperatures[i]

    return temperatures


def create_monotonic_temperature_nodes_from_Ross_samples(
    photospheric_temperature_3bar: TemperatureValue,
    scaled_temperature_1bar: NormalizedValue,
    scaled_temperature_0p1bar: NormalizedValue,
    scaled_temperature_0p01bar: NormalizedValue,
    scaled_temperature_0p001bar: NormalizedValue,
    scaled_temperature_10bar: NormalizedValue,
    scaled_temperature_30bar: NormalizedValue,
    scaled_temperature_100bar: NormalizedValue,
    lower_temperature_bound: TemperatureValue,  # TODO: check comment. usually fixed, set by e.g. opacity temperature range
    upper_temperature_bound: TemperatureValue,  # TODO: check comment. usually fixed, set by e.g. opacity temperature range
) -> Float[np.ndarray, " node *shape"]:
    """
    Enforces a temperature profile that does not decrease with increasing pressure.
    """

    number_of_pressure_nodes: int = 8
    photospheric_index: int = 4

    proportions_shallower: Float[np.ndarray, " shallower_node *shape"] = np.array(
        [
            scaled_temperature_1bar,
            scaled_temperature_0p1bar,
            scaled_temperature_0p01bar,
            scaled_temperature_0p001bar,
        ]
    )
    proportions_deeper: Float[np.ndarray, " deeper_node *shape"] = np.array(
        [scaled_temperature_10bar, scaled_temperature_30bar, scaled_temperature_100bar]
    )

    temperatures: Float[np.ndarray, " node *shape"] = np.empty(
        (
            number_of_pressure_nodes,
            *np.shape(photospheric_temperature_3bar),
        ),
        dtype=np.float64,
    )

    # TODO: check comment. Back out the physical temperature at 3 bars, which is the fiducial photosphere,
    # given its fractional position between the lower and upper bound of the valid temperatures.
    temperatures[photospheric_index] = photospheric_temperature_3bar

    current_temperature: TemperatureValue = photospheric_temperature_3bar
    remaining_shallower_range: TemperatureValue = (
        current_temperature - lower_temperature_bound
    )

    # TODO: check comment. Sample from the photospheric temperature to the top of the (model) atmosphere
    for i in range(photospheric_index - 1, -1, -1):
        proportion: NormalizedValue = proportions_shallower[photospheric_index - 1 - i]
        decrement: TemperatureValue = np.where(
            remaining_shallower_range > 0, proportion * remaining_shallower_range, 0
        )
        remaining_shallower_range -= decrement

        temperatures[i] = current_temperature - decrement

        current_temperature: TemperatureValue = temperatures[i]

    # TODO: check comment. Sample from the photospheric temperature to the bottom of the (model) atmosphere
    current_temperature: TemperatureValue = photospheric_temperature_3bar
    remaining_upward_range: TemperatureValue = (
        upper_temperature_bound - current_temperature
    )

    for i in range(photospheric_index + 1, number_of_pressure_nodes):
        proportion: NormalizedValue = proportions_deeper[i - (photospheric_index + 1)]
        increment: TemperatureValue = np.where(
            remaining_upward_range > 0, proportion * remaining_upward_range, 0
        )
        remaining_upward_range -= increment

        temperatures[i] = current_temperature + increment

        current_temperature: TemperatureValue = temperatures[i]

    return temperatures


def create_monotonic_temperature_nodes_from_HD106906b_samples(
    photospheric_temperature_3bar: TemperatureValue,
    scaled_temperature_1bar: NormalizedValue,
    scaled_temperature_0p1bar: NormalizedValue,
    scaled_temperature_0p01bar: NormalizedValue,
    scaled_temperature_0p001bar: NormalizedValue,
    scaled_temperature_0p0001bar: NormalizedValue,
    scaled_temperature_10bar: NormalizedValue,
    scaled_temperature_30bar: NormalizedValue,
    scaled_temperature_100bar: NormalizedValue,
    lower_temperature_bound: TemperatureValue,  # TODO: check comment. usually fixed, set by e.g. opacity temperature range
    upper_temperature_bound: TemperatureValue,  # TODO: check comment. usually fixed, set by e.g. opacity temperature range
) -> Float[np.ndarray, " node *shape"]:
    """
    Enforces a temperature profile that does not decrease with increasing pressure.
    """

    number_of_pressure_nodes: int = 9
    photospheric_index: int = 5

    proportions_shallower: Float[np.ndarray, " shallower_node *shape"] = np.array(
        [
            scaled_temperature_1bar,
            scaled_temperature_0p1bar,
            scaled_temperature_0p01bar,
            scaled_temperature_0p001bar,
            scaled_temperature_0p0001bar,
        ]
    )
    proportions_deeper: Float[np.ndarray, " deeper_node *shape"] = np.array(
        [scaled_temperature_10bar, scaled_temperature_30bar, scaled_temperature_100bar]
    )

    temperatures: Float[np.ndarray, " node *shape"] = np.empty(
        (
            number_of_pressure_nodes,
            *np.shape(photospheric_temperature_3bar),
        ),
        dtype=np.float64,
    )

    # TODO: check comment. Back out the physical temperature at 3 bars, which is the fiducial photosphere,
    # given its fractional position between the lower and upper bound of the valid temperatures.
    temperatures[photospheric_index] = photospheric_temperature_3bar

    current_temperature: TemperatureValue = photospheric_temperature_3bar
    remaining_shallower_range: TemperatureValue = (
        current_temperature - lower_temperature_bound
    )

    # TODO: check comment. Sample from the photospheric temperature to the top of the (model) atmosphere
    for i in range(photospheric_index - 1, -1, -1):
        proportion: NormalizedValue = proportions_shallower[photospheric_index - 1 - i]
        decrement: TemperatureValue = np.where(
            remaining_shallower_range > 0, proportion * remaining_shallower_range, 0
        )
        remaining_shallower_range -= decrement

        temperatures[i] = current_temperature - decrement

        current_temperature: TemperatureValue = temperatures[i]

    # TODO: check comment. Sample from the photospheric temperature to the bottom of the (model) atmosphere
    current_temperature: TemperatureValue = photospheric_temperature_3bar
    remaining_upward_range: TemperatureValue = (
        upper_temperature_bound - current_temperature
    )

    for i in range(photospheric_index + 1, number_of_pressure_nodes):
        proportion: NormalizedValue = proportions_deeper[i - (photospheric_index + 1)]
        increment: TemperatureValue = np.where(
            remaining_upward_range > 0, proportion * remaining_upward_range, 0
        )
        remaining_upward_range -= increment

        temperatures[i] = current_temperature + increment

        current_temperature: TemperatureValue = temperatures[i]

    return temperatures


def create_free_temperature_nodes_from_samples(
    photospheric_temperature_3bar: TemperatureValue,
    scaled_temperature_1bar: NormalizedValue,
    scaled_temperature_0p1bar: NormalizedValue,
    scaled_temperature_0p01bar: NormalizedValue,
    scaled_temperature_0p001bar: NormalizedValue,
    scaled_temperature_0p0001bar: NormalizedValue,
    scaled_temperature_10bar: NormalizedValue,
    scaled_temperature_30bar: NormalizedValue,
    scaled_temperature_100bar: NormalizedValue,
    lower_temperature_bound: TemperatureValue,
    upper_temperature_bound: TemperatureValue,
    maximum_node_step: TemperatureValue = 600.0,
) -> Float[np.ndarray, " node *shape"]:
    number_of_pressure_nodes: int = 9
    photospheric_index: int = 5

    proportions_shallower: Float[np.ndarray, " shallower_node *shape"] = np.array(
        [
            scaled_temperature_1bar,
            scaled_temperature_0p1bar,
            scaled_temperature_0p01bar,
            scaled_temperature_0p001bar,
            scaled_temperature_0p0001bar,
        ]
    )
    proportions_deeper: Float[np.ndarray, " deeper_node *shape"] = np.array(
        [scaled_temperature_10bar, scaled_temperature_30bar, scaled_temperature_100bar]
    )

    temperatures: Float[np.ndarray, " node *shape"] = np.empty(
        (number_of_pressure_nodes, *np.shape(photospheric_temperature_3bar)),
        dtype=np.float64,
    )
    temperatures[photospheric_index] = photospheric_temperature_3bar

    current_temperature: TemperatureValue = photospheric_temperature_3bar
    for node_index in range(photospheric_index - 1, -1, -1):
        proportion: NormalizedValue = proportions_shallower[
            photospheric_index - 1 - node_index
        ]
        temperature_step: TemperatureValue = (
            2.0 * proportion - 1.0
        ) * maximum_node_step

        current_temperature: TemperatureValue = np.clip(
            current_temperature - temperature_step,
            lower_temperature_bound,
            upper_temperature_bound,
        )
        temperatures[node_index] = current_temperature

    current_temperature: TemperatureValue = photospheric_temperature_3bar
    remaining_upward_range: TemperatureValue = (
        upper_temperature_bound - current_temperature
    )
    for node_index in range(photospheric_index + 1, number_of_pressure_nodes):
        proportion: NormalizedValue = proportions_deeper[
            node_index - (photospheric_index + 1)
        ]
        temperature_increment: TemperatureValue = np.where(
            remaining_upward_range > 0, proportion * remaining_upward_range, 0
        )

        remaining_upward_range -= temperature_increment
        temperatures[node_index] = current_temperature + temperature_increment
        current_temperature: TemperatureValue = temperatures[node_index]

    return temperatures


def calculate_smoothing_sigma(
    log_pressure_nodes: Float[np.ndarray, " node"],
    number_of_pressure_levels: int,
    smoothing_parameter: PositiveValue = 0.3,
) -> float:
    smoothing_sigma: float = float(
        round(
            smoothing_parameter
            / (
                (np.max(log_pressure_nodes) - np.min(log_pressure_nodes))
                / number_of_pressure_levels
            )
        )
    )

    return smoothing_sigma


def general_piette_function(
    profile_log_pressures: Float[np.ndarray, " level"],
    log_pressure_nodes: Float[np.ndarray, " node"],
    temperature_nodes: Float[np.ndarray, " node"],
    smoothing_parameter: PositiveValue = 0.3,
) -> Float[np.ndarray, " level"]:
    interpolated_function: Callable[
        [Float[np.ndarray, " level"], PositiveValue],
        Float[np.ndarray, " level"],
    ] = monotonic_interpolation(log_pressure_nodes, temperature_nodes)

    smoothing_sigma: float = calculate_smoothing_sigma(
        log_pressure_nodes, len(profile_log_pressures), smoothing_parameter
    )

    TP_profile: Float[np.ndarray, " level"] = gaussian_smoothing(
        interpolated_function(profile_log_pressures),
        sigma=smoothing_sigma,
        mode="nearest",
    )

    return TP_profile


# TODO: docstring (no description yet).
def superimpose_gaussian_temperature_bump(
    log10_pressures_by_level: Float[np.ndarray, " level"],
    temperatures_by_level: Float[np.ndarray, " level"],
    bump_temperature_increase: TemperatureValue,
    bump_log10_pressure: float,
    bump_log10_pressure_width: float,
) -> Float[np.ndarray, " level"]:
    bump_profile: Float[np.ndarray, " level"] = bump_temperature_increase * np.exp(
        -0.5
        * ((log10_pressures_by_level - bump_log10_pressure) / bump_log10_pressure_width)
        ** 2
    )

    temperatures_with_bump: Float[np.ndarray, " level"] = (
        temperatures_by_level + bump_profile
    )

    return temperatures_with_bump


class PietteRossTemperatureModelParameters(TemperatureModelParameters):
    temperature_0p001bar: TemperatureValue
    temperature_0p01bar: TemperatureValue
    temperature_0p1bar: TemperatureValue
    temperature_1bar: TemperatureValue
    photospheric_temperature_3bar: TemperatureValue
    temperature_10bar: TemperatureValue
    temperature_30bar: TemperatureValue
    temperature_100bar: TemperatureValue


class PietteHD106906bTemperatureModelParameters(TemperatureModelParameters):
    temperature_0p0001bar: TemperatureValue
    temperature_0p001bar: TemperatureValue
    temperature_0p01bar: TemperatureValue
    temperature_0p1bar: TemperatureValue
    temperature_1bar: TemperatureValue
    photospheric_temperature_3bar: TemperatureValue
    temperature_10bar: TemperatureValue
    temperature_30bar: TemperatureValue
    temperature_100bar: TemperatureValue


class GaussianTemperatureBumpParameters(TemperatureModelParameters):
    temperature_bump_increase: TemperatureValue
    temperature_bump_log10_pressure: float
    temperature_bump_log10_pressure_width: float


class PietteTemperatureModelParameters(TemperatureModelParameters):
    temperature_0p0001bar: TemperatureValue
    temperature_0p001bar: TemperatureValue
    temperature_0p01bar: TemperatureValue
    temperature_0p1bar: TemperatureValue
    temperature_1bar: TemperatureValue
    photospheric_temperature_3bar: TemperatureValue
    temperature_10bar: TemperatureValue
    temperature_30bar: TemperatureValue
    temperature_100bar: TemperatureValue
    temperature_300bar: TemperatureValue


class PietteTemperatureModelArguments(TemperatureModelArguments, kw_only=True):
    model_inputs: TemperatureBounds
    model_parameters: PietteTemperatureModelParameters


class PietteRossTemperatureModelArguments(TemperatureModelArguments, kw_only=True):
    model_inputs: TemperatureBounds
    model_parameters: PietteRossTemperatureModelParameters


# TOML has no equivalent of none, so a model without a temperature bump leaves the table out entirely.
class PietteHD106906bTemperatureModelArguments(
    TemperatureModelArguments, kw_only=True, omit_defaults=True
):
    model_inputs: TemperatureBounds
    model_parameters: PietteHD106906bTemperatureModelParameters
    temperature_bump: GaussianTemperatureBumpParameters | None = None


def generate_piette_model(
    model_parameters: PietteTemperatureModelParameters,
) -> TemperatureModel:
    log_pressure_nodes: Float[np.ndarray, " node"] = np.array(
        [2, 3, 4, 5, 6, 6.5, 7, 7.5, 8, 8.5]
    )  # cgs units (1 bar = 1e6 barye)

    temperature_nodes: Float[np.ndarray, " node"] = np.asarray(
        astuple(model_parameters)
    )

    return partial(
        general_piette_function,
        log_pressure_nodes=log_pressure_nodes,
        temperature_nodes=temperature_nodes,
    )


def generate_piette_model_for_Ross458c(
    model_parameters: PietteRossTemperatureModelParameters,
) -> TemperatureModel:
    log_pressure_nodes: Float[np.ndarray, " node"] = np.array(
        [3, 4, 5, 6, 6.5, 7, 7.5, 8]
    )  # cgs units (1 bar = 1e6 cgs "barye")

    temperature_nodes: Float[np.ndarray, " node"] = np.asarray(
        astuple(model_parameters)
    )

    return partial(
        general_piette_function,
        log_pressure_nodes=log_pressure_nodes,
        temperature_nodes=temperature_nodes,
    )


def generate_piette_model_for_HD106906b(
    model_parameters: PietteRossTemperatureModelParameters,
) -> TemperatureModel:
    log_pressure_nodes: Float[np.ndarray, " node"] = np.array(
        [2, 3, 4, 5, 6, 6.5, 7, 7.5, 8]
    )  # cgs units (1 bar = 1e6 barye)

    temperature_nodes: Float[np.ndarray, " node"] = np.asarray(
        astuple(model_parameters)
    )

    return partial(
        general_piette_function,
        log_pressure_nodes=log_pressure_nodes,
        temperature_nodes=temperature_nodes,
    )


# TODO: docstring
def calculate_piette_profile_with_gaussian_bump(
    profile_log_pressures: Float[np.ndarray, " level"],
    log_pressure_nodes: Float[np.ndarray, " node"],
    temperature_nodes: Float[np.ndarray, " node"],
    temperature_bump_increase: TemperatureValue,
    temperature_bump_log10_pressure: float,
    temperature_bump_log10_pressure_width: float,
    smoothing_parameter: PositiveValue = 0.3,
) -> Float[np.ndarray, " level"]:
    monotonic_temperatures: Float[np.ndarray, " level"] = general_piette_function(
        profile_log_pressures,
        log_pressure_nodes,
        temperature_nodes,
        smoothing_parameter,
    )

    temperatures_with_bump: Float[np.ndarray, " level"] = (
        superimpose_gaussian_temperature_bump(
            profile_log_pressures,
            monotonic_temperatures,
            temperature_bump_increase,
            temperature_bump_log10_pressure,
            temperature_bump_log10_pressure_width,
        )
    )

    return temperatures_with_bump


# TODO: docstring
def generate_piette_model_with_bump_for_HD106906b(
    model_parameters: PietteHD106906bTemperatureModelParameters,
    temperature_bump: GaussianTemperatureBumpParameters,
) -> TemperatureModel:
    log_pressure_nodes: Float[np.ndarray, " node"] = np.array(
        [2, 3, 4, 5, 6, 6.5, 7, 7.5, 8]
    )  # cgs units (1 bar = 1e6 barye)

    temperature_nodes: Float[np.ndarray, " node"] = np.asarray(
        astuple(model_parameters)
    )

    return partial(
        calculate_piette_profile_with_gaussian_bump,
        log_pressure_nodes=log_pressure_nodes,
        temperature_nodes=temperature_nodes,
        **asdict(temperature_bump),
    )


piette: TemperatureModel = generate_piette_model  # TODO: check comment. alias
piette_for_Ross458c: TemperatureModel = (
    generate_piette_model_for_Ross458c  # TODO: check comment. alias
)
piette_for_HD106906b: TemperatureModel = (
    generate_piette_model_for_HD106906b  # TODO: check comment. alias
)


# ADA: the closest representation of the original Piette et. al. (2020) prescription.
# Reference: https://ui.adsabs.harvard.edu/abs/2020MNRAS.497.5136P
def proper_piette_model(
    T_0p5: TemperatureValue,  # i.e. T(10**0.5 bar)
    delta_T_2p5_T_2: TemperatureValue,
    delta_T_2_T_1p5: TemperatureValue,
    delta_T_1p5_T_1: TemperatureValue,
    delta_T_1_T_0p5: TemperatureValue,
    delta_T_0p5_T_0: TemperatureValue,
    delta_T_0_T_m1: TemperatureValue,
    delta_T_m1_T_m2: TemperatureValue,
    delta_T_m2_T_m3: TemperatureValue,
    delta_T_m3_T_m4: TemperatureValue,
    log_pressures: Float[np.ndarray, " level"],
) -> Float[np.ndarray, " level"]:

    log_pressure_nodes: Float[np.ndarray, " node"] = np.array(
        [-4, -3, -2, -1, 0, 0.5, 1, 1.5, 2, 2.5]
    )

    temperature_nodes: Float[np.ndarray, " node"] = np.array(
        [
            T_0p5
            - delta_T_0p5_T_0
            - delta_T_0_T_m1
            - delta_T_m1_T_m2
            - delta_T_m2_T_m3
            - delta_T_m3_T_m4,
            T_0p5
            - delta_T_0p5_T_0
            - delta_T_0_T_m1
            - delta_T_m1_T_m2
            - delta_T_m2_T_m3,
            T_0p5 - delta_T_0p5_T_0 - delta_T_0_T_m1 - delta_T_m1_T_m2,
            T_0p5 - delta_T_0p5_T_0 - delta_T_0_T_m1,
            T_0p5,
            T_0p5 + delta_T_1_T_0p5,
            T_0p5 + delta_T_1_T_0p5 + delta_T_1p5_T_1,
            T_0p5 + delta_T_1_T_0p5 + delta_T_1p5_T_1 + delta_T_2_T_1p5,
            T_0p5
            + delta_T_1_T_0p5
            + delta_T_1p5_T_1
            + delta_T_2_T_1p5
            + delta_T_2p5_T_2,
        ]
    )

    return general_piette_function(
        *temperature_nodes,
        log_pressure_nodes=log_pressure_nodes,
        log_pressures=log_pressures,
        smoothing_parameter=0.3,
    )


class IsothermalTemperatureModelParameters(TemperatureModelParameters):
    temperature: TemperatureValue


class IsothermalTemperatureModelArguments(TemperatureModelArguments, kw_only=True):
    model_parameters: IsothermalTemperatureModelParameters


def generate_isothermal_model(
    model_parameters: IsothermalTemperatureModelParameters,
) -> TemperatureModel:
    return partial(isothermal_profile, temperature=model_parameters.temperature)


def isothermal_profile(
    log_pressures: Float[np.ndarray, " level"],
    temperature: TemperatureValue,
) -> Float[np.ndarray, " level"]:
    return np.full_like(log_pressures, temperature)
