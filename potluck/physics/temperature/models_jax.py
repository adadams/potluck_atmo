from typing import Final, Literal

import jax
from jax import Array
from jax import numpy as jnp
from jaxtyping import Bool, Float, Int

from potluck.common.basic_types import PositiveValue, TemperatureValue

DEFAULT_NUMBER_OF_TEMPERATURE_NODES: Final[int] = 9

TemperatureModelName = Literal["monotonic", "free", "monotonic_with_bump"]


def create_monotonic_temperature_nodes_from_samples(
    photospheric_temperature: TemperatureValue,
    scaled_temperatures_shallower_than_photosphere: Float[Array, " shallower_node"],
    scaled_temperatures_deeper_than_photosphere: Float[Array, " deeper_node"],
    lower_temperature_bound: TemperatureValue,
    upper_temperature_bound: TemperatureValue,
    photospheric_index: int,
    number_of_pressure_nodes: int = DEFAULT_NUMBER_OF_TEMPERATURE_NODES,
) -> Float[Array, " node"]:
    temperature_nodes: Float[Array, " node"] = jnp.zeros(number_of_pressure_nodes)
    temperature_nodes: Float[Array, " node"] = temperature_nodes.at[
        photospheric_index
    ].set(photospheric_temperature)

    def step_to_shallower_node(carry, step_index):
        temperature_nodes, current_temperature, remaining_temperature_range = carry

        node_index = photospheric_index - 1 - step_index

        temperature_decrement: Float[Array, ""] = jnp.where(
            remaining_temperature_range > 0,
            scaled_temperatures_shallower_than_photosphere[step_index]
            * remaining_temperature_range,
            0.0,
        )

        remaining_temperature_range: Float[Array, ""] = (
            remaining_temperature_range - temperature_decrement
        )
        new_temperature: Float[Array, ""] = current_temperature - temperature_decrement
        temperature_nodes: Float[Array, " node"] = temperature_nodes.at[node_index].set(
            new_temperature
        )

        return (temperature_nodes, new_temperature, remaining_temperature_range), None

    number_of_shallower_pressure_nodes: int = photospheric_index

    (temperature_nodes, _, _), _ = jax.lax.scan(
        step_to_shallower_node,
        (
            temperature_nodes,
            photospheric_temperature,
            photospheric_temperature - lower_temperature_bound,
        ),
        jnp.arange(number_of_shallower_pressure_nodes),
    )

    def step_to_deeper_node(carry, step_index):
        temperature_nodes, current_temperature, remaining_temperature_range = carry

        node_index = photospheric_index + 1 + step_index

        temperature_increment: Float[Array, ""] = jnp.where(
            remaining_temperature_range > 0,
            scaled_temperatures_deeper_than_photosphere[step_index]
            * remaining_temperature_range,
            0.0,
        )

        remaining_temperature_range: Float[Array, ""] = (
            remaining_temperature_range - temperature_increment
        )
        new_temperature: Float[Array, ""] = current_temperature + temperature_increment
        temperature_nodes: Float[Array, " node"] = temperature_nodes.at[node_index].set(
            new_temperature
        )

        return (temperature_nodes, new_temperature, remaining_temperature_range), None

    number_of_deeper_pressure_nodes: int = (
        number_of_pressure_nodes - photospheric_index - 1
    )

    (temperature_nodes, _, _), _ = jax.lax.scan(
        step_to_deeper_node,
        (
            temperature_nodes,
            photospheric_temperature,
            upper_temperature_bound - photospheric_temperature,
        ),
        jnp.arange(number_of_deeper_pressure_nodes),
    )

    return temperature_nodes


def create_free_temperature_nodes_from_samples(
    photospheric_temperature: TemperatureValue,
    scaled_temperatures_shallower_than_photosphere: Float[Array, " shallower_node"],
    scaled_temperatures_deeper_than_photosphere: Float[Array, " deeper_node"],
    lower_temperature_bound: TemperatureValue,
    upper_temperature_bound: TemperatureValue,
    photospheric_index: int,
    maximum_node_step: TemperatureValue = 600.0,
    number_of_pressure_nodes: int = DEFAULT_NUMBER_OF_TEMPERATURE_NODES,
) -> Float[Array, " node"]:
    temperature_nodes: Float[Array, " node"] = jnp.zeros(number_of_pressure_nodes)
    temperature_nodes: Float[Array, " node"] = temperature_nodes.at[
        photospheric_index
    ].set(photospheric_temperature)

    def step_to_shallower_node(carry, step_index):
        temperature_nodes, current_temperature = carry

        node_index = photospheric_index - 1 - step_index

        temperature_step: Float[Array, ""] = (
            2.0 * scaled_temperatures_shallower_than_photosphere[step_index] - 1.0
        ) * maximum_node_step

        new_temperature: Float[Array, ""] = jnp.clip(
            current_temperature - temperature_step,
            lower_temperature_bound,
            upper_temperature_bound,
        )
        temperature_nodes: Float[Array, " node"] = temperature_nodes.at[node_index].set(
            new_temperature
        )

        return (temperature_nodes, new_temperature), None

    number_of_shallower_pressure_nodes: int = photospheric_index

    (temperature_nodes, _), _ = jax.lax.scan(
        step_to_shallower_node,
        (temperature_nodes, photospheric_temperature),
        jnp.arange(number_of_shallower_pressure_nodes),
    )

    def step_to_deeper_node(carry, step_index):
        temperature_nodes, current_temperature, remaining_temperature_range = carry

        node_index = photospheric_index + 1 + step_index

        temperature_increment: Float[Array, ""] = jnp.where(
            remaining_temperature_range > 0,
            scaled_temperatures_deeper_than_photosphere[step_index]
            * remaining_temperature_range,
            0.0,
        )

        remaining_temperature_range: Float[Array, ""] = (
            remaining_temperature_range - temperature_increment
        )
        new_temperature: Float[Array, ""] = current_temperature + temperature_increment
        temperature_nodes: Float[Array, " node"] = temperature_nodes.at[node_index].set(
            new_temperature
        )

        return (temperature_nodes, new_temperature, remaining_temperature_range), None

    number_of_deeper_pressure_nodes: int = (
        number_of_pressure_nodes - photospheric_index - 1
    )

    (temperature_nodes, _, _), _ = jax.lax.scan(
        step_to_deeper_node,
        (
            temperature_nodes,
            photospheric_temperature,
            upper_temperature_bound - photospheric_temperature,
        ),
        jnp.arange(number_of_deeper_pressure_nodes),
    )

    return temperature_nodes


def create_temperature_nodes_from_samples(
    photospheric_temperature: TemperatureValue,
    scaled_temperatures_shallower_than_photosphere: Float[Array, " shallower_node"],
    scaled_temperatures_deeper_than_photosphere: Float[Array, " deeper_node"],
    lower_temperature_bound: TemperatureValue,
    upper_temperature_bound: TemperatureValue,
    photospheric_index: int,
    temperature_model_name: TemperatureModelName = "monotonic",
    maximum_node_step: TemperatureValue = 600.0,
) -> Float[Array, " node"]:
    temperature_nodes: Float[Array, " node"] = (
        create_free_temperature_nodes_from_samples(
            photospheric_temperature,
            scaled_temperatures_shallower_than_photosphere,
            scaled_temperatures_deeper_than_photosphere,
            lower_temperature_bound,
            upper_temperature_bound,
            photospheric_index,
            maximum_node_step,
        )
        if temperature_model_name == "free"
        else create_monotonic_temperature_nodes_from_samples(
            photospheric_temperature,
            scaled_temperatures_shallower_than_photosphere,
            scaled_temperatures_deeper_than_photosphere,
            lower_temperature_bound,
            upper_temperature_bound,
            photospheric_index,
        )
    )

    return temperature_nodes


# TODO: docstring (no description yet).
def calculate_monotonic_interpolation_slopes(
    x_nodes: Float[Array, " node"], y_nodes: Float[Array, " node"]
) -> Float[Array, " node"]:
    # Fritsch & Carlson (1980) and Fritsch & Butland (1984), transcribed from
    # scipy.interpolate.PchipInterpolator._find_derivatives (scipy 1.16).
    secant_slopes: Float[Array, " node-1"] = jnp.diff(y_nodes) / jnp.diff(x_nodes)

    secant_slopes_to_left: Float[Array, " node-2"] = secant_slopes[:-1]
    secant_slopes_to_right: Float[Array, " node-2"] = secant_slopes[1:]

    secants_change_sign: Bool[Array, " node-2"] = (
        secant_slopes_to_left * secant_slopes_to_right
    ) <= 0.0

    interval_widths_to_left: Float[Array, " node-2"] = jnp.diff(x_nodes)[:-1]
    interval_widths_to_right: Float[Array, " node-2"] = jnp.diff(x_nodes)[1:]

    left_secant_weights: Float[Array, " node-2"] = (
        2 * interval_widths_to_right + interval_widths_to_left
    )
    right_secant_weights: Float[Array, " node-2"] = (
        interval_widths_to_right + 2 * interval_widths_to_left
    )

    nonzero_secant_slopes_to_left: Float[Array, " node-2"] = jnp.where(
        secants_change_sign, 1.0, secant_slopes_to_left
    )
    nonzero_secant_slopes_to_right: Float[Array, " node-2"] = jnp.where(
        secants_change_sign, 1.0, secant_slopes_to_right
    )

    weighted_harmonic_mean_slopes: Float[Array, " node-2"] = (
        left_secant_weights + right_secant_weights
    ) / (
        left_secant_weights / nonzero_secant_slopes_to_left
        + right_secant_weights / nonzero_secant_slopes_to_right
    )

    interior_slopes: Float[Array, " node-2"] = jnp.where(
        secants_change_sign, 0.0, weighted_harmonic_mean_slopes
    )

    interval_widths: Float[Array, " node-1"] = jnp.diff(x_nodes)

    first_interval_width: Float[Array, ""] = interval_widths[0]
    second_interval_width: Float[Array, ""] = interval_widths[1]
    last_interval_width: Float[Array, ""] = interval_widths[-1]
    second_to_last_interval_width: Float[Array, ""] = interval_widths[-2]

    first_secant_slope: Float[Array, ""] = secant_slopes[0]
    second_secant_slope: Float[Array, ""] = secant_slopes[1]
    last_secant_slope: Float[Array, ""] = secant_slopes[-1]
    second_to_last_secant_slope: Float[Array, ""] = secant_slopes[-2]

    unclipped_first_slope: Float[Array, ""] = (
        (2 * first_interval_width + second_interval_width) * first_secant_slope
        - first_interval_width * second_secant_slope
    ) / (first_interval_width + second_interval_width)

    unclipped_last_slope: Float[Array, ""] = (
        (2 * last_interval_width + second_to_last_interval_width) * last_secant_slope
        - last_interval_width * second_to_last_secant_slope
    ) / (last_interval_width + second_to_last_interval_width)

    first_slope: Float[Array, ""] = clip_monotonic_interpolation_endpoint_slope(
        unclipped_first_slope, first_secant_slope, second_secant_slope
    )
    last_slope: Float[Array, ""] = clip_monotonic_interpolation_endpoint_slope(
        unclipped_last_slope, last_secant_slope, second_to_last_secant_slope
    )

    slopes: Float[Array, " node"] = jnp.concatenate(
        [first_slope[None], interior_slopes, last_slope[None]]
    )

    return slopes


# TODO: docstring (no description yet).
def clip_monotonic_interpolation_endpoint_slope(
    unclipped_slope: Float[Array, ""],
    adjacent_secant_slope: Float[Array, ""],
    next_secant_slope: Float[Array, ""],
) -> Float[Array, ""]:
    # Moler, Numerical Computing with MATLAB (2004), Sec. 3.6, transcribed from
    # scipy.interpolate.PchipInterpolator._edge_case (scipy 1.16).
    sign_differs_from_adjacent_secant: Bool[Array, ""] = jnp.sign(
        unclipped_slope
    ) != jnp.sign(adjacent_secant_slope)
    secant_signs_differ: Bool[Array, ""] = jnp.sign(adjacent_secant_slope) != jnp.sign(
        next_secant_slope
    )
    exceeds_three_times_adjacent_secant: Bool[Array, ""] = jnp.abs(
        unclipped_slope
    ) > 3.0 * jnp.abs(adjacent_secant_slope)

    should_cap_slope: Bool[Array, ""] = (
        (~sign_differs_from_adjacent_secant)
        & secant_signs_differ
        & exceeds_three_times_adjacent_secant
    )

    slope: Float[Array, ""] = jnp.where(
        sign_differs_from_adjacent_secant, 0.0, unclipped_slope
    )
    slope: Float[Array, ""] = jnp.where(
        should_cap_slope, 3.0 * adjacent_secant_slope, slope
    )

    return slope


# TODO: docstring (no description yet).
def evaluate_monotonic_interpolation(
    x_nodes: Float[Array, " node"],
    y_nodes: Float[Array, " node"],
    slopes: Float[Array, " node"],
    x_query: Float[Array, " query"],
) -> Float[Array, " query"]:
    number_of_pressure_nodes: int = x_nodes.shape[0]

    interval_indices: Int[Array, " query"] = jnp.clip(
        jnp.searchsorted(x_nodes, x_query, side="right") - 1,
        0,
        number_of_pressure_nodes - 2,
    )

    interval_widths: Float[Array, " query"] = (
        x_nodes[interval_indices + 1] - x_nodes[interval_indices]
    )
    fractional_positions: Float[Array, " query"] = (
        x_query - x_nodes[interval_indices]
    ) / interval_widths

    h00: Float[Array, " query"] = (1 + 2 * fractional_positions) * (
        1 - fractional_positions
    ) ** 2
    h10: Float[Array, " query"] = fractional_positions * (1 - fractional_positions) ** 2
    h01: Float[Array, " query"] = fractional_positions**2 * (
        3 - 2 * fractional_positions
    )
    h11: Float[Array, " query"] = fractional_positions**2 * (fractional_positions - 1)

    interpolated_values: Float[Array, " query"] = (
        h00 * y_nodes[interval_indices]
        + h10 * interval_widths * slopes[interval_indices]
        + h01 * y_nodes[interval_indices + 1]
        + h11 * interval_widths * slopes[interval_indices + 1]
    )

    return interpolated_values


def monotonic_interpolation(
    x_nodes: Float[Array, " node"],
    y_nodes: Float[Array, " node"],
    x_query: Float[Array, " query"],
) -> Float[Array, " query"]:
    """
    PCHIP (Fritsch-Carlson) interpolation that reproduces
    scipy.interpolate.PchipInterpolator.
    """
    slopes: Float[Array, " node"] = calculate_monotonic_interpolation_slopes(
        x_nodes, y_nodes
    )

    interpolated_values: Float[Array, " query"] = evaluate_monotonic_interpolation(
        x_nodes, y_nodes, slopes, x_query
    )

    return interpolated_values


# TODO: docstring (mentioned in the docstring of `gaussian_smoothing`).
def create_gaussian_kernel(sigma: float) -> Float[Array, " kernel_point"]:
    kernel_radius: int = max(int(4 * sigma), 1)

    kernel_positions: Float[Array, " kernel_point"] = jnp.arange(
        -kernel_radius, kernel_radius + 1, dtype=jnp.float64
    )

    unnormalized_kernel: Float[Array, " kernel_point"] = jnp.exp(
        -0.5 * (kernel_positions / sigma) ** 2
    )
    kernel: Float[Array, " kernel_point"] = unnormalized_kernel / jnp.sum(
        unnormalized_kernel
    )

    return kernel


def gaussian_smoothing(
    data: Float[Array, " point"], sigma: float
) -> Float[Array, " point"]:
    if sigma <= 0:
        return data

    kernel: Float[Array, " kernel_point"] = create_gaussian_kernel(sigma)
    kernel_radius: int = kernel.shape[0] // 2

    padded_data: Float[Array, " point+kernel_point-1"] = jnp.concatenate(
        [
            jnp.full(kernel_radius, data[0]),
            data,
            jnp.full(kernel_radius, data[-1]),
        ]
    )

    number_of_data_points: int = data.shape[0]

    data_windows: Float[Array, "point kernel_point"] = jnp.stack(
        [
            padded_data[window_start : window_start + kernel.shape[0]]
            for window_start in range(number_of_data_points)
        ]
    )

    smoothed_data: Float[Array, " point"] = jnp.dot(data_windows, kernel)

    return smoothed_data


def calculate_smoothing_sigma(
    log_pressure_nodes: Float[Array, " node"],
    number_of_pressure_levels: int,
    smoothing_parameter: PositiveValue = 0.3,
) -> float:
    smoothing_sigma: float = float(
        round(
            smoothing_parameter
            / (
                (
                    float(jnp.max(log_pressure_nodes))
                    - float(jnp.min(log_pressure_nodes))
                )
                / number_of_pressure_levels
            )
        )
    )

    return smoothing_sigma


def general_piette_function(
    profile_log_pressures: Float[Array, " level"],
    log_pressure_nodes: Float[Array, " node"],
    temperature_nodes: Float[Array, " node"],
    smoothing_sigma: float,
) -> Float[Array, " level"]:
    interpolated_temperatures: Float[Array, " level"] = monotonic_interpolation(
        log_pressure_nodes, temperature_nodes, profile_log_pressures
    )

    TP_profile: Float[Array, " level"] = gaussian_smoothing(
        interpolated_temperatures, smoothing_sigma
    )

    return TP_profile


# TODO: docstring (no description yet).
def superimpose_gaussian_temperature_bump(
    log10_pressures_by_level: Float[Array, " level"],
    temperatures_by_level: Float[Array, " level"],
    bump_temperature_increase: TemperatureValue,
    bump_log10_pressure: Float[Array, ""],
    bump_log10_pressure_width: Float[Array, ""],
) -> Float[Array, " level"]:
    # A positive bump on a profile that does not decrease with pressure gives at most
    # one inversion, and a bump of zero amplitude leaves the profile unchanged.
    bump_profile: Float[Array, " level"] = bump_temperature_increase * jnp.exp(
        -0.5
        * ((log10_pressures_by_level - bump_log10_pressure) / bump_log10_pressure_width)
        ** 2
    )

    temperatures_with_bump: Float[Array, " level"] = (
        temperatures_by_level + bump_profile
    )

    return temperatures_with_bump
