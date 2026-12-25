import numpy as np
from jaxtyping import Float
from numba import njit


@njit(cache=True)
def get_uniform_samples_from_monotonic_nodes(
    temperature_nodes: Float[np.ndarray, " node"],
    lower_bound: float,
    upper_bound: float,
    reference_index: int = 5,
    expected_number_of_temperature_nodes: int = 10,
):
    """
    Given a set of 10 monotonic temperature nodes within bounds, returns the uniform
    samples (initial_temp_sample, proportions_down, proportions_up) that would yield
    these nodes using the generation logic.
    """
    num_points = len(temperature_nodes)
    if num_points != expected_number_of_temperature_nodes:
        raise ValueError("temperature_nodes must contain exactly 10 points.")
    if not np.all(
        (temperature_nodes >= lower_bound - 1e-9)
        & (temperature_nodes <= upper_bound + 1e-9)
    ):
        raise ValueError(
            f"Temperature nodes are not within bounds [{lower_bound}, {upper_bound}]. Found: {temperature_nodes}"
        )
    if not np.all(temperature_nodes[:-1] <= temperature_nodes[1:] + 1e-9):
        raise ValueError("Input temperature_nodes are not monotonically increasing.")

    reference_temp = temperature_nodes[reference_index]
    total_range = upper_bound - lower_bound
    if total_range <= 1e-9:
        initial_temp_sample = 0.0 if reference_temp <= lower_bound else 1.0
    else:
        initial_temp_sample = (reference_temp - lower_bound) / total_range
    initial_temp_sample = max(0.0, min(1.0, initial_temp_sample))

    proportions_down: Float[np.ndarray, " shallower_node"] = np.empty(
        reference_index, dtype=np.float64
    )
    current_temp = reference_temp
    remaining_downward_range = current_temp - lower_bound
    for k in range(reference_index):
        node_idx = reference_index - k
        prev_node_idx = node_idx - 1

        decrement = current_temp - temperature_nodes[prev_node_idx]

        if remaining_downward_range <= 1e-9:
            proportion = 0.0
        else:
            proportion = decrement / remaining_downward_range

        proportions_down[k] = max(0.0, min(1.0, proportion))

        current_temp = temperature_nodes[prev_node_idx]
        remaining_downward_range = current_temp - lower_bound

    proportions_up: Float[np.ndarray, " deeper_node"] = np.empty(
        num_points - 1 - reference_index, dtype=np.float64
    )
    current_temp = reference_temp
    remaining_upward_range = upper_bound - current_temp
    for k in range(num_points - 1 - reference_index):
        node_idx = reference_index + k
        next_node_idx = node_idx + 1

        increment = temperature_nodes[next_node_idx] - current_temp

        if remaining_upward_range <= 1e-9:
            proportion = 0.0
        else:
            proportion = increment / remaining_upward_range

        proportions_up[k] = max(0.0, min(1.0, proportion))

        current_temp = temperature_nodes[next_node_idx]
        remaining_upward_range = upper_bound - current_temp

    return reference_temp, proportions_down, proportions_up
