from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from jaxtyping import Float


@dataclass(frozen=True)
class ParameterSpecification:
    name: str
    initial_value: float
    lower_bound: float
    upper_bound: float
    prior_kind: str = "uniform"
    prior_mean: float | None = None
    prior_standard_deviation: float | None = None


def make_arrays(
    parameter_specifications: Sequence[ParameterSpecification],
) -> tuple[
    list[str],
    Float[np.ndarray, " parameter"],
    Float[np.ndarray, " parameter"],
    Float[np.ndarray, " parameter"],
]:
    parameter_names: list[str] = [
        parameter_specification.name
        for parameter_specification in parameter_specifications
    ]
    initial_values: Float[np.ndarray, " parameter"] = np.array(
        [
            parameter_specification.initial_value
            for parameter_specification in parameter_specifications
        ],
        dtype=float,
    )
    lower_bounds: Float[np.ndarray, " parameter"] = np.array(
        [
            parameter_specification.lower_bound
            for parameter_specification in parameter_specifications
        ],
        dtype=float,
    )
    upper_bounds: Float[np.ndarray, " parameter"] = np.array(
        [
            parameter_specification.upper_bound
            for parameter_specification in parameter_specifications
        ],
        dtype=float,
    )

    return parameter_names, initial_values, lower_bounds, upper_bounds


def find_normal_prior_indices(
    parameter_specifications: Sequence[ParameterSpecification],
) -> list[int]:
    normal_prior_indices: list[int] = [
        parameter_index
        for parameter_index, parameter_specification in enumerate(
            parameter_specifications
        )
        if parameter_specification.prior_kind == "normal"
    ]

    return normal_prior_indices


def to_unit_cube(
    physical_values: Sequence[float],
    lower_bounds: Float[np.ndarray, " parameter"],
    upper_bounds: Float[np.ndarray, " parameter"],
) -> Float[np.ndarray, " parameter"]:
    unit_cube_values: Float[np.ndarray, " parameter"] = (
        np.asarray(physical_values, dtype=float) - lower_bounds
    ) / (upper_bounds - lower_bounds)

    return unit_cube_values


def from_unit_cube(
    unit_cube_values: Sequence[float],
    lower_bounds: Float[np.ndarray, " parameter"],
    upper_bounds: Float[np.ndarray, " parameter"],
) -> Float[np.ndarray, " parameter"]:
    physical_values: Float[np.ndarray, " parameter"] = lower_bounds + np.asarray(
        unit_cube_values, dtype=float
    ) * (upper_bounds - lower_bounds)

    return physical_values


def calculate_gaussian_prior_residuals(
    physical_values: Float[np.ndarray, " parameter"],
    parameter_specifications: Sequence[ParameterSpecification],
    prior_indices: Sequence[int],
) -> Float[np.ndarray, " prior"]:
    if not prior_indices:
        return np.array([], dtype=float)

    prior_residuals: Float[np.ndarray, " prior"] = np.array(
        [
            (
                physical_values[prior_index]
                - parameter_specifications[prior_index].prior_mean
            )
            / parameter_specifications[prior_index].prior_standard_deviation
            for prior_index in prior_indices
        ],
        dtype=float,
    )

    return prior_residuals
