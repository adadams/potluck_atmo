from collections.abc import Callable

from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

from potluck.vertical.altitude import (
    calculate_altitude_profile as decorated_altitude_profile,
)

calculate_altitude_profile: Callable[..., Float[Array, " level"]] = (
    decorated_altitude_profile.__wrapped__.__wrapped__
)


def altitudes_by_level_to_path_lengths(
    altitudes_by_level: Float[Array, " level"],
) -> Float[Array, " layer"]:
    """The path length of each layer, which is the altitude difference across it."""
    path_lengths_by_layer: Float[Array, " layer"] = -(jnp.diff(altitudes_by_level))

    return path_lengths_by_layer


def convert_data_by_level_to_by_layer(
    values_by_level: Float[Array, " level"],
    pressures_by_level: Float[Array, " level"],
    pressures_by_layer: Float[Array, " layer"],
) -> Float[Array, " layer"]:
    """
    Linear interpolation in pressure (not log pressure) to the layer midpoints, as
    the xarray pipeline's `.interp` does.
    """
    level_indices: Int[Array, " layer"] = jnp.clip(
        jnp.searchsorted(pressures_by_level, pressures_by_layer, side="right") - 1,
        0,
        pressures_by_level.shape[0] - 2,
    )

    fractional_positions: Float[Array, " layer"] = jnp.clip(
        (pressures_by_layer - pressures_by_level[level_indices])
        / (pressures_by_level[level_indices + 1] - pressures_by_level[level_indices]),
        0.0,
        1.0,
    )

    values_by_layer: Float[Array, " layer"] = (
        values_by_level[level_indices] * (1 - fractional_positions)
        + values_by_level[level_indices + 1] * fractional_positions
    )

    return values_by_layer
