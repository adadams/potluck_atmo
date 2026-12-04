from collections.abc import Mapping, Sequence

import jax
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float

MINIMUM_FILLER_MIXING_RATIO: float = 1e-30


def generate_uniform_mixing_ratios(
    uniform_log_mixing_ratios: Float[Array, " species_without_filler"],
    species_names: Sequence[str],
    filler_species_index: int,
) -> Float[Array, " species"]:
    """
    One mixing ratio per species, with the filler set to max(1 - sum of the others,
    1e-30).
    """
    mixing_ratios_without_filler: Float[Array, " species_without_filler"] = (
        10.0**uniform_log_mixing_ratios
    )

    filler_mixing_ratio: Float[Array, ""] = jnp.maximum(
        1.0 - jnp.sum(mixing_ratios_without_filler),
        MINIMUM_FILLER_MIXING_RATIO,
    )

    mixing_ratios: Float[Array, " species"] = jnp.zeros(len(species_names))

    species_index_without_filler: int = 0
    for species_index, _ in enumerate(species_names):
        if species_index == filler_species_index:
            mixing_ratios: Float[Array, " species"] = mixing_ratios.at[
                species_index
            ].set(filler_mixing_ratio)
        else:
            mixing_ratios: Float[Array, " species"] = mixing_ratios.at[
                species_index
            ].set(mixing_ratios_without_filler[species_index_without_filler])
            species_index_without_filler += 1

    return mixing_ratios


def calculate_two_level_mixing_ratios_by_species(
    shallow_log_mixing_ratios: Float[Array, " two_level_species"],
    deep_log_mixing_ratios: Float[Array, " two_level_species"],
    boundary_log10_pressures: Float[Array, " two_level_species"],
    log10_pressures_by_level: Float[Array, " level"],
    transition_width_in_dex: float,
) -> Float[Array, "two_level_species level"]:
    """Shallow and deep mixing ratios joined by a sigmoid in log pressure."""
    # TODO: this sigmoid transition still has exponential tails, unlike the
    # compact-support smoothstep edges now used for the cloud slabs.
    shallow_mixing_ratios: Float[Array, " two_level_species"] = (
        10.0**shallow_log_mixing_ratios
    )
    deep_mixing_ratios: Float[Array, " two_level_species"] = (
        10.0**deep_log_mixing_ratios
    )

    deep_weights: Float[Array, "two_level_species level"] = jax.nn.sigmoid(
        (log10_pressures_by_level[None, :] - boundary_log10_pressures[:, None])
        / transition_width_in_dex
    )

    two_level_mixing_ratios_by_level: Float[Array, "two_level_species level"] = (
        shallow_mixing_ratios[:, None] * (1 - deep_weights)
        + deep_mixing_ratios[:, None] * deep_weights
    )

    return two_level_mixing_ratios_by_level


def generate_uniform_and_two_level_mixing_ratios_by_level(
    uniform_log_mixing_ratios: Float[Array, " uniform_species"],
    two_level_mixing_ratios_by_level: Float[Array, "two_level_species level"] | None,
    species_names: Sequence[str],
    filler_species_index: int,
    uniform_species_positions: Mapping[str, int],
    two_level_species_positions: Mapping[str, int],
    number_of_levels: int,
) -> Float[Array, "species level"]:
    """
    (species, level) mixing ratios from the uniform and two-level species, with the
    filler filling the remainder at each level.
    """
    uniform_mixing_ratios: Float[Array, " uniform_species"] = (
        10.0**uniform_log_mixing_ratios
    )

    mixing_ratios_by_level: Float[Array, "species level"] = jnp.zeros(
        (len(species_names), number_of_levels)
    )

    for species_index, species_name in enumerate(species_names):
        if species_index == filler_species_index:
            continue

        elif species_name in two_level_species_positions:
            mixing_ratios_by_level: Float[Array, "species level"] = (
                mixing_ratios_by_level.at[species_index].set(
                    two_level_mixing_ratios_by_level[
                        two_level_species_positions[species_name]
                    ]
                )
            )

        else:
            mixing_ratios_by_level: Float[Array, "species level"] = (
                mixing_ratios_by_level.at[species_index].set(
                    jnp.broadcast_to(
                        uniform_mixing_ratios[uniform_species_positions[species_name]],
                        (number_of_levels,),
                    )
                )
            )

    filler_mixing_ratios_by_level: Float[Array, " level"] = jnp.maximum(
        1.0 - jnp.sum(mixing_ratios_by_level, axis=0), MINIMUM_FILLER_MIXING_RATIO
    )

    mixing_ratios_by_level: Float[Array, "species level"] = mixing_ratios_by_level.at[
        filler_species_index
    ].set(filler_mixing_ratios_by_level)

    return mixing_ratios_by_level
