from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Final

import jax
import numpy as np
import xarray as xr
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

LOG10_COEFFICIENT_FLOOR: Final[float] = -300.0


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["temperatures_in_K", "log10_binary_absorption_coefficients_in_cm5"],
    meta_fields=[],
)
@dataclass(frozen=True)
class CollisionInducedAbsorptionTable:
    """
    Per pair, the table temperatures and log10 k on the model wavelengths,
    (wavelength, table temperature).
    """

    temperatures_in_K: Float[Array, " collision_induced_absorption_temperature"]
    log10_binary_absorption_coefficients_in_cm5: Float[
        Array, "wavelength collision_induced_absorption_temperature"
    ]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["H2_H2", "H2_He"],
    meta_fields=[],
)
@dataclass(frozen=True)
class H2CollisionInducedAbsorptionTables:
    H2_H2: CollisionInducedAbsorptionTable
    H2_He: CollisionInducedAbsorptionTable


def load_collision_induced_absorption_table(
    reference_filepath: Path,
    pair_name: str,
    wavelengths_in_microns: Float[np.ndarray, " wavelength"],
) -> CollisionInducedAbsorptionTable:
    """
    Read a pair from the reference file and interpolate log10 k linearly onto the
    model wavelengths (zero outside the table).
    """
    with xr.open_dataset(reference_filepath) as collision_induced_absorption_reference:
        binary_absorption_coefficients: xr.DataArray = (
            collision_induced_absorption_reference[pair_name].load()
        )

    table_wavelengths_in_microns: Float[
        np.ndarray, " collision_induced_absorption_wavelength"
    ] = binary_absorption_coefficients[f"wavelength_{pair_name}"].to_numpy()
    table_temperatures_in_K: Float[
        np.ndarray, " collision_induced_absorption_temperature"
    ] = binary_absorption_coefficients[f"temperature_{pair_name}"].to_numpy()
    log10_table_coefficients: Float[
        np.ndarray,
        "collision_induced_absorption_wavelength collision_induced_absorption_temperature",
    ] = np.log10(
        np.clip(
            binary_absorption_coefficients.to_numpy(),
            10.0**LOG10_COEFFICIENT_FLOOR,
            None,
        )
    )

    log10_coefficients_on_model_wavelengths: Float[
        np.ndarray, "wavelength collision_induced_absorption_temperature"
    ] = np.stack(
        [
            np.interp(
                wavelengths_in_microns,
                table_wavelengths_in_microns,
                log10_coefficients_at_temperature,
                left=LOG10_COEFFICIENT_FLOOR,
                right=LOG10_COEFFICIENT_FLOOR,
            )
            for log10_coefficients_at_temperature in log10_table_coefficients.T
        ],
        axis=-1,
    )

    collision_induced_absorption_table: CollisionInducedAbsorptionTable = (
        CollisionInducedAbsorptionTable(
            temperatures_in_K=jnp.array(table_temperatures_in_K),
            log10_binary_absorption_coefficients_in_cm5=jnp.array(
                log10_coefficients_on_model_wavelengths
            ),
        )
    )

    return collision_induced_absorption_table


def load_H2_collision_induced_absorption_tables(
    reference_filepath: Path, wavelengths_in_microns: Float[np.ndarray, " wavelength"]
) -> H2CollisionInducedAbsorptionTables:
    H2_collision_induced_absorption_tables: H2CollisionInducedAbsorptionTables = (
        H2CollisionInducedAbsorptionTables(
            H2_H2=load_collision_induced_absorption_table(
                reference_filepath, "H2_H2", wavelengths_in_microns
            ),
            H2_He=load_collision_induced_absorption_table(
                reference_filepath, "H2_He", wavelengths_in_microns
            ),
        )
    )

    return H2_collision_induced_absorption_tables


def interpolate_binary_absorption_coefficients_to_layers(
    collision_induced_absorption_table: CollisionInducedAbsorptionTable,
    temperatures_by_layer: Float[Array, " layer"],
) -> Float[Array, "wavelength layer"]:
    """
    Linear in log10 k against temperature, held at the table edges; (wavelength,
    layer), in cm^5.
    """
    table_temperatures_in_K: Float[
        Array, " collision_induced_absorption_temperature"
    ] = collision_induced_absorption_table.temperatures_in_K
    clipped_temperatures_by_layer: Float[Array, " layer"] = jnp.clip(
        temperatures_by_layer, table_temperatures_in_K[0], table_temperatures_in_K[-1]
    )

    upper_temperature_indices: Int[Array, " layer"] = jnp.clip(
        jnp.searchsorted(table_temperatures_in_K, clipped_temperatures_by_layer),
        1,
        len(table_temperatures_in_K) - 1,
    )
    lower_temperatures_in_K: Float[Array, " layer"] = table_temperatures_in_K[
        upper_temperature_indices - 1
    ]
    upper_temperatures_in_K: Float[Array, " layer"] = table_temperatures_in_K[
        upper_temperature_indices
    ]
    temperature_fractions: Float[Array, " layer"] = (
        clipped_temperatures_by_layer - lower_temperatures_in_K
    ) / (upper_temperatures_in_K - lower_temperatures_in_K)

    log10_table_coefficients: Float[
        Array, "wavelength collision_induced_absorption_temperature"
    ] = collision_induced_absorption_table.log10_binary_absorption_coefficients_in_cm5
    log10_coefficients_by_layer: Float[Array, "wavelength layer"] = (
        log10_table_coefficients[:, upper_temperature_indices - 1]
        * (1.0 - temperature_fractions)[None, :]
        + log10_table_coefficients[:, upper_temperature_indices]
        * temperature_fractions[None, :]
    )

    binary_absorption_coefficients_by_layer: Float[Array, "wavelength layer"] = (
        10.0**log10_coefficients_by_layer
    )

    return binary_absorption_coefficients_by_layer


def calculate_H2_collision_induced_absorption_coefficients(
    H2_collision_induced_absorption_tables: H2CollisionInducedAbsorptionTables,
    temperatures_by_layer: Float[Array, " layer"],
    filler_number_densities_by_layer: Float[Array, " layer"],
    h2_filler_fraction: float,
) -> Float[Array, "wavelength layer"]:
    """
    The absorption coefficient (wavelength, layer) in cm^-1, with n_H2 and n_He the
    filler density times the H2 fraction and its complement.
    """
    H2_number_densities_by_layer: Float[Array, " layer"] = (
        filler_number_densities_by_layer * h2_filler_fraction
    )
    He_number_densities_by_layer: Float[Array, " layer"] = (
        filler_number_densities_by_layer * (1.0 - h2_filler_fraction)
    )

    H2_H2_binary_absorption_coefficients: Float[Array, "wavelength layer"] = (
        interpolate_binary_absorption_coefficients_to_layers(
            H2_collision_induced_absorption_tables.H2_H2, temperatures_by_layer
        )
    )
    H2_He_binary_absorption_coefficients: Float[Array, "wavelength layer"] = (
        interpolate_binary_absorption_coefficients_to_layers(
            H2_collision_induced_absorption_tables.H2_He, temperatures_by_layer
        )
    )

    collision_induced_absorption_coefficients: Float[Array, "wavelength layer"] = (
        H2_H2_binary_absorption_coefficients
        * (H2_number_densities_by_layer**2)[None, :]
        + H2_He_binary_absorption_coefficients
        * (H2_number_densities_by_layer * He_number_densities_by_layer)[None, :]
    )

    return collision_induced_absorption_coefficients
