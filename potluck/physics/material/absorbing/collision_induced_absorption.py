from pathlib import Path

import numpy as np
import xarray as xr
from jax import numpy as jnp
from jaxtyping import Float

from potluck.common.basic_types import DataArrayWithDimensions
from potluck.common.constants_and_conversions import MICRONS_TO_CM
from potluck.physics.material.absorbing.collision_induced_absorption_jax import (
    H2CollisionInducedAbsorptionTables,
    calculate_H2_collision_induced_absorption_coefficients,
    load_H2_collision_induced_absorption_tables,
)


# TODO: docstring (no description yet).
def calculate_H2_collision_induced_absorption_crosssections_per_filling_gas_density(
    collision_induced_absorption_reference_filepath: Path,
    temperatures_by_layer: DataArrayWithDimensions[" pressure"],
    filler_number_densities_by_layer: DataArrayWithDimensions[" pressure"],
    wavelengths_in_cm: DataArrayWithDimensions[" wavelength"],
    h2_filler_fraction: float,
) -> DataArrayWithDimensions["pressure wavelength"]:
    # The xarray opacity is a cross-section times a number density (cm^-5), so the H2-H2
    # and H2-He absorption coefficients are divided by the filler density to recover a
    # cross-section.
    H2_collision_induced_absorption_tables: H2CollisionInducedAbsorptionTables = (
        load_H2_collision_induced_absorption_tables(
            collision_induced_absorption_reference_filepath,
            np.asarray(wavelengths_in_cm.values) / MICRONS_TO_CM,
        )
    )

    filler_number_densities: Float[np.ndarray, " layer"] = np.asarray(
        filler_number_densities_by_layer.values, dtype=np.float64
    )

    collision_induced_absorption_coefficients: Float[np.ndarray, "wavelength layer"] = (
        np.asarray(
            calculate_H2_collision_induced_absorption_coefficients(
                H2_collision_induced_absorption_tables,
                jnp.asarray(temperatures_by_layer.values, dtype=jnp.float64),
                jnp.asarray(filler_number_densities),
                h2_filler_fraction,
            )
        )
    )

    crosssections_per_filler: DataArrayWithDimensions["pressure wavelength"] = (
        xr.DataArray(
            (collision_induced_absorption_coefficients / filler_number_densities).T,
            coords={
                "pressure": temperatures_by_layer.pressure,
                "wavelength": wavelengths_in_cm,
            },
            dims=("pressure", "wavelength"),
            attrs={"units": "cm^2"},
        )
    )

    return crosssections_per_filler
