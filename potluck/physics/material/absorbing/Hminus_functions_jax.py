from dataclasses import dataclass
from typing import Final

import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

from potluck.common.constants_and_conversions import (
    BOLTZMANN_CONSTANT_IN_CGS,
    ELECTRON_MASS_IN_G,
    ELECTRON_VOLT_TO_ERGS,
    HYDROGEN_MASS_IN_G,
    MICRONS_TO_CM,
    PLANCK_CONSTANT_IN_CGS,
    c,
)
from potluck.physics.material.absorbing.h_minus_reference_data import (
    BELL_1980_H2_MINUS_FREE_FREE_COEFFICIENTS_IN_1E_MINUS_26_CM4_PER_DYNE,
    BELL_1980_THETAS,
    BELL_1980_WAVELENGTHS_IN_ANGSTROMS,
    H_MINUS_BOUND_FREE_THRESHOLD_WAVELENGTH_IN_MICRONS,
    JOHN_1988_BOUND_FREE_COEFFICIENTS,
    JOHN_1988_FREE_FREE_BRANCH_WAVELENGTH_IN_MICRONS,
    JOHN_1988_FREE_FREE_MAXIMUM_THETA,
    JOHN_1988_FREE_FREE_MINIMUM_THETA,
    JOHN_1988_FREE_FREE_SHORTEST_WAVELENGTH_IN_MICRONS,
    JOHN_1988_FREE_FREE_COEFFICIENTS_ABOVE_0p3645_MICRONS,
    JOHN_1988_FREE_FREE_COEFFICIENTS_FROM_0p1823_TO_0p3645_MICRONS,
)
from potluck.physics.material.absorbing.Hminus_functions import (
    H2_BINDING_ENERGY_IN_EV,
    H_MINUS_BINDING_ENERGY_IN_EV,
    POTASSIUM_IONIZATION_ENERGY_IN_EV,
    SODIUM_IONIZATION_ENERGY_IN_EV,
)

MINIMUM_NUMBER_DENSITY: Final[float] = 1e-30


def calculate_h_minus_mixing_ratios(
    mixing_ratios_by_level: Float[Array, "species level"],
    temperatures_by_level: Float[Array, " level"],
    total_number_densities_by_level: Float[Array, " level"],
    filler_species_index: int,
    h2_filler_fraction: float = 0.83,
    sodium_index: int | None = None,
    potassium_index: int | None = None,
) -> Float[Array, "3 level"]:
    """
    (3, level) mixing ratios of [h, h-, e-] from Saha equilibrium for H2 dissociation
    (the H2 being 0.83 of an h2he filler), Na and K ionization (the electron source),
    and H- formation.
    """
    gas_number_densities_by_level: Float[Array, "species level"] = (
        mixing_ratios_by_level * total_number_densities_by_level
    )

    h2_original_number_densities: Float[Array, " level"] = (
        gas_number_densities_by_level[filler_species_index] * h2_filler_fraction
    )

    thermal_energies_in_ergs: Float[Array, " level"] = (
        BOLTZMANN_CONSTANT_IN_CGS * temperatures_by_level
    )

    H2_dissociation_constant: Float[Array, " level"] = (
        (jnp.pi * HYDROGEN_MASS_IN_G * thermal_energies_in_ergs)
        / PLANCK_CONSTANT_IN_CGS**2
    ) ** 1.5 * jnp.exp(
        -H2_BINDING_ENERGY_IN_EV * ELECTRON_VOLT_TO_ERGS / thermal_energies_in_ergs
    )

    h_number_densities: Float[Array, " level"] = jnp.sqrt(
        jnp.maximum(
            h2_original_number_densities * H2_dissociation_constant,
            MINIMUM_NUMBER_DENSITY,
        )
    )

    saha_temperature_component: Float[Array, " level"] = (
        2
        * (
            2
            * jnp.pi
            * ELECTRON_MASS_IN_G
            * thermal_energies_in_ergs
            / PLANCK_CONSTANT_IN_CGS**2
        )
        ** 1.5
    )

    ionization_weighted_alkali_number_densities: list[Float[Array, " level"]] = []

    if sodium_index is not None:
        sodium_saha_constant: Float[Array, " level"] = (
            0.5
            * saha_temperature_component
            * jnp.exp(
                -SODIUM_IONIZATION_ENERGY_IN_EV
                * ELECTRON_VOLT_TO_ERGS
                / thermal_energies_in_ergs
            )
        )
        ionization_weighted_alkali_number_densities.append(
            sodium_saha_constant * gas_number_densities_by_level[sodium_index]
        )

    if potassium_index is not None:
        potassium_saha_constant: Float[Array, " level"] = (
            0.5
            * saha_temperature_component
            * jnp.exp(
                -POTASSIUM_IONIZATION_ENERGY_IN_EV
                * ELECTRON_VOLT_TO_ERGS
                / thermal_energies_in_ergs
            )
        )
        ionization_weighted_alkali_number_densities.append(
            potassium_saha_constant * gas_number_densities_by_level[potassium_index]
        )

    electron_number_densities: Float[Array, " level"] = (
        jnp.sqrt(
            jnp.maximum(
                jnp.sum(jnp.stack(ionization_weighted_alkali_number_densities), axis=0),
                MINIMUM_NUMBER_DENSITY,
            )
        )
        if ionization_weighted_alkali_number_densities
        else jnp.zeros_like(temperatures_by_level)
    )

    Hminus_saha_constants: Float[Array, " level"] = (
        2.0
        * saha_temperature_component
        * jnp.exp(
            -H_MINUS_BINDING_ENERGY_IN_EV
            * ELECTRON_VOLT_TO_ERGS
            / thermal_energies_in_ergs
        )
    )

    h_minus_number_densities: Float[Array, " level"] = jnp.maximum(
        h_number_densities * electron_number_densities / Hminus_saha_constants,
        MINIMUM_NUMBER_DENSITY,
    )

    h_minus_mixing_ratios_by_level: Float[Array, "3 level"] = jnp.stack(
        [
            h_number_densities / total_number_densities_by_level,
            h_minus_number_densities / total_number_densities_by_level,
            electron_number_densities / total_number_densities_by_level,
        ]
    )

    return h_minus_mixing_ratios_by_level


def calculate_h_minus_bound_free_crosssections(
    temperatures_in_K: Float[Array, " layer"],
    wavelengths_in_microns: Float[Array, " wavelength"],
    threshold_wavelength_in_microns: float = (
        H_MINUS_BOUND_FREE_THRESHOLD_WAVELENGTH_IN_MICRONS
    ),
) -> Float[Array, "wavelength layer"]:
    inverse_wavelength_differences_in_inverse_microns: Float[Array, " wavelength"] = (
        jnp.maximum(
            1.0 / wavelengths_in_microns - 1.0 / threshold_wavelength_in_microns, 0.0
        )
    )

    f_lambda: Float[Array, " wavelength"] = sum(
        C_n * inverse_wavelength_differences_in_inverse_microns ** ((n - 1) / 2)
        for n, C_n in enumerate(JOHN_1988_BOUND_FREE_COEFFICIENTS, start=1)
    )

    photodetachment_crosssections_in_cm2: Float[Array, " wavelength"] = (
        1.0e-18
        * wavelengths_in_microns**3
        * inverse_wavelength_differences_in_inverse_microns**1.5
        * f_lambda
    )

    photon_to_thermal_energy_ratios: Float[Array, "wavelength layer"] = (
        PLANCK_CONSTANT_IN_CGS
        * c
        / (wavelengths_in_microns[:, None] * MICRONS_TO_CM)
        / (BOLTZMANN_CONSTANT_IN_CGS * temperatures_in_K)
    )

    stimulated_emission_factors: Float[Array, "wavelength layer"] = 1.0 - jnp.exp(
        -photon_to_thermal_energy_ratios
    )

    bound_free_crosssections_in_cm2: Float[Array, "wavelength layer"] = (
        photodetachment_crosssections_in_cm2[:, None] * stimulated_emission_factors
    )

    return bound_free_crosssections_in_cm2


def calculate_john_1988_free_free_wavelength_terms(
    wavelengths_in_microns: Float[Array, " wavelength"],
    coefficients_by_n: tuple[tuple[float, ...], ...],
) -> Float[Array, "wavelength 6"]:
    A_n, B_n, C_n, D_n, E_n, F_n = jnp.array(coefficients_by_n).T

    wavelengths: Float[Array, "wavelength 1"] = wavelengths_in_microns[:, None]

    wavelength_terms: Float[Array, "wavelength 6"] = (
        wavelengths**2 * A_n
        + B_n
        + C_n / wavelengths
        + D_n / wavelengths**2
        + E_n / wavelengths**3
        + F_n / wavelengths**4
    )

    return wavelength_terms


def calculate_h_minus_free_free_absorption_coefficients(
    temperatures_in_K: Float[Array, " layer"],
    wavelengths_in_microns: Float[Array, " wavelength"],
) -> Float[Array, "wavelength layer"]:
    long_wavelength_terms: Float[Array, "wavelength 6"] = (
        calculate_john_1988_free_free_wavelength_terms(
            wavelengths_in_microns,
            JOHN_1988_FREE_FREE_COEFFICIENTS_ABOVE_0p3645_MICRONS,
        )
    )
    short_wavelength_terms: Float[Array, "wavelength 6"] = (
        calculate_john_1988_free_free_wavelength_terms(
            wavelengths_in_microns,
            JOHN_1988_FREE_FREE_COEFFICIENTS_FROM_0p1823_TO_0p3645_MICRONS,
        )
    )

    wavelengths: Float[Array, "wavelength 1"] = wavelengths_in_microns[:, None]

    wavelength_terms: Float[Array, "wavelength 6"] = jnp.where(
        wavelengths > JOHN_1988_FREE_FREE_BRANCH_WAVELENGTH_IN_MICRONS,
        long_wavelength_terms,
        jnp.where(
            wavelengths > JOHN_1988_FREE_FREE_SHORTEST_WAVELENGTH_IN_MICRONS,
            short_wavelength_terms,
            0.0,
        ),
    )

    thetas: Float[Array, " layer"] = jnp.clip(
        5040.0 / temperatures_in_K,
        JOHN_1988_FREE_FREE_MINIMUM_THETA,
        JOHN_1988_FREE_FREE_MAXIMUM_THETA,
    )
    temperature_terms: Float[Array, "layer 6"] = thetas[:, None] ** (
        jnp.arange(2, 8) / 2
    )

    absorption_coefficients_in_cm4_per_dyne: Float[Array, "wavelength layer"] = (
        1.0e-29 * (wavelength_terms @ temperature_terms.T)
    )

    absorption_coefficients_in_cm5: Float[Array, "wavelength layer"] = (
        absorption_coefficients_in_cm4_per_dyne
        * BOLTZMANN_CONSTANT_IN_CGS
        * temperatures_in_K
    )

    return absorption_coefficients_in_cm5


def calculate_h2_minus_free_free_absorption_coefficients(
    temperatures_in_K: Float[Array, " layer"],
    wavelengths_in_microns: Float[Array, " wavelength"],
) -> Float[Array, "wavelength layer"]:
    table_log10_wavelengths_in_microns: Float[np.ndarray, " table_wavelength"] = (
        np.log10(np.array(BELL_1980_WAVELENGTHS_IN_ANGSTROMS) * 1.0e-4)[::-1]
    )
    table_log10_coefficients_in_cm4_per_dyne: Float[
        np.ndarray, "table_theta table_wavelength"
    ] = np.log10(
        np.array(BELL_1980_H2_MINUS_FREE_FREE_COEFFICIENTS_IN_1E_MINUS_26_CM4_PER_DYNE)
        * 1.0e-26
    )[:, ::-1]

    log10_wavelengths_in_microns: Float[Array, " wavelength"] = jnp.log10(
        wavelengths_in_microns
    )

    log10_coefficients_by_table_theta: Float[Array, "table_theta wavelength"] = (
        jnp.stack(
            [
                jnp.interp(
                    log10_wavelengths_in_microns,
                    table_log10_wavelengths_in_microns,
                    table_log10_coefficients,
                )
                for table_log10_coefficients in (
                    table_log10_coefficients_in_cm4_per_dyne
                )
            ]
        )
    )

    log10_coefficients_by_table_theta = log10_coefficients_by_table_theta + 2 * (
        jnp.maximum(
            log10_wavelengths_in_microns - table_log10_wavelengths_in_microns[-1], 0.0
        )
    )

    table_thetas: Float[Array, " table_theta"] = jnp.array(BELL_1980_THETAS)
    thetas: Float[Array, " layer"] = jnp.clip(
        5040.0 / temperatures_in_K, table_thetas[0], table_thetas[-1]
    )

    upper_theta_indices: Int[Array, " layer"] = jnp.clip(
        jnp.searchsorted(table_thetas, thetas, side="right"), 1, len(table_thetas) - 1
    )
    lower_theta_indices: Int[Array, " layer"] = upper_theta_indices - 1

    upper_theta_weights: Float[Array, " layer"] = (
        thetas - table_thetas[lower_theta_indices]
    ) / (table_thetas[upper_theta_indices] - table_thetas[lower_theta_indices])

    log10_coefficients_in_cm4_per_dyne: Float[Array, "wavelength layer"] = (
        log10_coefficients_by_table_theta[lower_theta_indices].T
        * (1.0 - upper_theta_weights)
        + log10_coefficients_by_table_theta[upper_theta_indices].T * upper_theta_weights
    )

    absorption_coefficients_in_cm5: Float[Array, "wavelength layer"] = (
        10.0**log10_coefficients_in_cm4_per_dyne
        * BOLTZMANN_CONSTANT_IN_CGS
        * temperatures_in_K
    )

    return absorption_coefficients_in_cm5


@dataclass(frozen=True)
class HMinusOpacityFactors:
    h_minus_free_free_factor: Float[Array, " layer"]  # [cm^-3]
    h2_minus_free_free_factor: Float[Array, " layer"]  # [cm^-3]
    h_minus_bound_free_factor: Float[Array, " layer"]  # [dimensionless]


def calculate_h_minus_opacity_factors(
    h_minus_number_densities_by_layer: Float[Array, "3 layer"],
    filler_number_densities_by_layer: Float[Array, " layer"],
    h2_filler_fraction: float = 0.83,
) -> HMinusOpacityFactors:
    """
    n_h n_e / n_filler, n_h2 n_e / n_filler (n_h2 = 0.83 of an h2he filler), and n_h-
    / n_filler by layer, as in the xarray function.
    """
    h_number_densities, h_minus_number_densities, electron_number_densities = (
        h_minus_number_densities_by_layer
    )

    h2_number_densities: Float[Array, " layer"] = (
        filler_number_densities_by_layer * h2_filler_fraction
    )

    h_minus_opacity_factors: HMinusOpacityFactors = HMinusOpacityFactors(
        h_minus_free_free_factor=(
            h_number_densities
            * electron_number_densities
            / filler_number_densities_by_layer
        ),
        h2_minus_free_free_factor=(
            h2_number_densities
            * electron_number_densities
            / filler_number_densities_by_layer
        ),
        h_minus_bound_free_factor=(
            h_minus_number_densities / filler_number_densities_by_layer
        ),
    )

    return h_minus_opacity_factors


def compile_anionic_opacity_crosssections(
    h_minus_opacity_factors: HMinusOpacityFactors,
    temperatures_by_layer: Float[Array, " layer"],
    wavelengths_in_microns: Float[Array, " wavelength"],
) -> Float[Array, "wavelength layer"]:
    """
    The sum of the three anionic cross-sections times their factors, per filler
    molecule, (wavelength, layer).
    """
    h_minus_bound_free_crosssections: Float[Array, "wavelength layer"] = (
        calculate_h_minus_bound_free_crosssections(
            temperatures_by_layer, wavelengths_in_microns
        )
    )
    h_minus_free_free_absorption_coefficients: Float[Array, "wavelength layer"] = (
        calculate_h_minus_free_free_absorption_coefficients(
            temperatures_by_layer, wavelengths_in_microns
        )
    )
    h2_minus_free_free_absorption_coefficients: Float[Array, "wavelength layer"] = (
        calculate_h2_minus_free_free_absorption_coefficients(
            temperatures_by_layer, wavelengths_in_microns
        )
    )

    total_anionic_opacity: Float[Array, "wavelength layer"] = (
        h_minus_opacity_factors.h_minus_bound_free_factor
        * h_minus_bound_free_crosssections
        + h_minus_opacity_factors.h_minus_free_free_factor
        * h_minus_free_free_absorption_coefficients
        + h_minus_opacity_factors.h2_minus_free_free_factor
        * h2_minus_free_free_absorption_coefficients
    )

    return total_anionic_opacity
