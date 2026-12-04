from typing import Final

import numpy as np
import xarray as xr
from jaxtyping import Float, Int

from potluck.basic_types import (
    DataArrayWithDimensions,
    DatasetWithDimensions,
    PressureDimension,
    WavelengthDimension,
)
from potluck.constants_and_conversions import (
    BOLTZMANN_CONSTANT_IN_CGS,
    ELECTRON_MASS_IN_G,
    ELECTRON_VOLT_TO_ERGS,
    HYDROGEN_MASS_IN_G,
    MICRONS_TO_CM,
    PLANCK_CONSTANT_IN_CGS,
    c,
)
from potluck.material.absorbing.h_minus_reference_data import (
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
from potluck.xarray_functional_wrappers import Dimensionalize, set_result_name_and_units

H2_BINDING_ENERGY_IN_EV: Final[float] = 4.478
SODIUM_IONIZATION_ENERGY_IN_EV: Final[float] = 5.139
POTASSIUM_IONIZATION_ENERGY_IN_EV: Final[float] = 4.341
H_MINUS_BINDING_ENERGY_IN_EV: Final[float] = 0.754


# TODO: docstring
@set_result_name_and_units(result_names="H-_bound-free", units="cm^2")
@Dimensionalize(
    argument_dimensions=((PressureDimension,), (WavelengthDimension,)),
    result_dimensions=((WavelengthDimension, PressureDimension),),
)
def calculate_h_minus_bound_free_crosssections(
    temperatures_in_K: Float[np.ndarray, " layer"],
    wavelengths_in_microns: Float[np.ndarray, " wavelength"],
    threshold_wavelength_in_microns: float = (
        H_MINUS_BOUND_FREE_THRESHOLD_WAVELENGTH_IN_MICRONS
    ),
) -> Float[np.ndarray, "wavelength layer"]:
    inverse_wavelength_differences_in_inverse_microns: Float[
        np.ndarray, " wavelength"
    ] = np.maximum(
        1.0 / wavelengths_in_microns - 1.0 / threshold_wavelength_in_microns, 0.0
    )

    f_lambda: Float[np.ndarray, " wavelength"] = sum(
        C_n * inverse_wavelength_differences_in_inverse_microns ** ((n - 1) / 2)
        for n, C_n in enumerate(JOHN_1988_BOUND_FREE_COEFFICIENTS, start=1)
    )

    photodetachment_crosssections_in_cm2: Float[np.ndarray, " wavelength"] = (
        1.0e-18
        * wavelengths_in_microns**3
        * inverse_wavelength_differences_in_inverse_microns**1.5
        * f_lambda
    )

    photon_to_thermal_energy_ratios: Float[np.ndarray, "wavelength layer"] = (
        PLANCK_CONSTANT_IN_CGS
        * c
        / (wavelengths_in_microns[:, np.newaxis] * MICRONS_TO_CM)
        / (BOLTZMANN_CONSTANT_IN_CGS * temperatures_in_K)
    )

    stimulated_emission_factors: Float[np.ndarray, "wavelength layer"] = 1.0 - np.exp(
        -photon_to_thermal_energy_ratios
    )

    bound_free_crosssections_in_cm2: Float[np.ndarray, "wavelength layer"] = (
        photodetachment_crosssections_in_cm2[:, np.newaxis]
        * stimulated_emission_factors
    )

    return bound_free_crosssections_in_cm2


def calculate_john_1988_free_free_wavelength_terms(
    wavelengths_in_microns: Float[np.ndarray, " wavelength"],
    coefficients_by_n: tuple[tuple[float, ...], ...],
) -> Float[np.ndarray, "wavelength 6"]:
    A_n, B_n, C_n, D_n, E_n, F_n = np.array(coefficients_by_n).T

    wavelengths: Float[np.ndarray, "wavelength 1"] = wavelengths_in_microns[
        :, np.newaxis
    ]

    wavelength_terms: Float[np.ndarray, "wavelength 6"] = (
        wavelengths**2 * A_n
        + B_n
        + C_n / wavelengths
        + D_n / wavelengths**2
        + E_n / wavelengths**3
        + F_n / wavelengths**4
    )

    return wavelength_terms


# TODO: docstring
@set_result_name_and_units(result_names="H-_free-free", units="cm^5")
@Dimensionalize(
    argument_dimensions=((PressureDimension,), (WavelengthDimension,)),
    result_dimensions=((WavelengthDimension, PressureDimension),),
)
def calculate_h_minus_free_free_absorption_coefficients(
    temperatures_in_K: Float[np.ndarray, " layer"],
    wavelengths_in_microns: Float[np.ndarray, " wavelength"],
) -> Float[np.ndarray, "wavelength layer"]:
    long_wavelength_terms: Float[np.ndarray, "wavelength 6"] = (
        calculate_john_1988_free_free_wavelength_terms(
            wavelengths_in_microns,
            JOHN_1988_FREE_FREE_COEFFICIENTS_ABOVE_0p3645_MICRONS,
        )
    )
    short_wavelength_terms: Float[np.ndarray, "wavelength 6"] = (
        calculate_john_1988_free_free_wavelength_terms(
            wavelengths_in_microns,
            JOHN_1988_FREE_FREE_COEFFICIENTS_FROM_0p1823_TO_0p3645_MICRONS,
        )
    )

    wavelengths: Float[np.ndarray, "wavelength 1"] = wavelengths_in_microns[
        :, np.newaxis
    ]

    wavelength_terms: Float[np.ndarray, "wavelength 6"] = np.where(
        wavelengths > JOHN_1988_FREE_FREE_BRANCH_WAVELENGTH_IN_MICRONS,
        long_wavelength_terms,
        np.where(
            wavelengths > JOHN_1988_FREE_FREE_SHORTEST_WAVELENGTH_IN_MICRONS,
            short_wavelength_terms,
            0.0,
        ),
    )

    thetas: Float[np.ndarray, " layer"] = np.clip(
        5040.0 / temperatures_in_K,
        JOHN_1988_FREE_FREE_MINIMUM_THETA,
        JOHN_1988_FREE_FREE_MAXIMUM_THETA,
    )
    temperature_terms: Float[np.ndarray, "layer 6"] = thetas[:, np.newaxis] ** (
        np.arange(2, 8) / 2
    )

    absorption_coefficients_in_cm4_per_dyne: Float[np.ndarray, "wavelength layer"] = (
        1.0e-29 * (wavelength_terms @ temperature_terms.T)
    )

    absorption_coefficients_in_cm5: Float[np.ndarray, "wavelength layer"] = (
        absorption_coefficients_in_cm4_per_dyne
        * BOLTZMANN_CONSTANT_IN_CGS
        * temperatures_in_K
    )

    return absorption_coefficients_in_cm5


# TODO: docstring
@set_result_name_and_units(result_names="H2-_free-free", units="cm^5")
@Dimensionalize(
    argument_dimensions=((PressureDimension,), (WavelengthDimension,)),
    result_dimensions=((WavelengthDimension, PressureDimension),),
)
def calculate_h2_minus_free_free_absorption_coefficients(
    temperatures_in_K: Float[np.ndarray, " layer"],
    wavelengths_in_microns: Float[np.ndarray, " wavelength"],
) -> Float[np.ndarray, "wavelength layer"]:
    table_log10_wavelengths_in_microns: Float[np.ndarray, " table_wavelength"] = (
        np.log10(np.array(BELL_1980_WAVELENGTHS_IN_ANGSTROMS) * 1.0e-4)[::-1]
    )
    table_log10_coefficients_in_cm4_per_dyne: Float[
        np.ndarray, "table_theta table_wavelength"
    ] = np.log10(
        np.array(BELL_1980_H2_MINUS_FREE_FREE_COEFFICIENTS_IN_1E_MINUS_26_CM4_PER_DYNE)
        * 1.0e-26
    )[:, ::-1]

    log10_wavelengths_in_microns: Float[np.ndarray, " wavelength"] = np.log10(
        wavelengths_in_microns
    )

    log10_coefficients_by_table_theta: Float[np.ndarray, "table_theta wavelength"] = (
        np.stack(
            [
                np.interp(
                    log10_wavelengths_in_microns,
                    table_log10_wavelengths_in_microns,
                    table_log10_coefficients,
                )
                for table_log10_coefficients in table_log10_coefficients_in_cm4_per_dyne
            ]
        )
    )

    log10_coefficients_by_table_theta: Float[np.ndarray, "table_theta wavelength"] = (
        log10_coefficients_by_table_theta
        + 2
        * np.maximum(
            log10_wavelengths_in_microns - table_log10_wavelengths_in_microns[-1], 0.0
        )
    )

    table_thetas: Float[np.ndarray, " table_theta"] = np.array(BELL_1980_THETAS)
    thetas: Float[np.ndarray, " layer"] = np.clip(
        5040.0 / temperatures_in_K, table_thetas[0], table_thetas[-1]
    )

    upper_theta_indices: Int[np.ndarray, " layer"] = np.clip(
        np.searchsorted(table_thetas, thetas, side="right"), 1, len(table_thetas) - 1
    )
    lower_theta_indices: Int[np.ndarray, " layer"] = upper_theta_indices - 1

    upper_theta_weights: Float[np.ndarray, " layer"] = (
        thetas - table_thetas[lower_theta_indices]
    ) / (table_thetas[upper_theta_indices] - table_thetas[lower_theta_indices])

    log10_coefficients_in_cm4_per_dyne: Float[np.ndarray, "wavelength layer"] = (
        log10_coefficients_by_table_theta[lower_theta_indices].T
        * (1.0 - upper_theta_weights)
        + log10_coefficients_by_table_theta[upper_theta_indices].T * upper_theta_weights
    )

    absorption_coefficients_in_cm5: Float[np.ndarray, "wavelength layer"] = (
        10.0**log10_coefficients_in_cm4_per_dyne
        * BOLTZMANN_CONSTANT_IN_CGS
        * temperatures_in_K
    )

    return absorption_coefficients_in_cm5


def calculate_h_minus_mixing_ratios(
    gas_chemistry: DatasetWithDimensions[" pressure"],
    temperatures_by_level: DataArrayWithDimensions[" pressure"],
    total_number_densities: DataArrayWithDimensions[" pressure"],
    h2_filler_species: str = "h2he",
    h2_filler_fraction: float = 0.83,
) -> DatasetWithDimensions[" pressure"]:
    gas_number_densities: DatasetWithDimensions[" pressure"] = (
        gas_chemistry * total_number_densities
    )

    h2_filler_original_number_density: DataArrayWithDimensions[" pressure"] = (
        gas_number_densities[h2_filler_species]
    )
    h2_original_number_density: DataArrayWithDimensions[" pressure"] = (
        h2_filler_original_number_density * h2_filler_fraction
    )

    thermal_energies_in_ergs: DataArrayWithDimensions[" pressure"] = (
        BOLTZMANN_CONSTANT_IN_CGS * temperatures_by_level
    )

    H2_dissociation_saha_component: DataArrayWithDimensions[" pressure"] = (
        (
            (np.pi * HYDROGEN_MASS_IN_G * thermal_energies_in_ergs)
            / PLANCK_CONSTANT_IN_CGS**2
        )
        ** (3 / 2)
    ).assign_attrs(units="cm^-3")

    H2_dissociation_constant: DataArrayWithDimensions[" pressure"] = (
        H2_dissociation_saha_component
        * np.exp(
            -H2_BINDING_ENERGY_IN_EV * ELECTRON_VOLT_TO_ERGS / thermal_energies_in_ergs
        )
    ).rename("K_dis_H2")

    H_number_density: DataArrayWithDimensions[" pressure"] = (
        np.sqrt(h2_original_number_density * H2_dissociation_constant)
        .rename("h")
        .assign_attrs(units="cm^-3")
    )

    partition_function_ratio: float = (
        1 / 2
    )  # TODO: check comment. okay approximation for alkalis

    # "quantum concentration" for electrons
    saha_temperature_component: DataArrayWithDimensions[" pressure"] = (
        (
            (
                2
                * (2 * np.pi * ELECTRON_MASS_IN_G * thermal_energies_in_ergs)
                / PLANCK_CONSTANT_IN_CGS**2
            )
            ** (3 / 2)
        )
        .rename("saha_temperature_component")
        .assign_attrs(units="cm^-3")
    )

    alkali_ionization_energies_in_ergs: dict[str, float] = {
        "na": SODIUM_IONIZATION_ENERGY_IN_EV * ELECTRON_VOLT_TO_ERGS,
        "k": POTASSIUM_IONIZATION_ENERGY_IN_EV * ELECTRON_VOLT_TO_ERGS,
    }

    alkali_saha_constants: dict[str, DataArrayWithDimensions[" pressure"]] = {
        species_name: (
            partition_function_ratio
            * saha_temperature_component
            * np.exp(-ionization_energy_in_ergs / thermal_energies_in_ergs)
        )
        for species_name, ionization_energy_in_ergs in (
            alkali_ionization_energies_in_ergs.items()
        )
    }

    ionization_weighted_alkali_number_densities: DataArrayWithDimensions[
        "alkali pressure"
    ] = xr.concat(
        [
            saha_constant * gas_number_densities[species_name]
            for species_name, saha_constant in alkali_saha_constants.items()
            if species_name in gas_number_densities.data_vars
        ],
        dim="alkali",
    )

    electron_number_density: DataArrayWithDimensions[" pressure"] = (
        np.sqrt(ionization_weighted_alkali_number_densities.sum(dim="alkali"))
        .rename("e-")
        .assign_attrs(units="cm^-3")
    )

    H_to_Hminus_partition_function_ratio: float = 2

    Hminus_saha_constants: DataArrayWithDimensions[" pressure"] = (
        (
            H_to_Hminus_partition_function_ratio
            * saha_temperature_component
            * np.exp(
                -H_MINUS_BINDING_ENERGY_IN_EV
                * ELECTRON_VOLT_TO_ERGS
                / thermal_energies_in_ergs
            )
        )
        .rename("saha_const_H-")
        .assign_attrs(units="cm^-3")
    )

    Hminus_number_density: DataArrayWithDimensions[" pressure"] = (
        ((H_number_density * electron_number_density) / Hminus_saha_constants)
        .rename("h-")
        .assign_attrs(units="cm^-3")
    )

    hminus_mixing_ratios: DatasetWithDimensions[" pressure"] = xr.Dataset(
        {
            "h": (H_number_density / total_number_densities).assign_attrs(
                units="dimensionless"
            ),
            "h-": (Hminus_number_density / total_number_densities).assign_attrs(
                units="dimensionless"
            ),
            "e-": (electron_number_density / total_number_densities).assign_attrs(
                units="dimensionless"
            ),
        }
    )

    return hminus_mixing_ratios


def calculate_h_minus_opacity_factors(
    h_minus_number_densities_by_layer: DatasetWithDimensions[" pressure"],
    filler_number_densities_by_layer: DataArrayWithDimensions[" pressure"],
    h2_filler_fraction: float = 0.83,
) -> DatasetWithDimensions[" pressure"]:
    h2_number_densities: DataArrayWithDimensions[" pressure"] = (
        filler_number_densities_by_layer * h2_filler_fraction
    )

    h_minus_free_free_factor: DataArrayWithDimensions[" pressure"] = (
        (
            (
                h_minus_number_densities_by_layer["h"]
                * h_minus_number_densities_by_layer["e-"]
            )
            / filler_number_densities_by_layer
        )
        .rename("h_minus_free_free_factor")
        .assign_attrs(units="cm^-3")
    )

    h2_minus_free_free_factor: DataArrayWithDimensions[" pressure"] = (
        (
            (h2_number_densities * h_minus_number_densities_by_layer["e-"])
            / filler_number_densities_by_layer
        )
        .rename("h2_minus_free_free_factor")
        .assign_attrs(units="cm^-3")
    )

    h_minus_bound_free_factor: DataArrayWithDimensions[" pressure"] = (
        (h_minus_number_densities_by_layer["h-"] / filler_number_densities_by_layer)
        .rename("h_minus_bound_free_factor")
        .assign_attrs(units="dimensionless")
    )

    h_minus_opacity_factors: DatasetWithDimensions[" pressure"] = xr.Dataset(
        {
            "h_minus_free_free_factor": h_minus_free_free_factor,
            "h2_minus_free_free_factor": h2_minus_free_free_factor,
            "h_minus_bound_free_factor": h_minus_bound_free_factor,
        }
    )

    return h_minus_opacity_factors


def compile_anionic_opacity_crosssections(
    h_minus_opacity_factors: DatasetWithDimensions[" pressure"],
    temperatures_by_layer: DataArrayWithDimensions[" pressure"],
    wavelengths_in_microns: DataArrayWithDimensions[" wavelength"],
) -> DataArrayWithDimensions["pressure wavelength"]:
    h_minus_bound_free_crosssections: DataArrayWithDimensions["wavelength pressure"] = (
        calculate_h_minus_bound_free_crosssections(
            temperatures_by_layer, wavelengths_in_microns
        )
    )
    h_minus_free_free_absorption_coefficients: DataArrayWithDimensions[
        "wavelength pressure"
    ] = calculate_h_minus_free_free_absorption_coefficients(
        temperatures_by_layer, wavelengths_in_microns
    )
    h2_minus_free_free_absorption_coefficients: DataArrayWithDimensions[
        "wavelength pressure"
    ] = calculate_h2_minus_free_free_absorption_coefficients(
        temperatures_by_layer, wavelengths_in_microns
    )

    h_minus_bound_free_opacities: DataArrayWithDimensions["pressure wavelength"] = (
        (
            h_minus_opacity_factors.h_minus_bound_free_factor
            * h_minus_bound_free_crosssections
        )
        .rename("h-_bound-free")
        .assign_attrs(units="cm^2 / molecule")
    )
    h_minus_free_free_opacities: DataArrayWithDimensions["pressure wavelength"] = (
        (
            h_minus_opacity_factors.h_minus_free_free_factor
            * h_minus_free_free_absorption_coefficients
        )
        .rename("h-_free-free")
        .assign_attrs(units="cm^2 / molecule")
    )
    h2_minus_free_free_opacities: DataArrayWithDimensions["pressure wavelength"] = (
        (
            h_minus_opacity_factors.h2_minus_free_free_factor
            * h2_minus_free_free_absorption_coefficients
        )
        .rename("h2-_free-free")
        .assign_attrs(units="cm^2 / molecule")
    )

    total_anionic_opacity: DataArrayWithDimensions["pressure wavelength"] = (
        (
            h_minus_bound_free_opacities
            + h_minus_free_free_opacities
            + h2_minus_free_free_opacities
        )
        .rename("h-h2-")
        .assign_attrs(units="cm^2 / molecule")
    )

    return total_anionic_opacity
