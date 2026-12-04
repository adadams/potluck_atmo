from collections.abc import Callable, Sequence
from time import time

import jax
import numpy as np
import xarray as xr
from jax import Array
from jaxtyping import Float

from potluck.basic_types import (
    DataArrayWithDimensions,
    PressureDimension,
    WavelengthDimension,
)
from potluck.material.scattering.scattering_types import TwoStreamScatteringCoefficients
from potluck.xarray_functional_wrappers import Dimensionalize

REFERENCE_FREQUENCY_IN_HZ: float = 5.0872638e14
C_IN_CGS: float = 2.99792458e10


# TODO: check comment. Note: don't need to specify dimensionality of any default
# arguments, since xarray will know how to use it.
@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension,),
        (
            PressureDimension,
            WavelengthDimension,
        ),
    ),
    result_dimensions=(
        (
            PressureDimension,
            WavelengthDimension,
        ),
    ),
)
def calculate_rayleigh_scattering_crosssections(
    wavelengths_in_cm: float | Float[np.ndarray, " wavelength"],
    crosssections: float | Float[np.ndarray, "layer wavelength"],
    reference_frequency: float = REFERENCE_FREQUENCY_IN_HZ,
) -> float | Float[np.ndarray, "layer wavelength"]:
    frequencies: float | Float[np.ndarray, " wavelength"] = C_IN_CGS / wavelengths_in_cm

    return crosssections * (frequencies / reference_frequency) ** 4


@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension,),
        (
            # PressureDimension,
            WavelengthDimension,
        ),
        (PressureDimension,),
    ),
    result_dimensions=(
        (
            WavelengthDimension,
            PressureDimension,
        ),
    ),
)
@jax.jit
def calculate_rayleigh_scattering_attenuation_coefficients(
    wavelengths_in_cm: float | Float[Array | np.ndarray, " wavelength"],
    rayleigh_scattering_crosssections: float | Float[Array | np.ndarray, " wavelength"],
    number_density: Float[Array | np.ndarray, " layer"],
) -> Float[Array, "wavelength layer"]:
    return (rayleigh_scattering_crosssections * number_density[:, np.newaxis]).T


def calculate_two_stream_scattering_components(
    wavelengths_in_cm: DataArrayWithDimensions[" wavelength"],
    # scattering_crosssections: xr.DataArray,
    number_density: DataArrayWithDimensions["species pressure"],
    # reference_frequency: float = REFERENCE_FREQUENCY_IN_HZ,
) -> TwoStreamScatteringCoefficients:
    start_time: float = time()
    if "h2" in number_density.species:
        rayleigh_scattering_crosssections: DataArrayWithDimensions[" wavelength"] = (
            calculate_H2_rayleigh_scattering_crosssections_in_cm2(
                wavelengths_in_angstroms=wavelengths_in_cm * 1e8
            )
        )

        rayleigh_scattering_attenuation_coefficients: DataArrayWithDimensions[
            "species wavelength pressure"
        ] = calculate_rayleigh_scattering_attenuation_coefficients(
            wavelengths_in_cm,
            rayleigh_scattering_crosssections,
            number_density.sel(species=["h2"]),
        )

    # TODO: this is technically a hard-coding of a fixed H2/He molar ratio.
    elif "h2he" in number_density.species:
        rayleigh_scattering_crosssections: DataArrayWithDimensions[" wavelength"] = (
            0.83
            * calculate_H2_rayleigh_scattering_crosssections_in_cm2(
                wavelengths_in_angstroms=wavelengths_in_cm * 1e8
            )
        )

        rayleigh_scattering_attenuation_coefficients: DataArrayWithDimensions[
            "species wavelength pressure"
        ] = calculate_rayleigh_scattering_attenuation_coefficients(
            wavelengths_in_cm,
            rayleigh_scattering_crosssections,
            number_density.sel(species=["h2he"]),
        )

    else:
        raise ValueError(
            "Rayleigh scattering needs h2 or h2he among the species, "
            "since it is calculated from the H2 cross-sections only."
        )

    end_time: float = time()
    print(f"Rayleigh scattering took {end_time - start_time} seconds")

    forward_scattering_attentuation_coefficients: DataArrayWithDimensions[
        "species wavelength pressure"
    ] = 0.5 * rayleigh_scattering_attenuation_coefficients

    backward_scattering_attentuation_coefficients: DataArrayWithDimensions[
        "species wavelength pressure"
    ] = 0.5 * rayleigh_scattering_attenuation_coefficients

    return TwoStreamScatteringCoefficients(
        forward_scattering_attentuation_coefficients,
        backward_scattering_attentuation_coefficients,
    )


@jax.jit
def calculate_rayleigh_scattering_crosssections_from_refractive_indices(
    wavelengths_in_cm: float | Float[Array | np.ndarray, " wavelength"],
    number_density: float | Float[Array | np.ndarray, ""],
    refractive_indices: float | Float[Array | np.ndarray, " wavelength"],
    King_correction_factor: float | Float[Array | np.ndarray, ""],
) -> Float[Array, " wavelength"]:
    """
    sigma(nu) = (24 pi^3 nu^4 / N^2) * ((n^2 - 1)/(n^2 + 2))^2 * F_k(nu)
    where sigma(nu) is the Rayleigh scattering cross section,
    n = n(nu) is the refractive index,
    and F_k(nu) is the King correction factor which accounts for depolarization.
    (From Thalman et. al. 2014, Equation 1)
    """

    wavenumbers_in_per_cm: float | Float[Array, " wavelength"] = 1 / wavelengths_in_cm

    return (
        (24 * np.pi**3 * wavenumbers_in_per_cm**4 / number_density**2)
        * ((refractive_indices**2 - 1) / (refractive_indices**2 + 2)) ** 2
        * King_correction_factor
    )


def calculate_H2_rayleigh_scattering_crosssections_in_cm2(
    wavelengths_in_angstroms: float | Float[np.ndarray, " wavelength"],
) -> float | Float[np.ndarray, " wavelength"]:
    """
    From Dalgarno & Williams (1962), Equation 3.
    Neglects terms of order lambda^10.
    """

    return (
        8.14e-13 * wavelengths_in_angstroms ** (-4)
        + 1.28e-6 * wavelengths_in_angstroms ** (-6)
        + 1.61 * wavelengths_in_angstroms ** (-8)
    )


def calculate_He_rayleigh_scattering_crosssections_in_cm2(
    wavelengths_in_angstroms: float | Float[np.ndarray, " wavelength"],
) -> float | Float[np.ndarray, " wavelength"]:
    return (
        5.484e-14
        * wavelengths_in_angstroms ** (-4)
        * (1 + 2.44e5 * wavelengths_in_angstroms ** (-2)) ** 2
    )


REFRACTIVE_INDEX_REFERENCE_NUMBER_DENSITY_IN_PER_CM3: float = 2.6867805e19

H2O_DEPOLARIZATION_RATIO: float = 0.17

KING_CORRECTION_FACTORS: dict[str, float] = {
    "h2o": (6 + 3 * H2O_DEPOLARIZATION_RATIO) / (6 - 7 * H2O_DEPOLARIZATION_RATIO),
    "ch4": 1.0,  # Sneep & Ubachs (2005), section 5.2
    "co2": 1.1364,  # Sneep & Ubachs (2005)
    "so2": 1.062638,  # Bogaard et al. (1978), as in POSEIDON
}

# TODO: confirm. The static polarizability of SO2 (CRC Handbook), used because no
# TODO: check comment. dispersion formula for SO2 gas is at hand (nor in TauREx or pRT). Compared with the
# Sneep & Ubachs dispersion formula, the static value underestimates the CH4
# cross-section by about 20% in the visible.
SO2_STATIC_POLARIZABILITY_IN_CM3: float = 3.72e-24


def calculate_H2O_refractive_indices(
    wavelengths_in_cm: float | Float[np.ndarray, " wavelength"],
) -> float | Float[np.ndarray, " wavelength"]:
    wavenumbers_squared_in_per_micron2: float | Float[np.ndarray, " wavelength"] = (
        1e-4 / wavelengths_in_cm
    ) ** 2

    air_refractivities: float | Float[np.ndarray, " wavelength"] = 0.05792105 / (
        238.0185 - wavenumbers_squared_in_per_micron2
    ) + 0.00167917 / (57.362 - wavenumbers_squared_in_per_micron2)

    refractive_indices: float | Float[np.ndarray, " wavelength"] = (
        1 + 0.85 * air_refractivities
    )

    return refractive_indices


def calculate_CH4_refractive_indices(
    wavelengths_in_cm: float | Float[np.ndarray, " wavelength"],
) -> float | Float[np.ndarray, " wavelength"]:
    wavenumbers_in_per_cm: float | Float[np.ndarray, " wavelength"] = (
        1 / wavelengths_in_cm
    )

    refractive_indices: float | Float[np.ndarray, " wavelength"] = 1 + 1e-8 * (
        46662.0 + 4.02e-6 * wavenumbers_in_per_cm**2
    )

    return refractive_indices


def calculate_CO2_refractive_indices(
    wavelengths_in_cm: float | Float[np.ndarray, " wavelength"],
) -> float | Float[np.ndarray, " wavelength"]:
    wavenumbers_squared_in_per_micron2: float | Float[np.ndarray, " wavelength"] = (
        1e-4 / wavelengths_in_cm
    ) ** 2

    refractive_indices: float | Float[np.ndarray, " wavelength"] = (
        1
        + 6.991e-2 / (166.175 - wavenumbers_squared_in_per_micron2)
        + 1.44720e-3 / (79.609 - wavenumbers_squared_in_per_micron2)
        + 6.42941e-5 / (56.3064 - wavenumbers_squared_in_per_micron2)
        + 5.21306e-5 / (46.0196 - wavenumbers_squared_in_per_micron2)
    )

    return refractive_indices


def calculate_refractive_index_from_polarizability(
    polarizability_in_cm3: float,
    number_density_in_per_cm3: float = REFRACTIVE_INDEX_REFERENCE_NUMBER_DENSITY_IN_PER_CM3,
) -> float:
    lorentz_lorenz_term: float = (
        4 * np.pi * number_density_in_per_cm3 * polarizability_in_cm3 / 3
    )

    refractive_index: float = np.sqrt(
        (1 + 2 * lorentz_lorenz_term) / (1 - lorentz_lorenz_term)
    )

    return refractive_index


def calculate_SO2_refractive_indices(
    wavelengths_in_cm: float | Float[np.ndarray, " wavelength"],
) -> float | Float[np.ndarray, " wavelength"]:
    refractive_indices: float | Float[np.ndarray, " wavelength"] = np.full_like(
        np.asarray(wavelengths_in_cm, dtype=np.float64),
        calculate_refractive_index_from_polarizability(
            SO2_STATIC_POLARIZABILITY_IN_CM3
        ),
    )

    return refractive_indices


REFRACTIVE_INDEX_FUNCTIONS: dict[
    str,
    Callable[
        [float | Float[np.ndarray, " wavelength"]],
        float | Float[np.ndarray, " wavelength"],
    ],
] = {
    "h2o": calculate_H2O_refractive_indices,
    "ch4": calculate_CH4_refractive_indices,
    "co2": calculate_CO2_refractive_indices,
    "so2": calculate_SO2_refractive_indices,
}


def calculate_molecular_rayleigh_scattering_crosssections_in_cm2(
    wavelengths_in_cm: float | Float[np.ndarray, " wavelength"], species: str
) -> float | Float[np.ndarray, " wavelength"]:
    if species not in REFRACTIVE_INDEX_FUNCTIONS:
        raise ValueError(
            f"No refractive index is available for Rayleigh scattering by {species}."
        )

    refractive_indices: float | Float[np.ndarray, " wavelength"] = (
        REFRACTIVE_INDEX_FUNCTIONS[species](wavelengths_in_cm)
    )

    rayleigh_scattering_crosssections: float | Float[np.ndarray, " wavelength"] = (
        np.asarray(
            calculate_rayleigh_scattering_crosssections_from_refractive_indices(
                wavelengths_in_cm,
                REFRACTIVE_INDEX_REFERENCE_NUMBER_DENSITY_IN_PER_CM3,
                refractive_indices,
                KING_CORRECTION_FACTORS[species],
            )
        )
    )

    return rayleigh_scattering_crosssections


H2HE_FILLER_H2_FRACTION: float = 0.83


def calculate_rayleigh_scattering_crosssections_by_species(
    wavelengths_in_cm: DataArrayWithDimensions[" wavelength"],
    species_names: Sequence[str],
) -> DataArrayWithDimensions["species wavelength"]:
    wavelengths_in_angstroms: Float[np.ndarray, " wavelength"] = (
        wavelengths_in_cm.to_numpy() * 1e8
    )

    crosssections_by_species: list[Float[np.ndarray, " wavelength"]] = []
    for species in species_names:
        if species == "h2":
            species_crosssections: Float[np.ndarray, " wavelength"] = (
                calculate_H2_rayleigh_scattering_crosssections_in_cm2(
                    wavelengths_in_angstroms
                )
            )

        elif species == "he":
            species_crosssections: Float[np.ndarray, " wavelength"] = (
                calculate_He_rayleigh_scattering_crosssections_in_cm2(
                    wavelengths_in_angstroms
                )
            )

        elif species == "h2he":
            species_crosssections: Float[np.ndarray, " wavelength"] = (
                H2HE_FILLER_H2_FRACTION
                * calculate_H2_rayleigh_scattering_crosssections_in_cm2(
                    wavelengths_in_angstroms
                )
                + (1 - H2HE_FILLER_H2_FRACTION)
                * calculate_He_rayleigh_scattering_crosssections_in_cm2(
                    wavelengths_in_angstroms
                )
            )

        elif species in REFRACTIVE_INDEX_FUNCTIONS:
            species_crosssections: Float[np.ndarray, " wavelength"] = (
                calculate_molecular_rayleigh_scattering_crosssections_in_cm2(
                    wavelengths_in_cm.to_numpy(), species
                )
            )

        else:
            print(f"No Rayleigh scattering is included for {species}.")
            species_crosssections: Float[np.ndarray, " wavelength"] = np.zeros_like(
                wavelengths_in_angstroms
            )

        crosssections_by_species.append(species_crosssections)

    rayleigh_scattering_crosssections: DataArrayWithDimensions["species wavelength"] = (
        xr.DataArray(
            data=np.stack(crosssections_by_species),
            dims=("species", "wavelength"),
            coords={"species": list(species_names), "wavelength": wavelengths_in_cm},
            name="rayleigh_scattering_crosssections",
            attrs={"units": "cm^2"},
        )
    )

    return rayleigh_scattering_crosssections
