from collections.abc import Callable, Mapping, Sequence
from typing import Final

import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float

from potluck.common.constants_and_conversions import BOLTZMANN_CONSTANT_IN_CGS
from potluck.physics.material.gases.molecular_metrics import H2HE_FILLER_H2_FRACTION

H_MOLECULAR_WEIGHT_IN_AMU: Final[float] = 1.01
H_MINUS_MOLECULAR_WEIGHT_IN_AMU: Final[float] = 1.01
ELECTRON_MOLECULAR_WEIGHT_IN_AMU: Final[float] = 0.0005485799094

H_MINUS_SPECIES_ORDER: Final[tuple[str, ...]] = ("h", "h-", "e-")

ASPLUND_SOLAR_ELEMENTAL_ABUNDANCES_RELATIVE_TO_H: Final[Mapping[str, float]] = {
    "h": 1.0,
    "he": 0.08203515,
    "c": 0.0002884,
    "n": 6.761e-05,
    "o": 0.00048978,
    "na": 8.51e-06,
    "mg": 3.548e-05,
    "al": 2.69e-06,
    "si": 3.236e-05,
    "p": 2.6e-07,
    "s": 1.318e-05,
    "cl": 2e-07,
    "k": 1.2e-07,
    "ca": 2e-06,
    "ti": 9e-08,
    "v": 1e-08,
    "cr": 4.2e-07,
    "fe": 2.884e-05,
}

SODIUM_FRACTION_OF_ALKALIS: Final[float] = 0.9863841089712179

ATOMS_PER_MOLECULE_BY_ELEMENT: Final[Mapping[str, Mapping[str, float]]] = {
    "h": {
        "h2o": 2,
        "ch4": 4,
        "c2h6": 6,
        "nh3": 3,
        "h2s": 2,
        "crh": 1,
        "feh": 1,
        "hcn": 1,
        "ph3": 3,
        "h": 1,
        "h-": 1,
        "h2": 2,
        "h2only": 2,
        "h2he": 2,
        "h2heh-": 3,
    },
    "he": {"h2he": 1, "h2heh-": 1, "he": 1},
    "c": {"ch4": 1, "c2h6": 2, "co": 1, "12co": 1, "13co": 1, "co2": 1, "hcn": 1},
    "n": {"nh3": 1, "hcn": 1, "n2": 2},
    "o": {
        "h2o": 1,
        "co": 1,
        "12co": 1,
        "13co": 1,
        "co2": 2,
        "so2": 2,
        "tio": 1,
        "vo": 1,
        "mgsio3": 3,
        "mg2sio4": 4,
        "al2o3": 3,
    },
    "na": {
        "Burrows_alk": SODIUM_FRACTION_OF_ALKALIS,
        "Lupu_alk": SODIUM_FRACTION_OF_ALKALIS,
        "na": 1,
        "na2s": 2,
    },
    "mg": {"mg": 1, "mgsio3": 1, "mg2sio4": 2},
    "al": {"al2o3": 2},
    "si": {"si": 1, "mgsio3": 1, "mg2sio4": 1},
    "p": {"ph3": 1},
    "s": {"h2s": 1, "so2": 1, "na2s": 1},
    "cl": {},
    "k": {
        "Burrows_alk": 1 - SODIUM_FRACTION_OF_ALKALIS,
        "Lupu_alk": 1 - SODIUM_FRACTION_OF_ALKALIS,
        "k": 1,
    },
    "ca": {},
    "ti": {"tio": 1},
    "v": {"vo": 1},
    "cr": {"crh": 1},
    "fe": {"fe": 1, "feh": 1},
}

SOLAR_METALLICITY_RATIO: Final[float] = (
    sum(
        abundance
        for element, abundance in ASPLUND_SOLAR_ELEMENTAL_ABUNDANCES_RELATIVE_TO_H.items()
        if element not in ("h", "he")
    )
    / ASPLUND_SOLAR_ELEMENTAL_ABUNDANCES_RELATIVE_TO_H["h"]
)


def calculate_total_number_density(
    pressures_in_cgs: Float[Array, "*shape"], temperatures_in_K: Float[Array, "*shape"]
) -> Float[Array, "*shape"]:
    """P / (k_B T)."""
    total_number_densities: Float[Array, "*shape"] = pressures_in_cgs / (
        BOLTZMANN_CONSTANT_IN_CGS * temperatures_in_K
    )

    return total_number_densities


def mixing_ratios_to_number_densities_by_species(
    mixing_ratios: Float[Array, "species layer"],
    pressures_in_cgs: Float[Array, " layer"],
    temperatures_in_K: Float[Array, " layer"],
) -> Float[Array, "species layer"]:
    """Mixing ratios times the total number density, by layer."""
    total_number_densities: Float[Array, " layer"] = calculate_total_number_density(
        pressures_in_cgs, temperatures_in_K
    )

    number_densities: Float[Array, "species layer"] = (
        mixing_ratios * total_number_densities[None, :]
    )

    return number_densities


def calculate_mean_molecular_weight(
    mixing_ratios_by_level: Float[Array, "species level"],
    h_minus_mixing_ratios_by_level: Float[Array, "3 level"],
    molecular_weights_in_amu: Float[Array, " species"],
    h_molecular_weight_in_amu: float = H_MOLECULAR_WEIGHT_IN_AMU,
    h_minus_molecular_weight_in_amu: float = H_MINUS_MOLECULAR_WEIGHT_IN_AMU,
    electron_molecular_weight_in_amu: float = ELECTRON_MOLECULAR_WEIGHT_IN_AMU,
) -> Float[Array, " level"]:
    """
    The mixing-ratio-weighted molecular weight over all species (including the
    filler), plus the h, h-, and e- contributions.
    """
    weighted_molecular_weights: Float[Array, " level"] = jnp.sum(
        mixing_ratios_by_level * molecular_weights_in_amu[:, None], axis=0
    )

    mean_molecular_weights_in_amu: Float[Array, " level"] = (
        weighted_molecular_weights
        + h_minus_mixing_ratios_by_level[0] * h_molecular_weight_in_amu
        + h_minus_mixing_ratios_by_level[1] * h_minus_molecular_weight_in_amu
        + h_minus_mixing_ratios_by_level[2] * electron_molecular_weight_in_amu
    )

    return mean_molecular_weights_in_amu


# TODO: docstring (no description yet).
def count_atoms_of_element(
    species_names: Sequence[str], element: str
) -> Float[np.ndarray, " species"]:
    atoms_per_molecule: Mapping[str, float] = ATOMS_PER_MOLECULE_BY_ELEMENT[element]

    atom_counts: Float[np.ndarray, " species"] = np.array(
        [atoms_per_molecule.get(species_name, 0.0) for species_name in species_names],
        dtype=np.float64,
    )

    return atom_counts


# TODO: docstring (no description yet).
def count_metal_atoms(species_names: Sequence[str]) -> Float[np.ndarray, " species"]:
    metal_elements: list[str] = [
        element
        for element in ATOMS_PER_MOLECULE_BY_ELEMENT
        if element not in ("h", "he")
    ]

    metal_atom_counts: Float[np.ndarray, " species"] = np.zeros(
        len(species_names), dtype=np.float64
    )

    for metal_element in metal_elements:
        metal_atom_counts += count_atoms_of_element(species_names, metal_element)

    return metal_atom_counts


def count_hydrogen_atoms_with_filler_composition(
    species_names: Sequence[str],
    filler_species: str,
    h2_filler_fraction: float,
) -> Float[np.ndarray, " species"]:
    """
    H atoms per molecule, with the `h2he` filler at 2 x its H2 fraction rather than 2.
    """
    hydrogen_atom_counts: Float[np.ndarray, " species"] = count_atoms_of_element(
        species_names, "h"
    )
    if filler_species == "h2he" and filler_species in species_names:
        hydrogen_atom_counts[list(species_names).index(filler_species)] = (
            2.0 * h2_filler_fraction
        )

    return hydrogen_atom_counts


def generate_C_to_O_ratio_and_metallicity_function(
    gas_species_order: Sequence[str],
    filler_species: str = "h2he",
    h2_filler_fraction: float = H2HE_FILLER_H2_FRACTION,
    h_minus_species_order: Sequence[str] = H_MINUS_SPECIES_ORDER,
) -> Callable[
    [Float[Array, "species layer"], Float[Array, "3 layer"] | None],
    tuple[Float[Array, ""], Float[Array, ""]],
]:
    """
    Returns a jittable function of the (species, layer) number densities and the (3,
    layer) H- product densities. That function gives C/O and [M/H] = log10((metal atoms
    / H atoms) / (solar metal / solar H)), counting atoms over all species and all
    layers.
    """
    gas_metal_atoms: Float[Array, " species"] = jnp.array(
        count_metal_atoms(gas_species_order)
    )
    gas_hydrogen_atoms: Float[Array, " species"] = jnp.array(
        count_hydrogen_atoms_with_filler_composition(
            gas_species_order, filler_species, h2_filler_fraction
        )
    )
    gas_carbon_atoms: Float[Array, " species"] = jnp.array(
        count_atoms_of_element(gas_species_order, "c")
    )
    gas_oxygen_atoms: Float[Array, " species"] = jnp.array(
        count_atoms_of_element(gas_species_order, "o")
    )

    h_minus_metal_atoms: Float[Array, " 3"] = jnp.array(
        count_metal_atoms(h_minus_species_order)
    )
    h_minus_hydrogen_atoms: Float[Array, " 3"] = jnp.array(
        count_atoms_of_element(h_minus_species_order, "h")
    )
    h_minus_carbon_atoms: Float[Array, " 3"] = jnp.array(
        count_atoms_of_element(h_minus_species_order, "c")
    )
    h_minus_oxygen_atoms: Float[Array, " 3"] = jnp.array(
        count_atoms_of_element(h_minus_species_order, "o")
    )

    def calculate_C_to_O_ratio_and_metallicity(
        number_densities: Float[Array, "species layer"],
        h_minus_number_densities: Float[Array, "3 layer"] | None,
    ) -> tuple[Float[Array, ""], Float[Array, ""]]:
        number_of_metal_atoms: Float[Array, ""] = jnp.sum(
            number_densities * gas_metal_atoms[:, None]
        )
        number_of_hydrogen_atoms: Float[Array, ""] = jnp.sum(
            number_densities * gas_hydrogen_atoms[:, None]
        )
        number_of_carbon_atoms: Float[Array, ""] = jnp.sum(
            number_densities * gas_carbon_atoms[:, None]
        )
        number_of_oxygen_atoms: Float[Array, ""] = jnp.sum(
            number_densities * gas_oxygen_atoms[:, None]
        )

        if h_minus_number_densities is not None:
            number_of_metal_atoms: Float[Array, ""] = number_of_metal_atoms + jnp.sum(
                h_minus_number_densities * h_minus_metal_atoms[:, None]
            )
            number_of_hydrogen_atoms: Float[Array, ""] = (
                number_of_hydrogen_atoms
                + jnp.sum(h_minus_number_densities * h_minus_hydrogen_atoms[:, None])
            )
            number_of_carbon_atoms: Float[Array, ""] = number_of_carbon_atoms + jnp.sum(
                h_minus_number_densities * h_minus_carbon_atoms[:, None]
            )
            number_of_oxygen_atoms: Float[Array, ""] = number_of_oxygen_atoms + jnp.sum(
                h_minus_number_densities * h_minus_oxygen_atoms[:, None]
            )

        C_to_O_ratio: Float[Array, ""] = number_of_carbon_atoms / jnp.where(
            number_of_oxygen_atoms > 0, number_of_oxygen_atoms, 1e-300
        )

        metallicity_ratio: Float[Array, ""] = number_of_metal_atoms / jnp.where(
            number_of_hydrogen_atoms > 0, number_of_hydrogen_atoms, 1e-300
        )

        metallicity: Float[Array, ""] = jnp.log10(
            metallicity_ratio / SOLAR_METALLICITY_RATIO
        )

        return C_to_O_ratio, metallicity

    return calculate_C_to_O_ratio_and_metallicity
