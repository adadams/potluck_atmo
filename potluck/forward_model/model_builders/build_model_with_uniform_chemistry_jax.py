from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Final

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

from potluck.common.constants_and_conversions import (
    AMU_IN_GRAMS,
    JUPITER_RADIUS_IN_CM,
    PARSEC_TO_CM,
)
from potluck.physics.material.absorbing.Hminus_functions_jax import (
    calculate_h_minus_mixing_ratios,
)
from potluck.physics.material.gases.molecular_metrics import MOLECULAR_WEIGHTS
from potluck.physics.material.gases.molecular_metrics_jax import (
    ELECTRON_MOLECULAR_WEIGHT_IN_AMU,
    H_MINUS_MOLECULAR_WEIGHT_IN_AMU,
    H_MOLECULAR_WEIGHT_IN_AMU,
    calculate_mean_molecular_weight,
    calculate_total_number_density,
    mixing_ratios_to_number_densities_by_species,
)
from potluck.physics.material.mixing_ratios_jax import generate_uniform_mixing_ratios
from potluck.physics.radiative_transfer.calculate_RT_jax import JAXDynamicInputs
from potluck.physics.temperature.models_jax import (
    TemperatureModelName,
    calculate_smoothing_sigma,
    create_temperature_nodes_from_samples,
    general_piette_function,
    superimpose_gaussian_temperature_bump,
)
from potluck.physics.vertical.altitude_jax import (
    altitudes_by_level_to_path_lengths,
    calculate_altitude_profile,
    convert_data_by_level_to_by_layer,
)
from potluck.physics.vertical.density import (
    calculate_mass_from_radius_and_surface_gravity,
)

DEFAULT_LOG10_PRESSURE_NODES_IN_CGS: Final[tuple[float, ...]] = (
    2,
    3,
    4,
    5,
    6,
    6.5,
    7,
    7.5,
    8,
)

PHOTOSPHERIC_TEMPERATURE_PARAMETER_NAME: Final[str] = "photospheric_temperature_3bar"
SHALLOWER_TEMPERATURE_PARAMETER_NAMES: Final[tuple[str, ...]] = (
    "scaled_temperature_1bar",
    "scaled_temperature_0p1bar",
    "scaled_temperature_0p01bar",
    "scaled_temperature_0p001bar",
    "scaled_temperature_0p0001bar",
)
DEEPER_TEMPERATURE_PARAMETER_NAMES: Final[tuple[str, ...]] = (
    "scaled_temperature_10bar",
    "scaled_temperature_30bar",
    "scaled_temperature_100bar",
)
TEMPERATURE_BUMP_PARAMETER_NAMES: Final[tuple[str, ...]] = (
    "temperature_bump_increase",
    "temperature_bump_log10_pressure",
    "temperature_bump_log10_pressure_width",
)


@dataclass
class FixedVerticalStructureInputs:
    log_pressures_by_level: Float[Array, " level"]
    pressures_by_level: Float[Array, " level"]  # [barye]
    pressures_by_layer: Float[Array, " layer"]  # [barye]
    log_pressures_by_layer: Float[Array, " layer"]

    log_pressure_nodes: Float[Array, " node"]
    lower_temperature_bound: float
    upper_temperature_bound: float
    photospheric_index: int
    smoothing_parameter: float

    species_molecular_weights_in_amu: Float[Array, " species"]
    h_molecular_weight_in_amu: float = H_MOLECULAR_WEIGHT_IN_AMU
    h_minus_molecular_weight_in_amu: float = H_MINUS_MOLECULAR_WEIGHT_IN_AMU
    electron_molecular_weight_in_amu: float = ELECTRON_MOLECULAR_WEIGHT_IN_AMU
    filler_molecular_weight_in_amu: float = MOLECULAR_WEIGHTS["h2he"]

    filler_species: str = "h2he"
    h2_filler_fraction: float = 0.83

    distance_to_system_in_cm: float = 0.0

    temperature_model_name: TemperatureModelName = "monotonic"
    maximum_temperature_node_step: float = 600.0

    species_order: list = field(default_factory=list)


def build_fixed_vertical_structure_inputs(
    shallowest_log10_pressure_in_bar: float = -4.0,
    deepest_log10_pressure_in_bar: float = 2.0,
    number_of_levels: int = 101,
    log_pressure_nodes: Float[np.ndarray, " node"] | None = None,
    lower_temperature_bound: float = 75.0,
    upper_temperature_bound: float = 4000.0,
    photospheric_index: int = 5,
    smoothing_parameter: float = 0.3,
    temperature_model_name: TemperatureModelName = "monotonic",
    maximum_temperature_node_step: float = 600.0,
    species_order: list[str] | None = None,
    species_molecular_weights_in_amu: Float[np.ndarray, " species"] | None = None,
    filler_species: str = "h2he",
    distance_to_system_in_parsecs: float = 0.0,
) -> FixedVerticalStructureInputs:
    log_pressures_by_level_in_bar: Float[np.ndarray, " level"] = np.linspace(
        shallowest_log10_pressure_in_bar,
        deepest_log10_pressure_in_bar,
        number_of_levels,
    )
    log_pressures_by_level_in_cgs: Float[np.ndarray, " level"] = (
        log_pressures_by_level_in_bar + 6.0
    )
    pressures_by_level_in_cgs: Float[np.ndarray, " level"] = (
        10.0**log_pressures_by_level_in_cgs
    )

    pressures_by_layer_in_cgs: Float[np.ndarray, " layer"] = np.sqrt(
        pressures_by_level_in_cgs[1:] * pressures_by_level_in_cgs[:-1]
    )
    log_pressures_by_layer_in_cgs: Float[np.ndarray, " layer"] = 0.5 * (
        log_pressures_by_level_in_cgs[1:] + log_pressures_by_level_in_cgs[:-1]
    )

    if log_pressure_nodes is None:
        log_pressure_nodes: Float[np.ndarray, " node"] = np.array(
            DEFAULT_LOG10_PRESSURE_NODES_IN_CGS, dtype=np.float64
        )

    fixed_vertical_structure_inputs: FixedVerticalStructureInputs = (
        FixedVerticalStructureInputs(
            log_pressures_by_level=jnp.array(log_pressures_by_level_in_cgs),
            pressures_by_level=jnp.array(pressures_by_level_in_cgs),
            pressures_by_layer=jnp.array(pressures_by_layer_in_cgs),
            log_pressures_by_layer=jnp.array(log_pressures_by_layer_in_cgs),
            log_pressure_nodes=jnp.array(log_pressure_nodes),
            lower_temperature_bound=lower_temperature_bound,
            upper_temperature_bound=upper_temperature_bound,
            photospheric_index=photospheric_index,
            smoothing_parameter=smoothing_parameter,
            temperature_model_name=temperature_model_name,
            maximum_temperature_node_step=maximum_temperature_node_step,
            species_molecular_weights_in_amu=jnp.array(
                species_molecular_weights_in_amu
            ),
            filler_species=filler_species,
            distance_to_system_in_cm=distance_to_system_in_parsecs * PARSEC_TO_CM,
            species_order=species_order,
        )
    )

    return fixed_vertical_structure_inputs


# TODO: docstring (no description yet).
@dataclass(frozen=True)
class FundamentalParameters:
    planet_radius_in_cm: Float[Array, ""]
    planet_mass_in_g: Float[Array, ""]


def build_default_fundamental_parameters(
    physical_parameters: Float[Array, " parameter"],
    parameter_indices: Mapping[str, int],
) -> FundamentalParameters:
    """
    Planet radius (in equatorial Jupiter radii, 7.1492e9 cm) and mass (from
    radius and gravity).
    """
    planet_radius_in_cm: Float[Array, ""] = (
        physical_parameters[parameter_indices["planet_radius_relative_to_jupiter"]]
        * JUPITER_RADIUS_IN_CM
    )

    planet_gravity_in_cgs: Float[Array, ""] = (
        10.0 ** physical_parameters[parameter_indices["log10_planet_gravity"]]
    )

    planet_mass_in_g: Float[Array, ""] = calculate_mass_from_radius_and_surface_gravity(
        planet_radius_in_cm, planet_gravity_in_cgs
    )

    return FundamentalParameters(planet_radius_in_cm, planet_mass_in_g)


def build_temperature_profile(
    physical_parameters: Float[Array, " parameter"],
    parameter_indices: Mapping[str, int],
    fixed_vertical_structure_inputs: FixedVerticalStructureInputs,
    smoothing_sigma: float,
) -> Float[Array, " level"]:
    """The temperature parameters, through the nodes, to the TP profile by level."""
    number_of_nodes: int = len(fixed_vertical_structure_inputs.log_pressure_nodes)
    number_of_shallower_nodes: int = fixed_vertical_structure_inputs.photospheric_index
    number_of_deeper_nodes: int = (
        number_of_nodes - 1 - fixed_vertical_structure_inputs.photospheric_index
    )

    shallower_parameter_indices: Int[Array, " shallower_node"] = jnp.array(
        [
            parameter_indices[parameter_name]
            for parameter_name in SHALLOWER_TEMPERATURE_PARAMETER_NAMES[
                :number_of_shallower_nodes
            ]
        ]
    )
    deeper_parameter_indices: Int[Array, " deeper_node"] = jnp.array(
        [
            parameter_indices[parameter_name]
            for parameter_name in DEEPER_TEMPERATURE_PARAMETER_NAMES[
                :number_of_deeper_nodes
            ]
        ]
    )

    temperature_nodes: Float[Array, " node"] = create_temperature_nodes_from_samples(
        physical_parameters[parameter_indices[PHOTOSPHERIC_TEMPERATURE_PARAMETER_NAME]],
        physical_parameters[shallower_parameter_indices],
        physical_parameters[deeper_parameter_indices],
        fixed_vertical_structure_inputs.lower_temperature_bound,
        fixed_vertical_structure_inputs.upper_temperature_bound,
        fixed_vertical_structure_inputs.photospheric_index,
        fixed_vertical_structure_inputs.temperature_model_name,
        fixed_vertical_structure_inputs.maximum_temperature_node_step,
    )

    temperatures_by_level: Float[Array, " level"] = general_piette_function(
        fixed_vertical_structure_inputs.log_pressures_by_level,
        fixed_vertical_structure_inputs.log_pressure_nodes,
        temperature_nodes,
        smoothing_sigma,
    )

    if fixed_vertical_structure_inputs.temperature_model_name == "monotonic_with_bump":
        temperatures_by_level: Float[Array, " level"] = (
            superimpose_gaussian_temperature_bump(
                fixed_vertical_structure_inputs.log_pressures_by_level,
                temperatures_by_level,
                *[
                    physical_parameters[parameter_indices[parameter_name]]
                    for parameter_name in TEMPERATURE_BUMP_PARAMETER_NAMES
                ],
            )
        )

    return temperatures_by_level


def build_uniform_gas_chemistry(
    physical_parameters: Float[Array, " parameter"],
    parameter_indices: Mapping[str, int],
    species_names: Sequence[str],
    filler_species: str,
) -> Float[Array, " species"]:
    """The uniform mixing ratios of the species without filler, plus the filler."""
    species_without_filler: list[str] = [
        species_name for species_name in species_names if species_name != filler_species
    ]

    filler_species_index: int = (
        species_names.index(filler_species) if filler_species in species_names else 0
    )

    uniform_log_mixing_ratios: Float[Array, " species_without_filler"] = jnp.array(
        [
            physical_parameters[
                parameter_indices[f"uniform_{species_name}_log_abundance"]
            ]
            for species_name in species_without_filler
        ]
    )

    mixing_ratios: Float[Array, " species"] = generate_uniform_mixing_ratios(
        uniform_log_mixing_ratios, species_names, filler_species_index
    )

    return mixing_ratios


# TODO: docstring (no description yet).
# A pytree, since it is returned from a jitted function.
@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "temperatures_by_level",
        "temperatures_by_layer",
        "number_densities_by_layer",
        "filler_number_densities_by_layer",
        "path_lengths",
        "planet_radius_in_cm",
        "h_minus_number_densities_by_layer",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class VerticalStructure:
    temperatures_by_level: Float[Array, " level"]
    temperatures_by_layer: Float[Array, " layer"]
    number_densities_by_layer: Float[Array, "species layer"]
    filler_number_densities_by_layer: Float[Array, " layer"]
    path_lengths: Float[Array, " layer"]
    planet_radius_in_cm: Float[Array, ""]
    h_minus_number_densities_by_layer: Float[Array, "3 layer"]


def compile_vertical_structure(
    temperatures_by_level: Float[Array, " level"],
    mixing_ratios: Float[Array, " species"],
    fundamental_parameters: FundamentalParameters,
    fixed_vertical_structure_inputs: FixedVerticalStructureInputs,
    filler_species_index: int,
    sodium_index: int | None,
    potassium_index: int | None,
) -> VerticalStructure:
    """
    Saha H- chemistry, mean molecular weight, altitudes, path lengths, and the layer
    temperatures and number densities. In this uniform-chemistry model the mixing ratios
    are the same at every level and layer.
    """
    number_of_species: int = mixing_ratios.shape[0]
    number_of_levels: int = (
        fixed_vertical_structure_inputs.log_pressures_by_level.shape[0]
    )
    number_of_layers: int = fixed_vertical_structure_inputs.pressures_by_layer.shape[0]

    pressures_by_level: Float[Array, " level"] = (
        fixed_vertical_structure_inputs.pressures_by_level
    )
    pressures_by_layer: Float[Array, " layer"] = (
        fixed_vertical_structure_inputs.pressures_by_layer
    )

    mixing_ratios_by_level: Float[Array, "species level"] = jnp.broadcast_to(
        mixing_ratios[:, None], (number_of_species, number_of_levels)
    )

    total_number_densities_by_level: Float[Array, " level"] = (
        calculate_total_number_density(pressures_by_level, temperatures_by_level)
    )

    h_minus_mixing_ratios_by_level: Float[Array, "3 level"] = (
        calculate_h_minus_mixing_ratios(
            mixing_ratios_by_level,
            temperatures_by_level,
            total_number_densities_by_level,
            filler_species_index,
            fixed_vertical_structure_inputs.h2_filler_fraction,
            sodium_index,
            potassium_index,
        )
    )

    mean_molecular_weights_in_g: Float[Array, " level"] = (
        calculate_mean_molecular_weight(
            mixing_ratios_by_level,
            h_minus_mixing_ratios_by_level,
            fixed_vertical_structure_inputs.species_molecular_weights_in_amu,
            fixed_vertical_structure_inputs.h_molecular_weight_in_amu,
            fixed_vertical_structure_inputs.h_minus_molecular_weight_in_amu,
            fixed_vertical_structure_inputs.electron_molecular_weight_in_amu,
        )
        * AMU_IN_GRAMS
    )

    altitudes_by_level_in_cm: Float[Array, " level"] = calculate_altitude_profile(
        fixed_vertical_structure_inputs.log_pressures_by_level,
        temperatures_by_level,
        mean_molecular_weights_in_g,
        fundamental_parameters.planet_radius_in_cm,
        fundamental_parameters.planet_mass_in_g,
    )

    path_lengths: Float[Array, " layer"] = altitudes_by_level_to_path_lengths(
        altitudes_by_level_in_cm
    )

    temperatures_by_layer: Float[Array, " layer"] = convert_data_by_level_to_by_layer(
        temperatures_by_level, pressures_by_level, pressures_by_layer
    )

    mixing_ratios_by_layer: Float[Array, "species layer"] = jnp.broadcast_to(
        mixing_ratios[:, None], (number_of_species, number_of_layers)
    )

    number_densities_by_layer: Float[Array, "species layer"] = (
        mixing_ratios_to_number_densities_by_species(
            mixing_ratios_by_layer, pressures_by_layer, temperatures_by_layer
        )
    )

    total_number_densities_by_layer: Float[Array, " layer"] = (
        calculate_total_number_density(pressures_by_layer, temperatures_by_layer)
    )

    filler_number_densities_by_layer: Float[Array, " layer"] = (
        mixing_ratios[filler_species_index] * total_number_densities_by_layer
    )

    h_minus_mixing_ratios_by_layer: Float[Array, "3 layer"] = jax.vmap(
        lambda h_minus_mixing_ratios_for_species: convert_data_by_level_to_by_layer(
            h_minus_mixing_ratios_for_species, pressures_by_level, pressures_by_layer
        )
    )(h_minus_mixing_ratios_by_level)

    h_minus_number_densities_by_layer: Float[Array, "3 layer"] = (
        h_minus_mixing_ratios_by_layer * total_number_densities_by_layer[None, :]
    )

    vertical_structure: VerticalStructure = VerticalStructure(
        temperatures_by_level=temperatures_by_level,
        temperatures_by_layer=temperatures_by_layer,
        number_densities_by_layer=number_densities_by_layer,
        filler_number_densities_by_layer=filler_number_densities_by_layer,
        path_lengths=path_lengths,
        planet_radius_in_cm=fundamental_parameters.planet_radius_in_cm,
        h_minus_number_densities_by_layer=h_minus_number_densities_by_layer,
    )

    return vertical_structure


def generate_vertical_structure_model(
    fixed_vertical_structure_inputs: FixedVerticalStructureInputs,
    parameter_indices: Mapping[str, int],
    species_names: Sequence[str],
    sodium_index: int | None = None,
    potassium_index: int | None = None,
) -> Callable[[Float[Array, " parameter"]], JAXDynamicInputs]:
    """
    Returns the function from the atmospheric parameters to
    `JAXDynamicInputs`. The array work is jitted, and the packing into the
    dataclass happens outside JIT.
    """
    filler_species_index: int = (
        species_names.index(fixed_vertical_structure_inputs.filler_species)
        if fixed_vertical_structure_inputs.filler_species in species_names
        else 0
    )

    smoothing_sigma: float = calculate_smoothing_sigma(
        fixed_vertical_structure_inputs.log_pressure_nodes,
        fixed_vertical_structure_inputs.log_pressures_by_level.shape[0],
        fixed_vertical_structure_inputs.smoothing_parameter,
    )

    def calculate_vertical_structure(
        physical_parameters: Float[Array, " parameter"],
    ) -> VerticalStructure:
        temperatures_by_level: Float[Array, " level"] = build_temperature_profile(
            physical_parameters,
            parameter_indices,
            fixed_vertical_structure_inputs,
            smoothing_sigma,
        )

        mixing_ratios: Float[Array, " species"] = build_uniform_gas_chemistry(
            physical_parameters,
            parameter_indices,
            species_names,
            fixed_vertical_structure_inputs.filler_species,
        )

        fundamental_parameters: FundamentalParameters = (
            build_default_fundamental_parameters(physical_parameters, parameter_indices)
        )

        vertical_structure: VerticalStructure = compile_vertical_structure(
            temperatures_by_level,
            mixing_ratios,
            fundamental_parameters,
            fixed_vertical_structure_inputs,
            filler_species_index,
            sodium_index,
            potassium_index,
        )

        return vertical_structure

    jitted_vertical_structure: Callable[
        [Float[Array, " parameter"]], VerticalStructure
    ] = jax.jit(calculate_vertical_structure)

    def vertical_structure_model(
        physical_parameters: Float[Array | np.ndarray, " parameter"],
    ) -> JAXDynamicInputs:
        vertical_structure: VerticalStructure = jitted_vertical_structure(
            physical_parameters
        )

        dynamic_inputs: JAXDynamicInputs = JAXDynamicInputs(
            temperatures_by_level=vertical_structure.temperatures_by_level,
            pressures_by_level=fixed_vertical_structure_inputs.pressures_by_level,
            temperatures_by_layer=vertical_structure.temperatures_by_layer,
            pressures_by_layer=fixed_vertical_structure_inputs.pressures_by_layer,
            number_densities=vertical_structure.number_densities_by_layer,
            filler_number_densities_by_layer=vertical_structure.filler_number_densities_by_layer,
            path_lengths=vertical_structure.path_lengths,
            planet_radius_in_cm=vertical_structure.planet_radius_in_cm,
            distance_to_system_in_cm=jnp.array(
                fixed_vertical_structure_inputs.distance_to_system_in_cm
            ),
            h_minus_number_densities=vertical_structure.h_minus_number_densities_by_layer,
        )

        return dynamic_inputs

    return vertical_structure_model
