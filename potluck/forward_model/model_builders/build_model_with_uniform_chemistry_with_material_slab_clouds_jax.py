from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Final

import jax
import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Float, Int

from potluck.common.constants_and_conversions import (
    AMU_IN_GRAMS,
    GRAVITATIONAL_CONSTANT_IN_CGS,
)
from potluck.forward_model.model_builders.build_model_with_uniform_chemistry_jax import (
    FixedVerticalStructureInputs,
    FundamentalParameters,
    build_default_fundamental_parameters,
    build_temperature_profile,
)
from potluck.physics.material.absorbing.Hminus_functions_jax import (
    calculate_h_minus_mixing_ratios,
)
from potluck.physics.material.clouds.cloud_metrics_jax import (
    DEFAULT_SLAB_EDGE_WIDTH_IN_DEX,
    calculate_cloud_number_densities_by_layer,
    calculate_log_normal_extinction_crosssection_per_particle,
    convert_cloud_remaining_fraction_to_thickness,
    convert_unit_optical_depth_pressure_to_cloud_top_and_mixing_ratio,
)
from potluck.physics.material.gases.molecular_metrics_jax import (
    calculate_mean_molecular_weight,
    calculate_total_number_density,
    mixing_ratios_to_number_densities_by_species,
)
from potluck.physics.material.mixing_ratios_jax import (
    calculate_two_level_mixing_ratios_by_species,
    generate_uniform_and_two_level_mixing_ratios_by_level,
)
from potluck.physics.radiative_transfer.calculate_RT_jax import (
    JAXDynamicInputsWithClouds,
)
from potluck.physics.temperature.models_jax import calculate_smoothing_sigma
from potluck.physics.vertical.altitude_jax import (
    altitudes_by_level_to_path_lengths,
    calculate_altitude_profile,
    convert_data_by_level_to_by_layer,
)

DEFAULT_TWO_LEVEL_TRANSITION_WIDTH_IN_DEX: Final[float] = 0.03

CLOUD_PARAMETER_KEYS: Final[tuple[str, ...]] = (
    "uniform_log_mixing_ratio",
    "cloud_top_log10_pressure",
    "cloud_thickness_relative_to_remaining_pressures",
    "cloud_log10_mean_particle_radius",
    "cloud_log10_particle_distribution_standard_deviation",
)

UNIT_OPTICAL_DEPTH_CLOUD_PARAMETER_KEYS: Final[tuple[str, ...]] = (
    "log10_unit_optical_depth_pressure",
    "top_pressure_fraction",
    *CLOUD_PARAMETER_KEYS[2:],
)
AREAL_FILLING_FRACTION_KEY: Final[str] = "areal_filling_fraction"


# TODO: docstring (no description yet).
@dataclass(frozen=True)
class TwoLevelGasChemistryIndices:
    shallow_log_abundance_indices: Int[Array, " two_level_species"]
    deep_log_abundance_indices: Int[Array, " two_level_species"]
    boundary_log10_pressure_indices: Int[Array, " two_level_species"]


# TODO: docstring (no description yet).
@dataclass(frozen=True)
class SlabCloudIndices:
    uniform_log_mixing_ratio_indices: Int[Array, " cloud_species"] | None
    cloud_top_log10_pressure_indices: Int[Array, " cloud_species"] | None
    cloud_thickness_indices: Int[Array, " cloud_species"]
    cloud_log10_mean_particle_radius_indices: Int[Array, " cloud_species"]
    cloud_log10_particle_distribution_standard_deviation_indices: Int[
        Array, " cloud_species"
    ]
    areal_filling_fraction_index: int | None
    patchy_cloud_species_mask: Float[Array, " cloud_species"]
    log10_unit_optical_depth_pressure_indices: Int[Array, " cloud_species"] | None = (
        None
    )
    top_pressure_fraction_indices: Int[Array, " cloud_species"] | None = None


# TODO: docstring (no description yet).
@dataclass(frozen=True)
class CloudReferenceExtinctionInputs:
    particle_radii_in_cm: Float[Array, " particle_radius"]
    particle_radius_bin_widths_in_cm: Float[Array, " particle_radius"]
    extinction_crosssections_in_cm2: Float[Array, "cloud_species particle_radius"]


def compile_slab_cloud_indices(
    cloud_parameter_indices: Mapping[str, Mapping[str, int]],
) -> SlabCloudIndices:
    cloud_species_names: list[str] = list(cloud_parameter_indices.keys())

    species_placed_by_unit_optical_depth: list[bool] = [
        UNIT_OPTICAL_DEPTH_CLOUD_PARAMETER_KEYS[0]
        in cloud_parameter_indices[cloud_species_name]
        for cloud_species_name in cloud_species_names
    ]
    if any(species_placed_by_unit_optical_depth) and not all(
        species_placed_by_unit_optical_depth
    ):
        raise ValueError(
            "All cloud species must share either a uniform_log_mixing_ratio"
            " or a log10_unit_optical_depth_pressure."
        )
    cloud_parameter_keys: tuple[str, ...] = (
        UNIT_OPTICAL_DEPTH_CLOUD_PARAMETER_KEYS
        if all(species_placed_by_unit_optical_depth)
        else CLOUD_PARAMETER_KEYS
    )

    indices_by_key: dict[str, Int[Array, " cloud_species"]] = {
        cloud_parameter_key: jnp.array(
            [
                cloud_parameter_indices[cloud_species_name][cloud_parameter_key]
                for cloud_species_name in cloud_species_names
            ]
        )
        for cloud_parameter_key in cloud_parameter_keys
    }

    patchy_cloud_species_mask: Float[Array, " cloud_species"] = jnp.array(
        [
            float(
                AREAL_FILLING_FRACTION_KEY
                in cloud_parameter_indices[cloud_species_name]
            )
            for cloud_species_name in cloud_species_names
        ]
    )

    areal_filling_fraction_indices: list[int] = [
        cloud_parameter_indices[cloud_species_name][AREAL_FILLING_FRACTION_KEY]
        for cloud_species_name in cloud_species_names
        if AREAL_FILLING_FRACTION_KEY in cloud_parameter_indices[cloud_species_name]
    ]

    slab_cloud_indices: SlabCloudIndices = SlabCloudIndices(
        uniform_log_mixing_ratio_indices=indices_by_key.get("uniform_log_mixing_ratio"),
        cloud_top_log10_pressure_indices=indices_by_key.get("cloud_top_log10_pressure"),
        cloud_thickness_indices=indices_by_key[
            "cloud_thickness_relative_to_remaining_pressures"
        ],
        cloud_log10_mean_particle_radius_indices=indices_by_key[
            "cloud_log10_mean_particle_radius"
        ],
        cloud_log10_particle_distribution_standard_deviation_indices=indices_by_key[
            "cloud_log10_particle_distribution_standard_deviation"
        ],
        log10_unit_optical_depth_pressure_indices=indices_by_key.get(
            "log10_unit_optical_depth_pressure"
        ),
        top_pressure_fraction_indices=indices_by_key.get("top_pressure_fraction"),
        areal_filling_fraction_index=(
            areal_filling_fraction_indices[0]
            if areal_filling_fraction_indices
            else None
        ),
        patchy_cloud_species_mask=patchy_cloud_species_mask,
    )

    return slab_cloud_indices


def compile_two_level_gas_chemistry_indices(
    two_level_parameter_indices: Mapping[str, Mapping[str, int]],
) -> TwoLevelGasChemistryIndices:
    two_level_species: list[str] = list(two_level_parameter_indices.keys())

    two_level_gas_chemistry_indices: TwoLevelGasChemistryIndices = (
        TwoLevelGasChemistryIndices(
            shallow_log_abundance_indices=jnp.array(
                [
                    two_level_parameter_indices[species]["shallow_log_abundance"]
                    for species in two_level_species
                ]
            ),
            deep_log_abundance_indices=jnp.array(
                [
                    two_level_parameter_indices[species]["deep_log_abundance"]
                    for species in two_level_species
                ]
            ),
            boundary_log10_pressure_indices=jnp.array(
                [
                    two_level_parameter_indices[species]["boundary_log10_pressure"]
                    for species in two_level_species
                ]
            ),
        )
    )

    return two_level_gas_chemistry_indices


def build_uniform_and_two_level_gas_chemistry(
    physical_parameters: Float[Array, " parameter"],
    uniform_gas_parameter_indices: Int[Array, " uniform_species"],
    two_level_gas_chemistry_indices: TwoLevelGasChemistryIndices | None,
    fixed_vertical_structure_inputs: FixedVerticalStructureInputs,
    filler_species_index: int,
    uniform_species_positions: Mapping[str, int],
    two_level_species_positions: Mapping[str, int],
    two_level_transition_width_in_dex: float,
) -> Float[Array, "species level"]:
    two_level_mixing_ratios_by_level: Float[Array, "two_level_species level"] | None = (
        calculate_two_level_mixing_ratios_by_species(
            physical_parameters[
                two_level_gas_chemistry_indices.shallow_log_abundance_indices
            ],
            physical_parameters[
                two_level_gas_chemistry_indices.deep_log_abundance_indices
            ],
            physical_parameters[
                two_level_gas_chemistry_indices.boundary_log10_pressure_indices
            ],
            fixed_vertical_structure_inputs.log_pressures_by_level,
            two_level_transition_width_in_dex,
        )
        if two_level_gas_chemistry_indices is not None
        else None
    )

    mixing_ratios_by_level: Float[Array, "species level"] = (
        generate_uniform_and_two_level_mixing_ratios_by_level(
            physical_parameters[uniform_gas_parameter_indices],
            two_level_mixing_ratios_by_level,
            fixed_vertical_structure_inputs.species_order,
            filler_species_index,
            uniform_species_positions,
            two_level_species_positions,
            fixed_vertical_structure_inputs.log_pressures_by_level.shape[0],
        )
    )

    return mixing_ratios_by_level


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
        "total_number_densities_by_layer",
        "mean_molecular_weights_by_level_in_g",
        "surface_gravity_in_cgs",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class VerticalStructureWithClouds:
    temperatures_by_level: Float[Array, " level"]
    temperatures_by_layer: Float[Array, " layer"]
    number_densities_by_layer: Float[Array, "species layer"]
    filler_number_densities_by_layer: Float[Array, " layer"]
    path_lengths: Float[Array, " layer"]
    planet_radius_in_cm: Float[Array, ""]
    h_minus_number_densities_by_layer: Float[Array, "3 layer"]
    total_number_densities_by_layer: Float[Array, " layer"]
    mean_molecular_weights_by_level_in_g: Float[Array, " level"]
    surface_gravity_in_cgs: Float[Array, ""]


def compile_vertical_structure_with_clouds(
    temperatures_by_level: Float[Array, " level"],
    mixing_ratios_by_level: Float[Array, "species level"],
    fundamental_parameters: FundamentalParameters,
    fixed_vertical_structure_inputs: FixedVerticalStructureInputs,
    filler_species_index: int,
    sodium_index: int | None,
    potassium_index: int | None,
) -> VerticalStructureWithClouds:
    """
    As in the cloud-free builder, except that the mixing ratios are interpolated to
    the layers.
    """
    pressures_by_level: Float[Array, " level"] = (
        fixed_vertical_structure_inputs.pressures_by_level
    )
    pressures_by_layer: Float[Array, " layer"] = (
        fixed_vertical_structure_inputs.pressures_by_layer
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

    mixing_ratios_by_layer: Float[Array, "species layer"] = jax.vmap(
        lambda mixing_ratios_for_species: convert_data_by_level_to_by_layer(
            mixing_ratios_for_species, pressures_by_level, pressures_by_layer
        )
    )(mixing_ratios_by_level)

    number_densities_by_layer: Float[Array, "species layer"] = (
        mixing_ratios_to_number_densities_by_species(
            mixing_ratios_by_layer, pressures_by_layer, temperatures_by_layer
        )
    )

    total_number_densities_by_layer: Float[Array, " layer"] = (
        calculate_total_number_density(pressures_by_layer, temperatures_by_layer)
    )

    filler_number_densities_by_layer: Float[Array, " layer"] = (
        mixing_ratios_by_layer[filler_species_index] * total_number_densities_by_layer
    )

    h_minus_mixing_ratios_by_layer: Float[Array, "3 layer"] = jax.vmap(
        lambda h_minus_mixing_ratios_for_species: convert_data_by_level_to_by_layer(
            h_minus_mixing_ratios_for_species, pressures_by_level, pressures_by_layer
        )
    )(h_minus_mixing_ratios_by_level)

    h_minus_number_densities_by_layer: Float[Array, "3 layer"] = (
        h_minus_mixing_ratios_by_layer * total_number_densities_by_layer[None, :]
    )

    vertical_structure: VerticalStructureWithClouds = VerticalStructureWithClouds(
        temperatures_by_level=temperatures_by_level,
        temperatures_by_layer=temperatures_by_layer,
        number_densities_by_layer=number_densities_by_layer,
        filler_number_densities_by_layer=filler_number_densities_by_layer,
        path_lengths=path_lengths,
        planet_radius_in_cm=fundamental_parameters.planet_radius_in_cm,
        h_minus_number_densities_by_layer=h_minus_number_densities_by_layer,
        total_number_densities_by_layer=total_number_densities_by_layer,
        mean_molecular_weights_by_level_in_g=mean_molecular_weights_in_g,
        surface_gravity_in_cgs=GRAVITATIONAL_CONSTANT_IN_CGS
        * fundamental_parameters.planet_mass_in_g
        / fundamental_parameters.planet_radius_in_cm**2,
    )

    return vertical_structure


# TODO: docstring (no description yet).
# A pytree, since it is returned from a jitted function.
@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "cloud_number_densities_by_layer",
        "cloud_mean_particle_radii",
        "cloud_log10_particle_distribution_standard_deviations",
        "areal_filling_fraction",
    ],
    meta_fields=[],
)
@dataclass(frozen=True)
class SlabCloudChemistry:
    cloud_number_densities_by_layer: Float[Array, "cloud_species layer"]
    cloud_mean_particle_radii: Float[Array, " cloud_species"]
    cloud_log10_particle_distribution_standard_deviations: Float[
        Array, " cloud_species"
    ]
    areal_filling_fraction: Float[Array, ""]


def build_uniform_slab_cloud_chemistry(
    physical_parameters: Float[Array, " parameter"],
    slab_cloud_indices: SlabCloudIndices,
    fixed_vertical_structure_inputs: FixedVerticalStructureInputs,
    total_number_densities_by_layer: Float[Array, " layer"],
    maximum_log10_pressure: float,
    slab_edge_width_in_dex: float,
    vertical_structure: VerticalStructureWithClouds | None = None,
    cloud_reference_extinction_inputs: CloudReferenceExtinctionInputs | None = None,
) -> SlabCloudChemistry:
    """
    Cloud number densities by layer, mean particle radii (10^log10 radius), the
    log-normal widths, and the areal filling fraction (1.0 if no species is patchy).
    """
    cloud_mean_particle_radii: Float[Array, " cloud_species"] = (
        10.0
        ** physical_parameters[
            slab_cloud_indices.cloud_log10_mean_particle_radius_indices
        ]
    )
    cloud_log_normal_widths: Float[Array, " cloud_species"] = physical_parameters[
        slab_cloud_indices.cloud_log10_particle_distribution_standard_deviation_indices
    ]

    if slab_cloud_indices.log10_unit_optical_depth_pressure_indices is None:
        cloud_top_log10_pressures: Float[Array, " cloud_species"] = physical_parameters[
            slab_cloud_indices.cloud_top_log10_pressure_indices
        ]
        log10_uniform_cloud_mixing_ratios: Float[Array, " cloud_species"] = (
            physical_parameters[slab_cloud_indices.uniform_log_mixing_ratio_indices]
        )
    else:
        cloud_top_log10_pressures, log10_uniform_cloud_mixing_ratios = (
            convert_unit_optical_depth_parameters_to_cloud_tops_and_mixing_ratios(
                physical_parameters,
                slab_cloud_indices,
                fixed_vertical_structure_inputs,
                vertical_structure,
                cloud_reference_extinction_inputs,
                cloud_mean_particle_radii,
                cloud_log_normal_widths,
            )
        )

    areal_filling_fraction: Float[Array, ""] = (
        physical_parameters[slab_cloud_indices.areal_filling_fraction_index]
        if slab_cloud_indices.areal_filling_fraction_index is not None
        else jnp.array(1.0)
    )

    cloud_log10_thicknesses: Float[Array, " cloud_species"] = (
        convert_cloud_remaining_fraction_to_thickness(
            cloud_top_log10_pressures,
            physical_parameters[slab_cloud_indices.cloud_thickness_indices],
            maximum_log10_pressure,
        )
    )

    cloud_number_densities_by_layer: Float[Array, "cloud_species layer"] = jax.vmap(
        lambda log10_uniform_cloud_mixing_ratio, cloud_top_log10_pressure, cloud_log10_thickness: (
            calculate_cloud_number_densities_by_layer(
                log10_uniform_cloud_mixing_ratio,
                cloud_top_log10_pressure,
                cloud_log10_thickness,
                fixed_vertical_structure_inputs.log_pressures_by_layer,
                total_number_densities_by_layer,
                slab_edge_width_in_dex,
            )
        )
    )(
        log10_uniform_cloud_mixing_ratios,
        cloud_top_log10_pressures,
        cloud_log10_thicknesses,
    )

    slab_cloud_chemistry: SlabCloudChemistry = SlabCloudChemistry(
        cloud_number_densities_by_layer=cloud_number_densities_by_layer,
        cloud_mean_particle_radii=cloud_mean_particle_radii,
        cloud_log10_particle_distribution_standard_deviations=cloud_log_normal_widths,
        areal_filling_fraction=areal_filling_fraction,
    )

    return slab_cloud_chemistry


# TODO: docstring (no description yet).
def convert_unit_optical_depth_parameters_to_cloud_tops_and_mixing_ratios(
    physical_parameters: Float[Array, " parameter"],
    slab_cloud_indices: SlabCloudIndices,
    fixed_vertical_structure_inputs: FixedVerticalStructureInputs,
    vertical_structure: VerticalStructureWithClouds,
    cloud_reference_extinction_inputs: CloudReferenceExtinctionInputs,
    cloud_mean_particle_radii: Float[Array, " cloud_species"],
    cloud_log_normal_widths: Float[Array, " cloud_species"],
) -> tuple[Float[Array, " cloud_species"], Float[Array, " cloud_species"]]:
    log10_unit_optical_depth_pressures: Float[Array, " cloud_species"] = (
        physical_parameters[
            slab_cloud_indices.log10_unit_optical_depth_pressure_indices
        ]
    )

    extinction_crosssections_per_particle: Float[Array, " cloud_species"] = jax.vmap(
        calculate_log_normal_extinction_crosssection_per_particle,
        in_axes=(0, 0, None, None, 0),
    )(
        cloud_mean_particle_radii,
        cloud_log_normal_widths,
        cloud_reference_extinction_inputs.particle_radii_in_cm,
        cloud_reference_extinction_inputs.particle_radius_bin_widths_in_cm,
        cloud_reference_extinction_inputs.extinction_crosssections_in_cm2,
    )

    # The mean molecular weight is nearly uniform with height here; take it at the
    # unit-optical-depth pressure (held to the model's pressure range).
    mean_molecular_weights_in_g: Float[Array, " cloud_species"] = jnp.interp(
        log10_unit_optical_depth_pressures,
        fixed_vertical_structure_inputs.log_pressures_by_level,
        vertical_structure.mean_molecular_weights_by_level_in_g,
    )

    cloud_top_log10_pressures, log10_uniform_cloud_mixing_ratios = jax.vmap(
        convert_unit_optical_depth_pressure_to_cloud_top_and_mixing_ratio,
        in_axes=(0, 0, 0, 0, None),
    )(
        log10_unit_optical_depth_pressures,
        physical_parameters[slab_cloud_indices.top_pressure_fraction_indices],
        extinction_crosssections_per_particle,
        mean_molecular_weights_in_g,
        vertical_structure.surface_gravity_in_cgs,
    )

    return cloud_top_log10_pressures, log10_uniform_cloud_mixing_ratios


def generate_vertical_structure_model_with_clouds(
    fixed_vertical_structure_inputs: FixedVerticalStructureInputs,
    parameter_indices: Mapping[str, int],
    cloud_parameter_indices: Mapping[str, Mapping[str, int]],
    sodium_index: int | None = None,
    potassium_index: int | None = None,
    slab_edge_width_in_dex: float = DEFAULT_SLAB_EDGE_WIDTH_IN_DEX,
    two_level_parameter_indices: Mapping[str, Mapping[str, int]] | None = None,
    two_level_transition_width_in_dex: float = DEFAULT_TWO_LEVEL_TRANSITION_WIDTH_IN_DEX,
    cloud_reference_extinction_inputs: CloudReferenceExtinctionInputs | None = None,
) -> Callable[[Float[Array, " parameter"]], JAXDynamicInputsWithClouds]:
    """
    Returns the function from the atmospheric parameters to
    `JAXDynamicInputsWithClouds`.
    """
    species_order: Sequence[str] = fixed_vertical_structure_inputs.species_order
    filler_species: str = fixed_vertical_structure_inputs.filler_species

    filler_species_index: int = (
        species_order.index(filler_species) if filler_species in species_order else 0
    )

    if sodium_index is None or potassium_index is None:
        sodium_index: int | None = (
            species_order.index("na") if "na" in species_order else None
        )
        potassium_index: int | None = (
            species_order.index("k") if "k" in species_order else None
        )

    two_level_species: list[str] = (
        list(two_level_parameter_indices.keys())
        if two_level_parameter_indices is not None
        else []
    )

    uniform_species: list[str] = [
        species_name
        for species_name in species_order
        if species_name != filler_species and species_name not in two_level_species
    ]

    uniform_gas_parameter_indices: Int[Array, " uniform_species"] = jnp.array(
        [
            parameter_indices[f"uniform_{species_name}_log_abundance"]
            for species_name in uniform_species
        ]
    )

    two_level_gas_chemistry_indices: TwoLevelGasChemistryIndices | None = (
        compile_two_level_gas_chemistry_indices(two_level_parameter_indices)
        if two_level_species
        else None
    )

    uniform_species_positions: dict[str, int] = {
        species_name: position for position, species_name in enumerate(uniform_species)
    }
    two_level_species_positions: dict[str, int] = {
        species_name: position
        for position, species_name in enumerate(two_level_species)
    }

    slab_cloud_indices: SlabCloudIndices = compile_slab_cloud_indices(
        cloud_parameter_indices
    )
    if (
        slab_cloud_indices.log10_unit_optical_depth_pressure_indices is not None
        and cloud_reference_extinction_inputs is None
    ):
        raise ValueError(
            "Clouds placed by their unit-optical-depth pressure need "
            "cloud_reference_extinction_inputs."
        )

    maximum_log10_pressure: float = float(
        fixed_vertical_structure_inputs.log_pressures_by_level[-1]
    )

    smoothing_sigma: float = calculate_smoothing_sigma(
        fixed_vertical_structure_inputs.log_pressure_nodes,
        len(fixed_vertical_structure_inputs.pressures_by_level),
        fixed_vertical_structure_inputs.smoothing_parameter,
    )

    def calculate_vertical_structure_with_clouds(
        physical_parameters: Float[Array, " parameter"],
    ) -> tuple[
        VerticalStructureWithClouds,
        SlabCloudChemistry,
        Float[Array, " cloud_species"],
    ]:
        temperatures_by_level: Float[Array, " level"] = build_temperature_profile(
            physical_parameters,
            parameter_indices,
            fixed_vertical_structure_inputs,
            smoothing_sigma,
        )

        mixing_ratios_by_level: Float[Array, "species level"] = (
            build_uniform_and_two_level_gas_chemistry(
                physical_parameters,
                uniform_gas_parameter_indices,
                two_level_gas_chemistry_indices,
                fixed_vertical_structure_inputs,
                filler_species_index,
                uniform_species_positions,
                two_level_species_positions,
                two_level_transition_width_in_dex,
            )
        )

        fundamental_parameters: FundamentalParameters = (
            build_default_fundamental_parameters(physical_parameters, parameter_indices)
        )

        vertical_structure: VerticalStructureWithClouds = (
            compile_vertical_structure_with_clouds(
                temperatures_by_level,
                mixing_ratios_by_level,
                fundamental_parameters,
                fixed_vertical_structure_inputs,
                filler_species_index,
                sodium_index,
                potassium_index,
            )
        )

        slab_cloud_chemistry: SlabCloudChemistry = build_uniform_slab_cloud_chemistry(
            physical_parameters,
            slab_cloud_indices,
            fixed_vertical_structure_inputs,
            vertical_structure.total_number_densities_by_layer,
            maximum_log10_pressure,
            slab_edge_width_in_dex,
            vertical_structure,
            cloud_reference_extinction_inputs,
        )

        return (
            vertical_structure,
            slab_cloud_chemistry,
            slab_cloud_indices.patchy_cloud_species_mask,
        )

    jitted_vertical_structure_with_clouds: Callable = jax.jit(
        calculate_vertical_structure_with_clouds
    )

    def vertical_structure_model_with_clouds(
        physical_parameters: Float[Array | np.ndarray, " parameter"],
    ) -> JAXDynamicInputsWithClouds:
        vertical_structure, slab_cloud_chemistry, patchy_cloud_species_mask = (
            jitted_vertical_structure_with_clouds(physical_parameters)
        )

        dynamic_inputs: JAXDynamicInputsWithClouds = JAXDynamicInputsWithClouds(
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
            cloud_number_densities=slab_cloud_chemistry.cloud_number_densities_by_layer,
            cloud_mean_particle_radii=slab_cloud_chemistry.cloud_mean_particle_radii,
            cloud_log10_particle_distribution_standard_deviations=(
                slab_cloud_chemistry.cloud_log10_particle_distribution_standard_deviations
            ),
            areal_filling_fraction=slab_cloud_chemistry.areal_filling_fraction,
            patchy_cloud_species_mask=patchy_cloud_species_mask,
            h_minus_number_densities=vertical_structure.h_minus_number_densities_by_layer,
        )

        return dynamic_inputs

    return vertical_structure_model_with_clouds
