from jax import Array
from jax import numpy as jnp
from jaxtyping import Float

DEFAULT_SLAB_EDGE_WIDTH_IN_DEX: float = 0.03
MAXIMUM_CLOUD_MIXING_RATIO: float = 0.9999


def calculate_sharp_layer_boundary_smoothing(
    position: Float[Array, "*shape"],
) -> Float[Array, "*shape"]:
    """
    Smooths the sharp transition between layers with a cubic function (3t^2 - 2t^3)
    of width ``slab_edge_width_in_dex`` (default 0.03 dex, about half a level).
    """

    clipped_position: Float[Array, "*shape"] = jnp.clip(position, 0.0, 1.0)

    boundary_smoothing_weights: Float[Array, "*shape"] = (
        clipped_position * clipped_position * (3.0 - 2.0 * clipped_position)
    )

    return boundary_smoothing_weights


def convert_cloud_remaining_fraction_to_thickness(
    cloud_top_log10_pressures: Float[Array, " cloud_species"],
    cloud_remaining_fractions: Float[Array, " cloud_species"],
    maximum_log10_pressure: float,
) -> Float[Array, " cloud_species"]:
    cloud_log10_thicknesses: Float[Array, " cloud_species"] = (
        cloud_remaining_fractions * (maximum_log10_pressure - cloud_top_log10_pressures)
    )

    return cloud_log10_thicknesses


def calculate_cloud_number_densities_by_layer(
    log10_uniform_cloud_mixing_ratio: Float[Array, ""],
    cloud_top_log10_pressure: Float[Array, ""],
    cloud_log10_thickness: Float[Array, ""],
    log10_pressures_by_layer: Float[Array, " layer"],
    total_number_densities_by_layer: Float[Array, " layer"],
    slab_edge_width_in_dex: float = DEFAULT_SLAB_EDGE_WIDTH_IN_DEX,
) -> Float[Array, " layer"]:
    """
    The mixing ratio is set to zero more than half an edge width outside the slab, and
    set to uniform more than half an edge width within the slab.
    The number density is mr / (1 - mr) * n_total.
    """
    uniform_cloud_mixing_ratio: Float[Array, ""] = (
        10.0**log10_uniform_cloud_mixing_ratio
    )

    cloud_bottom_log10_pressure: Float[Array, ""] = (
        cloud_top_log10_pressure + cloud_log10_thickness
    )

    top_edge_weights: Float[Array, " layer"] = calculate_sharp_layer_boundary_smoothing(
        (log10_pressures_by_layer - cloud_top_log10_pressure) / slab_edge_width_in_dex
        + 0.5
    )
    bottom_edge_weights: Float[Array, " layer"] = (
        calculate_sharp_layer_boundary_smoothing(
            (cloud_bottom_log10_pressure - log10_pressures_by_layer)
            / slab_edge_width_in_dex
            + 0.5
        )
    )

    cloud_mixing_ratios_by_layer: Float[Array, " layer"] = (
        uniform_cloud_mixing_ratio * top_edge_weights * bottom_edge_weights
    )

    # TODO: the xarray slab builder uses n_cloud = mixing ratio * n_total instead.
    bounded_cloud_mixing_ratios: Float[Array, " layer"] = jnp.clip(
        cloud_mixing_ratios_by_layer, 0.0, MAXIMUM_CLOUD_MIXING_RATIO
    )

    cloud_number_densities_by_layer: Float[Array, " layer"] = (
        bounded_cloud_mixing_ratios
        / (1.0 - bounded_cloud_mixing_ratios)
        * total_number_densities_by_layer
    )

    return cloud_number_densities_by_layer


# TODO: docstring (no description yet).
def calculate_log_normal_extinction_crosssection_per_particle(
    mean_particle_radius_in_cm: Float[Array, ""],
    log_normal_width: Float[Array, ""],
    particle_radii_in_cm: Float[Array, " particle_radius"],
    particle_radius_bin_widths_in_cm: Float[Array, " particle_radius"],
    extinction_crosssections_in_cm2: Float[Array, " particle_radius"],
) -> Float[Array, ""]:
    log_radius_offsets: Float[Array, " particle_radius"] = jnp.log(
        particle_radii_in_cm / mean_particle_radius_in_cm
    )

    particle_fractions_per_radius: Float[Array, " particle_radius"] = jnp.exp(
        -(log_radius_offsets**2) / (2.0 * log_normal_width**2)
    ) / (particle_radii_in_cm * jnp.sqrt(2.0 * jnp.pi) * log_normal_width)

    extinction_crosssection_per_particle_in_cm2: Float[Array, ""] = jnp.sum(
        particle_fractions_per_radius
        * particle_radius_bin_widths_in_cm
        * extinction_crosssections_in_cm2
    )

    return extinction_crosssection_per_particle_in_cm2


# TODO: docstring (no description yet).
def convert_unit_optical_depth_pressure_to_cloud_top_and_mixing_ratio(
    log10_unit_optical_depth_pressure_in_barye: Float[Array, ""],
    top_pressure_fraction: Float[Array, ""],
    extinction_crosssection_per_particle_in_cm2: Float[Array, ""],
    mean_molecular_weight_in_g: Float[Array, ""],
    surface_gravity_in_cgs: Float[Array, ""],
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    cloud_top_log10_pressure: Float[Array, ""] = (
        log10_unit_optical_depth_pressure_in_barye + jnp.log10(top_pressure_fraction)
    )

    log10_uniform_cloud_mixing_ratio: Float[Array, ""] = (
        jnp.log10(mean_molecular_weight_in_g * surface_gravity_in_cgs)
        - jnp.log10(extinction_crosssection_per_particle_in_cm2)
        - log10_unit_optical_depth_pressure_in_barye
        - jnp.log10(1.0 - top_pressure_fraction)
    )

    return cloud_top_log10_pressure, log10_uniform_cloud_mixing_ratio
