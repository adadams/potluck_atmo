from typing import Final

import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Bool, Float

from potluck.basic_types import (
    CosineAngleDimension,
    PressureDimension,
    WavelengthDimension,
)
from potluck.xarray_functional_wrappers import Dimensionalize, set_result_name_and_units

jax.config.update("jax_enable_x64", True)

# The spherical-harmonics thermal solver of Rooney, Batalha & Marley (2024), following the PICASO implementation.

BOUNDARY_COSINE_ANGLE: Final[float] = 0.5
SMALL_EXPONENT_DIFFERENCE_THRESHOLD: Final[float] = 1e-3


# TODO: docstring (no description yet).
def calculate_delta_M_scaled_scattering_parameters(
    optical_depth: Float[Array, "wavelength layer"],
    single_scattering_albedo: Float[Array, "wavelength layer"],
    scattering_asymmetry_parameter: Float[Array, "wavelength layer"],
    number_of_streams: int,
) -> tuple[
    Float[Array, "wavelength layer"],
    Float[Array, "wavelength layer"],
    Float[Array, "wavelength layer"],
]:
    tau: Float[Array, "wavelength layer"] = optical_depth
    w0: Float[Array, "wavelength layer"] = single_scattering_albedo
    g: Float[Array, "wavelength layer"] = scattering_asymmetry_parameter

    f: Float[Array, "wavelength layer"] = g**number_of_streams

    scaled_tau: Float[Array, "wavelength layer"] = tau * (1.0 - w0 * f)
    scaled_w0: Float[Array, "wavelength layer"] = w0 * (1.0 - f) / (1.0 - w0 * f)
    scaled_g: Float[Array, "wavelength layer"] = (g - f) / (1.0 - f)

    return scaled_tau, scaled_w0, scaled_g


# TODO: docstring (no description yet).
def build_2_by_2_matrices(
    upper_left: Float[Array, "*shape"],
    upper_right: Float[Array, "*shape"],
    lower_left: Float[Array, "*shape"],
    lower_right: Float[Array, "*shape"],
) -> Float[Array, "*shape 2 2"]:
    matrices: Float[Array, "*shape 2 2"] = jnp.stack(
        [
            jnp.stack([upper_left, upper_right], axis=-1),
            jnp.stack([lower_left, lower_right], axis=-1),
        ],
        axis=-2,
    )

    return matrices


# TODO: docstring (no description yet).
def solve_block_tridiagonal_system(
    lower_blocks: Float[Array, "level wavelength stream stream"],
    diagonal_blocks: Float[Array, "level wavelength stream stream"],
    upper_blocks: Float[Array, "level wavelength stream stream"],
    right_hand_sides: Float[Array, "level wavelength stream"],
) -> Float[Array, "level wavelength stream"]:
    # Block Thomas algorithm: eliminate downward, then substitute upward. Pivoting
    # happens only within each diagonal block, so the system must be grouped so that
    # its diagonal blocks stay well-conditioned.
    _, number_of_wavelengths, block_size, _ = diagonal_blocks.shape

    def eliminate_downward(eliminated_terms_above, blocks_at_level):
        eliminated_upper_block_above, eliminated_right_hand_side_above = (
            eliminated_terms_above
        )
        lower_block, diagonal_block, upper_block, right_hand_side = blocks_at_level

        modified_diagonal_block = diagonal_block - lower_block @ (
            eliminated_upper_block_above
        )
        modified_right_hand_side = right_hand_side - jnp.einsum(
            "wij,wj->wi", lower_block, eliminated_right_hand_side_above
        )

        eliminated_columns = jnp.linalg.solve(
            modified_diagonal_block,
            jnp.concatenate(
                [upper_block, modified_right_hand_side[..., None]], axis=-1
            ),
        )
        eliminated_upper_block = eliminated_columns[..., :-1]
        eliminated_right_hand_side = eliminated_columns[..., -1]

        eliminated_terms = (eliminated_upper_block, eliminated_right_hand_side)

        return eliminated_terms, eliminated_terms

    terms_above_top: tuple[Array, Array] = (
        jnp.zeros((number_of_wavelengths, block_size, block_size)),
        jnp.zeros((number_of_wavelengths, block_size)),
    )

    _, (eliminated_upper_blocks, eliminated_right_hand_sides) = jax.lax.scan(
        eliminate_downward,
        terms_above_top,
        (lower_blocks, diagonal_blocks, upper_blocks, right_hand_sides),
    )

    def substitute_upward(solution_below, eliminated_terms_at_level):
        eliminated_upper_block, eliminated_right_hand_side = eliminated_terms_at_level

        solution = eliminated_right_hand_side - jnp.einsum(
            "wij,wj->wi", eliminated_upper_block, solution_below
        )

        return solution, solution

    # The bottom block has no upper block, so the zero solution below it is never used.
    _, solutions = jax.lax.scan(
        substitute_upward,
        jnp.zeros((number_of_wavelengths, block_size)),
        (eliminated_upper_blocks, eliminated_right_hand_sides),
        reverse=True,
    )
    solutions_by_level: Float[Array, "level wavelength stream"] = solutions

    return solutions_by_level


# TODO: docstring (no description yet).
def calculate_SH2_layer_coefficients(
    w0: Float[Array, "wavelength layer"],
    g: Float[Array, "wavelength layer"],
) -> tuple[
    Float[Array, "wavelength layer"],
    Float[Array, "wavelength layer"],
    Float[Array, "wavelength layer"],
]:
    # Rooney et al. (2024) Eqs. 14-15, with the Henyey-Greenstein moments
    # chi_l = (2l + 1) g^l. Since chi_0 = 1, a_0 = 1 - w0, so the factor (1 - w0) / a_0
    # in the particular solutions is exactly 1 and is left out.
    a1: Float[Array, "wavelength layer"] = 3 * (1 - w0 * g)
    lam: Float[Array, "wavelength layer"] = jnp.sqrt((1 - w0) * a1)
    q: Float[Array, "wavelength layer"] = lam / a1

    return a1, lam, q


# TODO: docstring (no description yet).
def assemble_SH2_block_tridiagonal_system(
    Q1: Float[Array, "wavelength layer"],
    Q2: Float[Array, "wavelength layer"],
    layer_transmission_of_mode: Float[Array, "wavelength layer"],
    downward_particular_flux_at_layer_top: Float[Array, "wavelength layer"],
    downward_particular_flux_at_layer_bottom: Float[Array, "wavelength layer"],
    upward_particular_flux_at_layer_top: Float[Array, "wavelength layer"],
    upward_particular_flux_at_layer_bottom: Float[Array, "wavelength layer"],
    downward_flux_into_top: Float[Array, " wavelength"],
    upward_flux_into_bottom: Float[Array, " wavelength"],
) -> tuple[
    Float[Array, "level wavelength 2 2"],
    Float[Array, "level wavelength 2 2"],
    Float[Array, "level wavelength 2 2"],
    Float[Array, "level wavelength 2"],
]:
    Q1_by_layer: Float[Array, "layer wavelength"] = Q1.T
    Q2_by_layer: Float[Array, "layer wavelength"] = Q2.T
    E: Float[Array, "layer wavelength"] = layer_transmission_of_mode.T

    Q1_above, Q2_above, E_above = Q1_by_layer[:-1], Q2_by_layer[:-1], E[:-1]
    Q1_below, Q2_below, E_below = Q1_by_layer[1:], Q2_by_layer[1:], E[1:]

    zeros_at_interface: Float[Array, "layer-1 wavelength"] = jnp.zeros_like(Q1_above)
    zeros_at_boundary: Float[Array, "1 wavelength"] = jnp.zeros_like(Q1_by_layer[:1])
    ones_at_boundary: Float[Array, "1 wavelength"] = jnp.ones_like(Q1_by_layer[:1])

    top_diagonal_block: Float[Array, "1 wavelength 2 2"] = build_2_by_2_matrices(
        ones_at_boundary, zeros_at_boundary, zeros_at_boundary, Q1_by_layer[:1]
    )
    top_upper_block: Float[Array, "1 wavelength 2 2"] = build_2_by_2_matrices(
        zeros_at_boundary,
        zeros_at_boundary,
        Q2_by_layer[:1] * E[:1],
        zeros_at_boundary,
    )
    top_right_hand_side: Float[Array, "1 wavelength 2"] = jnp.stack(
        [
            zeros_at_boundary,
            downward_flux_into_top[None, :]
            - downward_particular_flux_at_layer_top.T[:1],
        ],
        axis=-1,
    )

    interface_lower_blocks: Float[Array, "layer-1 wavelength 2 2"] = (
        build_2_by_2_matrices(
            zeros_at_interface,
            Q1_above * E_above,
            zeros_at_interface,
            Q2_above * E_above,
        )
    )
    interface_diagonal_blocks: Float[Array, "layer-1 wavelength 2 2"] = (
        build_2_by_2_matrices(Q2_above, -Q1_below, Q1_above, -Q2_below)
    )
    interface_upper_blocks: Float[Array, "layer-1 wavelength 2 2"] = (
        build_2_by_2_matrices(
            -Q2_below * E_below,
            zeros_at_interface,
            -Q1_below * E_below,
            zeros_at_interface,
        )
    )
    interface_right_hand_sides: Float[Array, "layer-1 wavelength 2"] = jnp.stack(
        [
            downward_particular_flux_at_layer_top.T[1:]
            - downward_particular_flux_at_layer_bottom.T[:-1],
            upward_particular_flux_at_layer_top.T[1:]
            - upward_particular_flux_at_layer_bottom.T[:-1],
        ],
        axis=-1,
    )

    bottom_lower_block: Float[Array, "1 wavelength 2 2"] = build_2_by_2_matrices(
        zeros_at_boundary,
        Q2_by_layer[-1:] * E[-1:],
        zeros_at_boundary,
        zeros_at_boundary,
    )
    bottom_diagonal_block: Float[Array, "1 wavelength 2 2"] = build_2_by_2_matrices(
        Q1_by_layer[-1:], zeros_at_boundary, zeros_at_boundary, ones_at_boundary
    )
    bottom_right_hand_side: Float[Array, "1 wavelength 2"] = jnp.stack(
        [
            upward_flux_into_bottom[None, :]
            - upward_particular_flux_at_layer_bottom.T[-1:],
            zeros_at_boundary,
        ],
        axis=-1,
    )

    zero_block: Float[Array, "1 wavelength 2 2"] = jnp.zeros_like(top_diagonal_block)

    lower_blocks: Float[Array, "level wavelength 2 2"] = jnp.concatenate(
        [zero_block, interface_lower_blocks, bottom_lower_block]
    )
    diagonal_blocks: Float[Array, "level wavelength 2 2"] = jnp.concatenate(
        [top_diagonal_block, interface_diagonal_blocks, bottom_diagonal_block]
    )
    upper_blocks: Float[Array, "level wavelength 2 2"] = jnp.concatenate(
        [top_upper_block, interface_upper_blocks, zero_block]
    )
    right_hand_sides: Float[Array, "level wavelength 2"] = jnp.concatenate(
        [top_right_hand_side, interface_right_hand_sides, bottom_right_hand_side]
    )

    return lower_blocks, diagonal_blocks, upper_blocks, right_hand_sides


# TODO: docstring (no description yet).
def calculate_difference_of_mode_and_beam_transmissions_over_rate(
    layer_transmission_of_mode: Float[Array, "*shape"],
    layer_transmission_of_beam: Float[Array, "*shape"],
    rate_difference: Float[Array, "*shape"],
    tau: Float[Array, "*shape"],
) -> Float[Array, "*shape"]:
    x: Float[Array, "*shape"] = rate_difference * tau
    is_small: Bool[Array, "*shape"] = jnp.abs(x) < SMALL_EXPONENT_DIFFERENCE_THRESHOLD

    safe_rate_difference: Float[Array, "*shape"] = jnp.where(
        is_small, 1.0, rate_difference
    )
    general_value: Float[Array, "*shape"] = (
        layer_transmission_of_mode - layer_transmission_of_beam
    ) / safe_rate_difference
    series_value: Float[Array, "*shape"] = (
        layer_transmission_of_mode * tau * (1.0 - x / 2.0 + x**2 / 6.0)
    )

    integral: Float[Array, "*shape"] = jnp.where(is_small, series_value, general_value)

    return integral


# TODO: docstring (no description yet).
@set_result_name_and_units(
    result_names="emitted_twostream_flux", units="erg s^-1 cm^-3"
)
@Dimensionalize(
    argument_dimensions=(
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
        (WavelengthDimension, PressureDimension),
        (CosineAngleDimension,),
        (CosineAngleDimension,),
    ),
    result_dimensions=((WavelengthDimension,),),
)
@jax.jit
def RT_Rooney2024_SH2(
    thermal_intensity: Float[Array, "wavelength layer"],
    delta_thermal_intensity: Float[Array, "wavelength layer"],
    scattering_asymmetry_parameter: Float[Array, "wavelength layer"],
    single_scattering_albedo: Float[Array, "wavelength layer"],
    optical_depth: Float[Array, "wavelength layer"],
    stream_cosine_angles: Float[Array, " cosine_angle"],
    stream_weights: Float[Array, " cosine_angle"],
) -> Float[Array, " wavelength"]:
    tau, w0, g = calculate_delta_M_scaled_scattering_parameters(
        optical_depth,
        single_scattering_albedo,
        scattering_asymmetry_parameter,
        number_of_streams=2,
    )

    B0: Float[Array, "wavelength layer"] = (
        thermal_intensity - delta_thermal_intensity / 2.0
    )
    B1: Float[Array, "wavelength layer"] = delta_thermal_intensity / tau

    thermal_intensity_at_top: Float[Array, " wavelength"] = B0[:, 0]
    thermal_intensity_at_base: Float[Array, " wavelength"] = (
        thermal_intensity[:, -1] + delta_thermal_intensity[:, -1] / 2.0
    )

    a1, lam, q = calculate_SH2_layer_coefficients(w0, g)

    Q1: Float[Array, "wavelength layer"] = 2.0 * jnp.pi * (0.5 + q)
    Q2: Float[Array, "wavelength layer"] = 2.0 * jnp.pi * (0.5 - q)
    E: Float[Array, "wavelength layer"] = jnp.exp(-lam * tau)

    # Eq. 17 of Rooney et. al. (2024), written as PICASO does with the 2 pi of its flux normalization.
    downward_particular_flux_at_layer_top: Float[Array, "wavelength layer"] = (
        2.0 * jnp.pi * (B0 / 2.0 - B1 / a1)
    )
    downward_particular_flux_at_layer_bottom: Float[Array, "wavelength layer"] = (
        downward_particular_flux_at_layer_top + 2.0 * jnp.pi * B1 * tau / 2.0
    )
    upward_particular_flux_at_layer_top: Float[Array, "wavelength layer"] = (
        2.0 * jnp.pi * (B0 / 2.0 + B1 / a1)
    )
    upward_particular_flux_at_layer_bottom: Float[Array, "wavelength layer"] = (
        upward_particular_flux_at_layer_top + 2.0 * jnp.pi * B1 * tau / 2.0
    )

    downward_flux_into_top: Float[Array, " wavelength"] = (
        jnp.pi
        * (1.0 - jnp.exp(-tau[:, 0] / BOUNDARY_COSINE_ANGLE))
        * thermal_intensity_at_top
    )
    upward_flux_into_bottom: Float[Array, " wavelength"] = jnp.pi * (
        thermal_intensity_at_base + B1[:, -1] * BOUNDARY_COSINE_ANGLE
    )

    unknowns_by_level: Float[Array, "level wavelength 2"] = (
        solve_block_tridiagonal_system(
            *assemble_SH2_block_tridiagonal_system(
                Q1,
                Q2,
                E,
                downward_particular_flux_at_layer_top,
                downward_particular_flux_at_layer_bottom,
                upward_particular_flux_at_layer_top,
                upward_particular_flux_at_layer_bottom,
                downward_flux_into_top,
                upward_flux_into_bottom,
            )
        )
    )

    X0: Float[Array, "wavelength layer"] = unknowns_by_level[:-1, :, 1].T
    Y1: Float[Array, "wavelength layer"] = unknowns_by_level[1:, :, 0].T

    mu: Float[Array, "cosine_angle 1 1"] = stream_cosine_angles[:, None, None]

    layer_transmission_of_beam: Float[Array, "cosine_angle wavelength layer"] = jnp.exp(
        -tau / mu
    )
    decaying_mode_integral: Float[Array, "cosine_angle wavelength layer"] = -jnp.expm1(
        -(1.0 / mu + lam) * tau
    ) / (1.0 / mu + lam)
    growing_mode_integral: Float[Array, "cosine_angle wavelength layer"] = (
        calculate_difference_of_mode_and_beam_transmissions_over_rate(
            E, layer_transmission_of_beam, 1.0 / mu - lam, tau
        )
    )

    first_moment_weight: Float[Array, "cosine_angle wavelength layer"] = (
        3.0 * g * mu * q
    )

    scattered_homogeneous_integral: Float[Array, "cosine_angle wavelength layer"] = (
        X0 * (1.0 - first_moment_weight) * decaying_mode_integral
        + Y1 * (1.0 + first_moment_weight) * growing_mode_integral
    )
    scattered_first_moment_particular_integral: Float[
        Array, "cosine_angle wavelength layer"
    ] = 3.0 * g * mu * mu * B1 * (1.0 - layer_transmission_of_beam) / a1

    planck_integral: Float[Array, "cosine_angle wavelength layer"] = mu * (
        B0 * (1.0 - layer_transmission_of_beam)
        + B1 * (mu - (tau + mu) * layer_transmission_of_beam)
    )

    layer_source_integral: Float[Array, "cosine_angle wavelength layer"] = (
        2.0
        * jnp.pi
        * (
            w0
            * (
                scattered_homogeneous_integral
                + scattered_first_moment_particular_integral
            )
            + planck_integral
        )
    )

    optical_depth_above_layer: Float[Array, "wavelength layer"] = (
        jnp.cumsum(tau, axis=1) - tau
    )
    attenuation_above_layer: Float[Array, "cosine_angle wavelength layer"] = jnp.exp(
        -optical_depth_above_layer / mu
    )

    intensity_into_bottom: Float[Array, "cosine_angle wavelength"] = (
        2.0
        * jnp.pi
        * (thermal_intensity_at_base + B1[:, -1] * stream_cosine_angles[:, None])
    )
    total_optical_depth: Float[Array, " wavelength"] = jnp.sum(tau, axis=1)

    intensity_at_top: Float[Array, "cosine_angle wavelength"] = jnp.sum(
        layer_source_integral / mu * attenuation_above_layer, axis=2
    ) + intensity_into_bottom * jnp.exp(
        -total_optical_depth / stream_cosine_angles[:, None]
    )

    emitted_flux: Float[Array, " wavelength"] = jnp.sum(
        stream_weights[:, None] * intensity_at_top, axis=0
    )

    return emitted_flux
