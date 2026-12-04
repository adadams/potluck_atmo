from dataclasses import dataclass, field
from typing import Final

import jax
import jax.numpy as jnp
import xarray as xr
from jax import Array
from jaxtyping import Float

from potluck.basic_functional_tools import interleave_with_jax as interleave
from potluck.basic_types import (
    CosineAngleDimension,
    DataArrayWithDimensions,
    PressureDimension,
    WavelengthDimension,
)
from potluck.xarray_functional_wrappers import Dimensionalize, set_result_name_and_units

jax.config.update("jax_enable_x64", True)

STREAM_COSINE_ANGLES: Final[Float[Array, " cosine_angle"]] = jnp.array(
    [
        0.0446339553,
        0.1443662570,
        0.2868247571,
        0.4548133152,
        0.6280678354,
        0.7856915206,
        0.9086763921,
        0.9822200849,
    ],
    dtype=jnp.float64,
)

STREAM_WEIGHTS: Final[Float[Array, " cosine_angle"]] = jnp.array(
    [
        0.0032951914,
        0.0178429027,
        0.0454393195,
        0.0791995995,
        0.1060473494,
        0.1125057995,
        0.0911190236,
        0.0445508044,
    ],
    dtype=jnp.float64,
)

stream_cosine_angles_as_dataarray: DataArrayWithDimensions[" cosine_angle"] = (
    xr.DataArray(
        data=STREAM_COSINE_ANGLES,
        dims=["cosine_angle"],
        coords={"cosine_angle": STREAM_COSINE_ANGLES},
        attrs={"units": "dimensionless"},
    )
)

stream_weights_as_dataarray: DataArrayWithDimensions[" cosine_angle"] = xr.DataArray(
    data=STREAM_WEIGHTS,
    dims=["cosine_angle"],
    coords={"cosine_angle": STREAM_COSINE_ANGLES},
    attrs={"units": "dimensionless"},
)

bottom_layer: tuple[slice, slice] = (slice(None, None), slice(-1, None))
top_layer: tuple[slice, slice] = (slice(None), slice(0, 1))
upper_edges: tuple[slice, slice] = (slice(None, None), slice(1, None))
lower_edges: tuple[slice, slice] = (slice(None, None), slice(None, -1))


# TODO: docstring (no description yet).
@dataclass
class RTToon1989Inputs:
    thermal_intensity: DataArrayWithDimensions["wavelength pressure"]
    delta_thermal_intensity: DataArrayWithDimensions["wavelength pressure"]
    scattering_asymmetry_parameter: DataArrayWithDimensions["wavelength pressure"]
    single_scattering_albedo: DataArrayWithDimensions["wavelength pressure"]
    optical_depth: DataArrayWithDimensions["wavelength pressure"]
    stream_cosine_angles: DataArrayWithDimensions[" cosine_angle"] = field(
        default_factory=lambda: stream_cosine_angles_as_dataarray.copy()
    )
    stream_weights: DataArrayWithDimensions[" cosine_angle"] = field(
        default_factory=lambda: stream_weights_as_dataarray.copy()
    )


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
def RT_Toon1989(
    thermal_intensity: Float[Array, "wavelength layer"],
    delta_thermal_intensity: Float[Array, "wavelength layer"],
    scattering_asymmetry_parameter: Float[Array, "wavelength layer"],
    single_scattering_albedo: Float[Array, "wavelength layer"],
    optical_depth: Float[Array, "wavelength layer"],
    stream_cosine_angles: Float[Array, " cosine_angle"],
    stream_weights: Float[Array, " cosine_angle"],
) -> Float[Array, " wavelength"]:
    terms_for_DSolver, (lamda, gama) = calculate_terms_for_DSolver(
        optical_depth,
        single_scattering_albedo,
        scattering_asymmetry_parameter,
        thermal_intensity,
        delta_thermal_intensity,
    )

    terms_for_DTRIDGL = DSolver_subroutine(*terms_for_DSolver, optical_depth)

    xki_terms = DTRIDGL_subroutine(*terms_for_DTRIDGL)

    return calculate_flux(
        optical_depth,
        single_scattering_albedo,
        scattering_asymmetry_parameter,
        lamda,
        gama,
        thermal_intensity,
        delta_thermal_intensity,
        xki_terms,
        stream_cosine_angles,
        stream_weights,
    )


"""
@dataclass
class DsolverInputs:
    cp: Array
    cpm1: Array
    cm: Array
    cmm1: Array
    ep: Array
    btop: Array
    bottom: Array
    gama: Array
    rsf: float = 0
"""


# TODO: docstring (no description yet).
@jax.jit
def calculate_terms_for_DSolver(
    optical_depth: Float[Array, "wavelength layer"],
    single_scattering_albedo: Float[Array, "wavelength layer"],
    scattering_asymmetry_parameter: Float[Array, "wavelength layer"],
    thermal_intensity: Float[Array, "wavelength layer"],
    delta_thermal_intensity: Float[Array, "wavelength layer"],
    mu_1: float = 0.5,
) -> tuple[
    tuple[
        Float[Array, "wavelength layer"],
        Float[Array, "wavelength layer"],
        Float[Array, "wavelength layer"],
        Float[Array, "wavelength layer"],
        Float[Array, "wavelength layer"],
        Float[Array, "wavelength 1"],
        Float[Array, "wavelength 1"],
        Float[Array, "wavelength layer"],
    ],
    tuple[Float[Array, "wavelength layer"], Float[Array, "wavelength layer"]],
]:
    tau: Float[Array, "wavelength layer"] = optical_depth
    w0: Float[Array, "wavelength layer"] = single_scattering_albedo
    g: Float[Array, "wavelength layer"] = scattering_asymmetry_parameter
    tbfrac: float = 1.0

    thermal_intensity_at_TOA: Float[Array, "wavelength 1"] = (
        thermal_intensity[top_layer] - delta_thermal_intensity[top_layer] / 2.0
    )
    thermal_intensity_at_base: Float[Array, "wavelength 1"] = (
        thermal_intensity[bottom_layer] + delta_thermal_intensity[bottom_layer] / 2.0
    )

    alpha: Float[Array, "wavelength layer"] = jnp.sqrt((1.0 - w0) / (1.0 - w0 * g))
    lamda: Float[Array, "wavelength layer"] = alpha * (1.0 - w0 * g) / mu_1
    gama: Float[Array, "wavelength layer"] = (1.0 - alpha) / (1.0 + alpha)
    term: Float[Array, "wavelength layer"] = 1.0 / (2.0 * (1.0 - w0 * g))

    dti_by_tau_x_term: Float[Array, "wavelength layer"] = (
        delta_thermal_intensity / tau * term
    )

    prefactor: float = 2 * jnp.pi * mu_1

    thermal_intensity_at_top_of_layer: Float[Array, "wavelength layer"] = (
        thermal_intensity - delta_thermal_intensity / 2.0
    )

    cpm1_without_prefactor: Float[Array, "wavelength layer"] = (
        thermal_intensity_at_top_of_layer + dti_by_tau_x_term
    )
    cp_without_prefactor: Float[Array, "wavelength layer"] = (
        cpm1_without_prefactor + delta_thermal_intensity
    )

    cpm1: Float[Array, "wavelength layer"] = cpm1_without_prefactor * prefactor
    cp: Float[Array, "wavelength layer"] = cp_without_prefactor * prefactor

    cmm1_without_prefactor: Float[Array, "wavelength layer"] = (
        thermal_intensity_at_top_of_layer - dti_by_tau_x_term
    )
    cm_without_prefactor: Float[Array, "wavelength layer"] = (
        cmm1_without_prefactor + delta_thermal_intensity
    )

    cmm1: Float[Array, "wavelength layer"] = cmm1_without_prefactor * prefactor
    cm: Float[Array, "wavelength layer"] = cm_without_prefactor * prefactor

    lamda_x_tau: Float[Array, "wavelength layer"] = lamda * tau
    inverse_ep: Float[Array, "wavelength layer"] = jnp.exp(
        jnp.clip(-lamda_x_tau, -35.0, 35.0)
    )

    tautop: Float[Array, "wavelength 1"] = tau[top_layer]
    btop: Float[Array, "wavelength 1"] = (
        (1.0 - jnp.exp(-tautop / mu_1)) * thermal_intensity_at_TOA * jnp.pi
    )
    bottom: Float[Array, "wavelength 1"] = (
        thermal_intensity_at_base
        + (delta_thermal_intensity[bottom_layer] / tau[bottom_layer]) * (mu_1 / tbfrac)
    ) * jnp.pi

    return (
        (cp, cpm1, cm, cmm1, inverse_ep, btop, bottom, gama),
        (lamda, gama),
    )


"""
@dataclass
class DSolverOutputs:
    # These remain as Array to bridge between JAX functions that produce these outputs
    afs: Array
    bfs: Array
    cfs: Array
    dfs: Array
"""


# TODO: docstring (no description yet).
@jax.jit
def DSolver_subroutine(
    cp: Float[Array, "wavelength layer"],
    cpm1: Float[Array, "wavelength layer"],
    cm: Float[Array, "wavelength layer"],
    cmm1: Float[Array, "wavelength layer"],
    inverse_ep: Float[Array, "wavelength layer"],
    btop: Float[Array, "wavelength 1"],
    bottom: Float[Array, "wavelength 1"],
    gama: Float[Array, "wavelength layer"],
    optical_depth: Float[Array, "wavelength layer"],
    rsf: float = 0,
) -> tuple[
    Float[Array, "wavelength 2*layer"],
    Float[Array, "wavelength 2*layer"],
    Float[Array, "wavelength 2*layer"],
    Float[Array, "wavelength 2*layer"],
]:
    e1: Float[Array, "wavelength layer"] = 1 + gama * inverse_ep
    e2: Float[Array, "wavelength layer"] = 1 - gama * inverse_ep
    e3: Float[Array, "wavelength layer"] = gama + inverse_ep
    e4: Float[Array, "wavelength layer"] = gama - inverse_ep

    gama_top_layer: Float[Array, "wavelength 1"] = gama[top_layer]
    af_top: Float[Array, "wavelength 1"] = jnp.empty_like(gama_top_layer)
    bf_top: Float[Array, "wavelength 1"] = gama_top_layer + 1.0
    cf_top: Float[Array, "wavelength 1"] = gama_top_layer - 1.0
    df_top: Float[Array, "wavelength 1"] = btop - cmm1[top_layer]

    even_afs: Float[Array, "wavelength layer-1"] = (
        e2[lower_edges] * e3[lower_edges] - e4[lower_edges] * e1[lower_edges]
    )
    even_bfs: Float[Array, "wavelength layer-1"] = (
        e1[lower_edges] * e1[upper_edges] - e3[lower_edges] * e3[upper_edges]
    )
    even_cfs: Float[Array, "wavelength layer-1"] = (
        e3[lower_edges] * e4[upper_edges] - e1[lower_edges] * e2[upper_edges]
    )
    even_dfs: Float[Array, "wavelength layer-1"] = e3[lower_edges] * (
        cpm1[upper_edges] - cp[lower_edges]
    ) + e1[lower_edges] * (cm[lower_edges] - cmm1[upper_edges])

    odd_afs: Float[Array, "wavelength layer-1"] = (
        e2[upper_edges] * e1[lower_edges] - e3[lower_edges] * e4[upper_edges]
    )
    odd_bfs: Float[Array, "wavelength layer-1"] = (
        e2[lower_edges] * e2[upper_edges] - e4[lower_edges] * e4[upper_edges]
    )
    odd_cfs: Float[Array, "wavelength layer-1"] = (
        e1[upper_edges] * e4[upper_edges] - e2[upper_edges] * e3[upper_edges]
    )
    odd_dfs: Float[Array, "wavelength layer-1"] = e2[upper_edges] * (
        cpm1[upper_edges] - cp[lower_edges]
    ) + e4[upper_edges] * (cm[lower_edges] - cmm1[upper_edges])

    af_base: Float[Array, "wavelength 1"] = e1[bottom_layer] - rsf * e3[bottom_layer]
    bf_base: Float[Array, "wavelength 1"] = e2[bottom_layer] - rsf * e4[bottom_layer]
    cf_base: Float[Array, "wavelength 1"] = jnp.empty_like(af_base)
    df_base: Float[Array, "wavelength 1"] = (
        bottom - cp[bottom_layer] + rsf * cm[bottom_layer]
    )

    interleaved_afs: Float[Array, "wavelength 2*layer-2"] = interleave(
        odd_afs, even_afs
    )
    interleaved_bfs: Float[Array, "wavelength 2*layer-2"] = interleave(
        odd_bfs, even_bfs
    )
    interleaved_cfs: Float[Array, "wavelength 2*layer-2"] = interleave(
        odd_cfs, even_cfs
    )
    interleaved_dfs: Float[Array, "wavelength 2*layer-2"] = interleave(
        odd_dfs, even_dfs
    )

    afs: Float[Array, "wavelength 2*layer"] = jnp.concatenate(
        [af_top, interleaved_afs, af_base], axis=-1
    )
    bfs: Float[Array, "wavelength 2*layer"] = jnp.concatenate(
        [bf_top, interleaved_bfs, bf_base], axis=-1
    )
    cfs: Float[Array, "wavelength 2*layer"] = jnp.concatenate(
        [cf_top, interleaved_cfs, cf_base], axis=-1
    )
    dfs: Float[Array, "wavelength 2*layer"] = jnp.concatenate(
        [df_top, interleaved_dfs, df_base], axis=-1
    )

    return (afs, bfs, cfs, dfs)


# TODO: docstring (no description yet).
@jax.jit
def DTRIDGL_subroutine(
    afs: Float[Array, "wavelength half_layer"],
    bfs: Float[Array, "wavelength half_layer"],
    cfs: Float[Array, "wavelength half_layer"],
    dfs: Float[Array, "wavelength half_layer"],
) -> Float[Array, "wavelength half_layer"]:
    twice_number_of_layers: int = afs.shape[-1]

    as_base: Float[Array, " wavelength"] = afs[:, -1] / bfs[:, -1]
    ds_base: Float[Array, " wavelength"] = dfs[:, -1] / bfs[:, -1]
    as_and_ds_terms_at_base = (as_base, ds_base)

    reversed_half_layer_indices = jnp.arange(twice_number_of_layers - 2, -1, -1)
    coefficients_by_reversed_half_layer = (
        afs[:, reversed_half_layer_indices].T,
        bfs[:, reversed_half_layer_indices].T,
        cfs[:, reversed_half_layer_indices].T,
        dfs[:, reversed_half_layer_indices].T,
    )

    def calculate_as_and_ds_terms_above(as_and_ds_terms_below, terms_of_half_layer):
        as_term_below, ds_term_below = as_and_ds_terms_below
        af_term, bf_term, cf_term, df_term = terms_of_half_layer

        xx = 1.0 / (bf_term - cf_term * as_term_below)
        as_term = af_term * xx
        ds_term = (df_term - cf_term * ds_term_below) * xx

        return (as_term, ds_term), (as_term, ds_term)

    _, (reversed_as_terms, reversed_ds_terms) = jax.lax.scan(
        calculate_as_and_ds_terms_above,
        as_and_ds_terms_at_base,
        coefficients_by_reversed_half_layer,
    )

    as_terms: Float[Array, "wavelength half_layer"] = jnp.concatenate(
        [reversed_as_terms[::-1].T, as_base[:, None]], axis=-1
    )
    ds_terms: Float[Array, "wavelength half_layer"] = jnp.concatenate(
        [reversed_ds_terms[::-1].T, ds_base[:, None]], axis=-1
    )

    xki_at_top: Float[Array, " wavelength"] = ds_terms[:, 0]

    half_layer_indices_below_top = jnp.arange(1, twice_number_of_layers)
    as_and_ds_terms_below_top = (
        as_terms[:, half_layer_indices_below_top].T,
        ds_terms[:, half_layer_indices_below_top].T,
    )

    def calculate_xki_term_below(xki_term_above, terms_of_half_layer):
        as_term, ds_term = terms_of_half_layer

        xki_term = ds_term - as_term * xki_term_above

        return xki_term, xki_term

    _, xki_terms_below_top = jax.lax.scan(
        calculate_xki_term_below, xki_at_top, as_and_ds_terms_below_top
    )

    xki_terms: Float[Array, "wavelength half_layer"] = jnp.concatenate(
        [xki_at_top[:, None], xki_terms_below_top.T], axis=-1
    )

    return xki_terms


# TODO: docstring (no description yet).
@jax.jit
def calculate_flux(
    optical_depth: Float[Array, "wavelength layer"],
    single_scattering_albedo: Float[Array, "wavelength layer"],
    scattering_asymmetry_parameter: Float[Array, "wavelength layer"],
    lamda: Float[Array, "wavelength layer"],
    gama: Float[Array, "wavelength layer"],
    thermal_intensity: Float[Array, "wavelength layer"],
    delta_thermal_intensity: Float[Array, "wavelength layer"],
    xki_terms: Float[Array, "wavelength 2*layer"],
    stream_cosine_angles: Float[Array, " cosine_angle"],
    stream_weights: Float[Array, " cosine_angle"],
    mu_1: float = 0.5,
) -> Float[Array, " wavelength"]:
    tau: Float[Array, "wavelength layer"] = optical_depth
    w0: Float[Array, "wavelength layer"] = single_scattering_albedo
    g: Float[Array, "wavelength layer"] = scattering_asymmetry_parameter
    thermal_intensity_at_base: Float[Array, "wavelength 1"] = (
        thermal_intensity[bottom_layer] + delta_thermal_intensity[bottom_layer] / 2.0
    )

    number_of_layers: int = jnp.shape(tau)[-1]

    even_xki_terms: Float[Array, "wavelength layer"] = xki_terms[:, 0::2]
    odd_xki_terms: Float[Array, "wavelength layer"] = xki_terms[:, 1::2]

    xk1_terms: Float[Array, "wavelength layer"] = even_xki_terms + odd_xki_terms
    xk2_terms: Float[Array, "wavelength layer"] = even_xki_terms - odd_xki_terms

    lamda_x_tau: Float[Array, "wavelength layer"] = lamda * tau

    term: Float[Array, "wavelength layer"] = 1.0 / (2.0 * (1.0 - w0 * g))

    gg_terms: Float[Array, "wavelength layer"] = xk1_terms * (1.0 / mu_1 - lamda)
    hh_terms: Float[Array, "wavelength layer"] = xk2_terms * gama * (1.0 / mu_1 + lamda)

    thermal_intensity_at_top_of_layer: Float[Array, "wavelength layer"] = (
        thermal_intensity - delta_thermal_intensity / 2.0
    )

    delta_thermal_intensity_over_tau: Float[Array, "wavelength layer"] = (
        delta_thermal_intensity / tau
    )

    alpha2: Float[Array, "wavelength layer"] = (
        2.0 * jnp.pi * delta_thermal_intensity_over_tau
    )

    stream_cosine_angles_expanded: Float[Array, "cosine_angle 1 1"] = jnp.expand_dims(
        stream_cosine_angles, axis=tuple(range(1, w0.ndim + 1))
    )

    alpha1: Float[Array, "1 wavelength layer"] = (
        2.0
        * jnp.pi
        * (
            thermal_intensity_at_top_of_layer[None, :, :]
            + delta_thermal_intensity_over_tau[None, :, :] * (term[None, :, :] - mu_1)
        )
    )

    log_em1_terms: Float[Array, "wavelength layer"] = jnp.clip(
        -lamda_x_tau, -35.0, 35.0
    )
    em1_terms: Float[Array, "wavelength layer"] = jnp.exp(log_em1_terms)
    log_em2_terms: Float[Array, "cosine_angle wavelength layer"] = jnp.clip(
        -tau / stream_cosine_angles_expanded, -35.0, 35.0
    )
    em2_terms: Float[Array, "cosine_angle wavelength layer"] = jnp.exp(log_em2_terms)
    em3_terms: Float[Array, "cosine_angle wavelength layer"] = jnp.exp(
        log_em1_terms + log_em2_terms
    )

    delta_thermal_intensity_expanded: Float[Array, "1 wavelength layer"] = (
        jnp.expand_dims(delta_thermal_intensity, axis=0)
    )

    delta_thermal_intensity_by_angle: Float[Array, "cosine_angle wavelength layer"] = (
        delta_thermal_intensity_expanded * stream_cosine_angles_expanded
    )

    delta_thermal_intensity_by_angle_at_base: Float[
        Array, "cosine_angle wavelength"
    ] = delta_thermal_intensity_by_angle[:, :, -1]

    tau_at_base: Float[Array, " wavelength"] = tau[:, -1]

    fpt_base: Float[Array, "cosine_angle wavelength"] = (
        2.0
        * jnp.pi
        * (
            thermal_intensity_at_base[:, 0]
            + delta_thermal_intensity_by_angle_at_base / tau_at_base
        )
    )

    reversed_layer_indices = jnp.arange(number_of_layers - 1, -1, -1)

    terms_by_reversed_layer = (
        tau[:, reversed_layer_indices].T,
        lamda[:, reversed_layer_indices].T,
        em1_terms[:, reversed_layer_indices].T,
        em2_terms[:, :, reversed_layer_indices].transpose(2, 0, 1),
        em3_terms[:, :, reversed_layer_indices].transpose(2, 0, 1),
        gg_terms[:, reversed_layer_indices].T,
        hh_terms[:, reversed_layer_indices].T,
        alpha1[:, :, reversed_layer_indices].transpose(2, 0, 1),
        alpha2[:, reversed_layer_indices].T,
    )

    stream_cosine_angles_by_layer: Float[Array, "cosine_angle 1"] = (
        stream_cosine_angles[:, None]
    )

    def calculate_fpt_terms_above(
        fpt_term: Float[Array, "cosine_angle wavelength"], terms_of_layer: tuple
    ):
        (
            tau_of_layer,
            lamda_of_layer,
            em1_of_layer,
            em2_of_layer,
            em3_of_layer,
            gg_of_layer,
            hh_of_layer,
            alpha1_of_layer,
            alpha2_of_layer,
        ) = terms_of_layer

        tau_of_layer, lamda_of_layer, em1_of_layer = (
            tau_of_layer[None, :],
            lamda_of_layer[None, :],
            em1_of_layer[None, :],
        )
        gg_of_layer, hh_of_layer, alpha2_of_layer = (
            gg_of_layer[None, :],
            hh_of_layer[None, :],
            alpha2_of_layer[None, :],
        )

        term_1 = fpt_term * em2_of_layer
        denominator_2 = lamda_of_layer * stream_cosine_angles_by_layer - 1.0
        denominator_2 = jnp.where(
            jnp.abs(denominator_2) < 1e-10,
            jnp.sign(denominator_2) * 1e-10,
            denominator_2,
        )
        term_2 = gg_of_layer / denominator_2 * (em2_of_layer - em1_of_layer)
        denominator_3 = lamda_of_layer * stream_cosine_angles_by_layer + 1.0
        denominator_3 = jnp.where(
            jnp.abs(denominator_3) < 1e-10,
            jnp.sign(denominator_3) * 1e-10,
            denominator_3,
        )
        term_3 = hh_of_layer / denominator_3 * (1.0 - em3_of_layer)
        term_4 = alpha1_of_layer * (1.0 - em2_of_layer) + alpha2_of_layer * (
            stream_cosine_angles_by_layer
            - em2_of_layer * (tau_of_layer + stream_cosine_angles_by_layer)
        )

        fpt_term_above = term_1 + term_2 + term_3 + term_4

        return fpt_term_above, fpt_term_above

    fpt_at_top, _ = jax.lax.scan(
        calculate_fpt_terms_above, fpt_base, terms_by_reversed_layer
    )
    total_flux: Float[Array, " wavelength"] = jnp.sum(
        stream_weights[:, None] * fpt_at_top, axis=0
    )

    return total_flux
