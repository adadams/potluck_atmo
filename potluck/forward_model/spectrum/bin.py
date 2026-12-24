from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Final

import numpy as np
import xarray as xr
from jaxtyping import Bool, Float
from scipy.special import erf
from spectres import spectres

from potluck.common.basic_types import DataArrayWithDimensions, DatasetWithDimensions
from potluck.common.xarray_functional_wrappers import convert_units
from potluck.forward_model.spectrum.bin_jax import (
    make_bins,
    make_line_spread_resampling_matrix,
    make_resampling_matrix,
)
from potluck.forward_model.spectrum.convolve import (
    FWHM_PER_STANDARD_DEVIATION,
    convert_resolving_power_to_FWHM_in_model_pixels,
    convolve_to_constant_R,
    convolve_with_constant_FWHM_FFT,
)
from potluck.forward_model.spectrum.wavelength import (
    build_wavelength_array,
    calculate_mean_resolution,
)

resample_by_spectres: Callable[
    [xr.DataArray, xr.DataArray, xr.DataArray], xr.DataArray
] = partial(
    xr.apply_ufunc,
    spectres,
    input_core_dims=[["wavelength"], ["wavelength"], ["wavelength"]],
    output_core_dims=[["wavelength"]],
    exclude_dims={"wavelength"},
    keep_attrs=True,
)


def convolve_and_bin_with_constant_FWHM(
    new_wavelengths: Float[np.ndarray, " data_point"],
    model_wavelengths: Float[np.ndarray, " wavelength"],
    model_spectral_quantity: Float[np.ndarray, "*batch wavelength"] | xr.DataArray,
    FWHM: float,
    model_errors: Float[np.ndarray, "*batch wavelength"] | None = None,
):
    convolved_spectrum: Float[np.ndarray, "*batch wavelength"] = (
        convolve_with_constant_FWHM_FFT(
            model_wavelengths, model_spectral_quantity, FWHM
        )
    )

    if model_errors is not None:
        convolved_model_errors: Float[np.ndarray, "*batch wavelength"] = (
            convolve_with_constant_FWHM_FFT(model_wavelengths, model_errors, FWHM)
        )
    else:
        convolved_model_errors = None

    return spectres(
        new_wavelengths, model_wavelengths, convolved_spectrum, convolved_model_errors
    )


def convolve_and_bin_with_constant_R(
    new_wavelengths: Float[np.ndarray, " data_point"],
    model_wavelengths: Float[np.ndarray, " wavelength"],
    model_spectral_quantity: Float[np.ndarray, "*batch wavelength"],
    resolving_power: float,
    model_errors: Float[np.ndarray, "*batch wavelength"] | None = None,
):
    convolved_spectrum: Float[np.ndarray, "*batch wavelength"] = convolve_to_constant_R(
        model_wavelengths, model_spectral_quantity, resolving_power
    )

    if model_errors is not None:
        convolved_model_errors: Float[np.ndarray, "*batch wavelength"] = (
            convolve_to_constant_R(model_wavelengths, model_errors, resolving_power)
        )
    else:
        convolved_model_errors = None

    return spectres(
        new_wavelengths, model_wavelengths, convolved_spectrum, convolved_model_errors
    )


convolve_and_resample_by_spectres = partial(
    xr.apply_ufunc,
    convolve_and_bin_with_constant_FWHM,
    input_core_dims=[["wavelength"], ["wavelength"], ["wavelength"], []],
    output_core_dims=[["wavelength"]],
    exclude_dims={"wavelength"},
    keep_attrs=True,
)

convolve_and_resample_with_errors = partial(
    xr.apply_ufunc,
    convolve_and_bin_with_constant_FWHM,
    input_core_dims=[
        ["wavelength"],
        ["wavelength"],
        ["wavelength"],
        [],
        ["wavelength"],
    ],
    output_core_dims=[["wavelength"], ["wavelength"]],
    exclude_dims={"wavelength"},
    keep_attrs=True,
)


# @Dimensionalize(
#    argument_dimensions=(
#        (WavelengthDimension,),
#        (WavelengthDimension,),
#        (WavelengthDimension,),
#    ),
#    result_dimensions=((WavelengthDimension,),),
# )
# TODO: write a separate wrapper for when dimensions change size.
def resample_spectral_quantity_to_new_wavelengths(
    new_wavelengths: DataArrayWithDimensions[" wavelength"],
    model_wavelengths: DataArrayWithDimensions[" wavelength"],
    model_spectral_quantity: xr.DataArray,
    FWHM: float | None = None,
    resolving_power: float | None = None,
) -> xr.DataArray:
    if FWHM is None and resolving_power is not None:
        FWHM = convert_resolving_power_to_FWHM_in_model_pixels(
            model_wavelengths.to_numpy(), resolving_power
        )

    # TODO: this fallback makes the kernel FWHM about one new (data) pixel, which is
    # the data's sampling, not its resolving power. Callers should pass the resolving
    # power instead.
    if FWHM is None:
        mean_model_resolution: float = calculate_mean_resolution(model_wavelengths)
        mean_new_resolution: float = calculate_mean_resolution(new_wavelengths)
        FWHM = mean_model_resolution / mean_new_resolution

    return convolve_and_resample_by_spectres(
        new_wavelengths, model_wavelengths, model_spectral_quantity, FWHM
    ).assign_coords(wavelength=new_wavelengths)


def resample_spectral_quantity_with_errors_to_new_wavelengths(
    new_wavelengths: DataArrayWithDimensions[" wavelength"],
    model_wavelengths: DataArrayWithDimensions[" wavelength"],
    model_spectral_quantity: DataArrayWithDimensions[" wavelength"],
    model_errors: DataArrayWithDimensions[" wavelength"],
    new_resolution: float | None = None,
) -> tuple[
    DataArrayWithDimensions[" wavelength"], DataArrayWithDimensions[" wavelength"]
]:
    resampled_spectral_quantity, resampled_errors = convolve_and_resample_with_errors(
        new_wavelengths,
        model_wavelengths,
        model_spectral_quantity,
        new_resolution,
        model_errors,
    )

    return resampled_spectral_quantity.assign_coords(
        wavelength=new_wavelengths
    ), resampled_errors.assign_coords(wavelength=new_wavelengths)


LINE_SPREAD_VARIABLE_NAMES: Final[tuple[str, ...]] = (
    "lower_bin_edge_wavelength",
    "upper_bin_edge_wavelength",
    "line_spread_resolving_power",
)


def check_for_line_spread_functions(data: DatasetWithDimensions[" wavelength"]) -> bool:
    has_line_spread_functions: bool = all(
        variable_name in data.data_vars for variable_name in LINE_SPREAD_VARIABLE_NAMES
    )

    return has_line_spread_functions


# TODO: docstring
def make_line_spread_resampling_matrix_for_data(
    model_wavelengths_in_cm: Float[np.ndarray, " wavelength"],
    data: DatasetWithDimensions[" wavelength"],
) -> Float[np.ndarray, "data_point wavelength"]:
    lower_bin_edges_in_cm: Float[np.ndarray, " data_point"] = convert_units(
        data.lower_bin_edge_wavelength, {"lower_bin_edge_wavelength": "cm"}
    ).values
    upper_bin_edges_in_cm: Float[np.ndarray, " data_point"] = convert_units(
        data.upper_bin_edge_wavelength, {"upper_bin_edge_wavelength": "cm"}
    ).values

    resampling_matrix: Float[np.ndarray, "data_point wavelength"] = (
        make_line_spread_resampling_matrix(
            model_wavelengths_in_cm,
            lower_bin_edges_in_cm,
            upper_bin_edges_in_cm,
            data.line_spread_resolving_power.values,
        )
    )

    return resampling_matrix


# TODO: docstring
def resample_spectral_quantity_with_line_spread_functions(
    model_spectral_quantity: DataArrayWithDimensions[" wavelength"],
    data: DatasetWithDimensions[" wavelength"],
) -> DataArrayWithDimensions[" wavelength"]:
    model_wavelengths_in_cm: Float[np.ndarray, " wavelength"] = convert_units(
        model_spectral_quantity.wavelength, {"wavelength": "cm"}
    ).values

    resampling_matrix: Float[np.ndarray, "data_point wavelength"] = (
        make_line_spread_resampling_matrix_for_data(model_wavelengths_in_cm, data)
    )

    resampled_spectral_quantity: DataArrayWithDimensions[" wavelength"] = xr.DataArray(
        data=resampling_matrix @ model_spectral_quantity.values,
        dims=("wavelength",),
        coords={
            "wavelength": data.wavelength,
            "spectral_group": data.spectral_group,
        },
        attrs=model_spectral_quantity.attrs,
    )

    return resampled_spectral_quantity


# The bin edges and resolving powers are kept with the data, so a model can be put
# through the same line-spread function and bins (make_line_spread_resampling_matrix).
@dataclass(frozen=True)
class BinnedSpectrumWithUncertainties:
    wavelengths: Float[np.ndarray, " data_point"]
    fluxes: Float[np.ndarray, " data_point"]
    uncertainties: Float[np.ndarray, " data_point"]
    lower_bin_edges: Float[np.ndarray, " data_point"]
    upper_bin_edges: Float[np.ndarray, " data_point"]
    resolving_powers: Float[np.ndarray, " data_point"]


def calculate_native_resolving_powers(
    native_wavelengths: Float[np.ndarray, " native_wavelength"],
    pixels_per_resolution_element: float,
) -> Float[np.ndarray, " native_wavelength"]:
    native_resolving_powers: Float[np.ndarray, " native_wavelength"] = (
        native_wavelengths
        / (np.gradient(native_wavelengths) * pixels_per_resolution_element)
    )

    return native_resolving_powers


def calculate_kernel_standard_deviations_to_target_resolving_power(
    native_wavelengths: Float[np.ndarray, " native_wavelength"],
    native_resolving_powers: Float[np.ndarray, " native_wavelength"],
    target_resolving_power: float,
) -> Float[np.ndarray, " native_wavelength"]:
    if np.any(native_resolving_powers <= target_resolving_power):
        raise ValueError(
            "The native resolving power must be above the target resolving power "
            f"({target_resolving_power:g}) at every wavelength; its minimum is "
            f"{native_resolving_powers.min():.1f}."
        )

    kernel_FWHMs: Float[np.ndarray, " native_wavelength"] = (
        native_wavelengths
        * np.sqrt(1 / target_resolving_power**2 - 1 / native_resolving_powers**2)
    )

    kernel_standard_deviations: Float[np.ndarray, " native_wavelength"] = (
        kernel_FWHMs / FWHM_PER_STANDARD_DEVIATION
    )

    return kernel_standard_deviations


def build_pixel_integrated_gaussian_convolution_matrix(
    native_wavelengths: Float[np.ndarray, " native_wavelength"],
    kernel_standard_deviations: Float[np.ndarray, " native_wavelength"],
) -> Float[np.ndarray, "native_wavelength native_wavelength"]:
    native_bin_edges, _ = make_bins(native_wavelengths)

    standardized_bin_edges: Float[
        np.ndarray, "native_wavelength native_wavelength+1"
    ] = (native_bin_edges[None, :] - native_wavelengths[:, None]) / (
        np.sqrt(2) * kernel_standard_deviations[:, None]
    )

    unnormalized_convolution_matrix: Float[
        np.ndarray, "native_wavelength native_wavelength"
    ] = (erf(standardized_bin_edges[:, 1:]) - erf(standardized_bin_edges[:, :-1])) / 2

    convolution_matrix: Float[np.ndarray, "native_wavelength native_wavelength"] = (
        unnormalized_convolution_matrix
        / np.sum(unnormalized_convolution_matrix, axis=1, keepdims=True)
    )

    return convolution_matrix


def bin_spectrum_with_uncertainties_to_resolving_power(
    native_wavelengths: Float[np.ndarray, " native_wavelength"],
    native_fluxes: Float[np.ndarray, " native_wavelength"],
    native_uncertainties: Float[np.ndarray, " native_wavelength"],
    native_resolving_powers: Float[np.ndarray, " native_wavelength"],
    target_resolving_power: float,
    samples_per_resolution_element: float,
) -> BinnedSpectrumWithUncertainties:
    candidate_binned_wavelengths: Float[np.ndarray, " bin"] = build_wavelength_array(
        minimum_wavelength=native_wavelengths[0],
        maximum_wavelength=native_wavelengths[-1],
        effective_resolution=target_resolving_power * samples_per_resolution_element,
    ).values

    candidate_bin_edges, _ = make_bins(candidate_binned_wavelengths)

    bin_is_inside_data: Bool[np.ndarray, " bin"] = (
        candidate_bin_edges[:-1] >= native_wavelengths[0]
    ) & (candidate_bin_edges[1:] <= native_wavelengths[-1])

    binned_wavelengths: Float[np.ndarray, " data_point"] = candidate_binned_wavelengths[
        bin_is_inside_data
    ]

    binning_matrix: Float[np.ndarray, "data_point native_wavelength"] = (
        make_resampling_matrix(native_wavelengths, binned_wavelengths)
    )

    binned_fluxes: Float[np.ndarray, " data_point"] = binning_matrix @ native_fluxes

    binned_uncertainties: Float[np.ndarray, " data_point"] = np.sqrt(
        binning_matrix**2 @ native_uncertainties**2
    )

    binned_native_resolving_powers: Float[np.ndarray, " data_point"] = (
        binning_matrix @ native_resolving_powers
    )

    binned_bin_edges, _ = make_bins(binned_wavelengths)

    binned_spectrum: BinnedSpectrumWithUncertainties = BinnedSpectrumWithUncertainties(
        wavelengths=binned_wavelengths,
        fluxes=binned_fluxes,
        uncertainties=binned_uncertainties,
        lower_bin_edges=binned_bin_edges[:-1],
        upper_bin_edges=binned_bin_edges[1:],
        resolving_powers=binned_native_resolving_powers,
    )

    return binned_spectrum


def convolve_and_bin_spectrum_with_uncertainties_to_resolving_power(
    native_wavelengths: Float[np.ndarray, " native_wavelength"],
    native_fluxes: Float[np.ndarray, " native_wavelength"],
    native_uncertainties: Float[np.ndarray, " native_wavelength"],
    pixels_per_resolution_element: float,
    target_resolving_power: float,
    samples_per_resolution_element: float,
    number_of_kernel_standard_deviations_inside_data: float = 3.0,
) -> BinnedSpectrumWithUncertainties:
    native_resolving_powers: Float[np.ndarray, " native_wavelength"] = (
        calculate_native_resolving_powers(
            native_wavelengths, pixels_per_resolution_element
        )
    )

    kernel_standard_deviations: Float[np.ndarray, " native_wavelength"] = (
        calculate_kernel_standard_deviations_to_target_resolving_power(
            native_wavelengths, native_resolving_powers, target_resolving_power
        )
    )

    candidate_binned_wavelengths: Float[np.ndarray, " bin"] = build_wavelength_array(
        minimum_wavelength=native_wavelengths[0],
        maximum_wavelength=native_wavelengths[-1],
        effective_resolution=target_resolving_power * samples_per_resolution_element,
    ).values

    candidate_bin_edges, _ = make_bins(candidate_binned_wavelengths)

    kernel_margins: Float[np.ndarray, " bin"] = (
        number_of_kernel_standard_deviations_inside_data
        * (
            np.interp(
                candidate_binned_wavelengths,
                native_wavelengths,
                kernel_standard_deviations,
            )
        )
    )

    bin_is_inside_data: Bool[np.ndarray, " bin"] = (
        candidate_bin_edges[:-1] - kernel_margins >= native_wavelengths[0]
    ) & (candidate_bin_edges[1:] + kernel_margins <= native_wavelengths[-1])

    binned_wavelengths: Float[np.ndarray, " data_point"] = candidate_binned_wavelengths[
        bin_is_inside_data
    ]

    convolution_matrix: Float[np.ndarray, "native_wavelength native_wavelength"] = (
        build_pixel_integrated_gaussian_convolution_matrix(
            native_wavelengths, kernel_standard_deviations
        )
    )

    binning_matrix: Float[np.ndarray, "data_point native_wavelength"] = (
        make_resampling_matrix(native_wavelengths, binned_wavelengths)
    )

    convolution_and_binning_matrix: Float[
        np.ndarray, "data_point native_wavelength"
    ] = binning_matrix @ convolution_matrix

    binned_fluxes: Float[np.ndarray, " data_point"] = (
        convolution_and_binning_matrix @ native_fluxes
    )

    binned_uncertainties: Float[np.ndarray, " data_point"] = np.sqrt(
        convolution_and_binning_matrix**2 @ native_uncertainties**2
    )

    binned_bin_edges, _ = make_bins(binned_wavelengths)

    binned_spectrum: BinnedSpectrumWithUncertainties = BinnedSpectrumWithUncertainties(
        wavelengths=binned_wavelengths,
        fluxes=binned_fluxes,
        uncertainties=binned_uncertainties,
        lower_bin_edges=binned_bin_edges[:-1],
        upper_bin_edges=binned_bin_edges[1:],
        resolving_powers=np.full_like(binned_wavelengths, target_resolving_power),
    )

    return binned_spectrum
