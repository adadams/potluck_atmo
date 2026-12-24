from typing import Final

import numpy as np
import xarray as xr
from jaxtyping import Bool, Complex, Float, Int

FWHM_PER_STANDARD_DEVIATION: Final[float] = 2 * np.sqrt(2 * np.log(2))


def calculate_model_resolving_power(
    model_wavelengths: Float[np.ndarray, " wavelength"],
) -> float:
    log_wavelength_spacings: Float[np.ndarray, " wavelength-1"] = np.diff(
        np.log(model_wavelengths)
    )

    model_resolving_power: float = 1 / np.median(log_wavelength_spacings)

    return model_resolving_power


def convert_resolving_power_to_FWHM_in_model_pixels(
    model_wavelengths: Float[np.ndarray, " wavelength"], resolving_power: float
) -> float:
    FWHM_in_model_pixels: float = (
        calculate_model_resolving_power(model_wavelengths) / resolving_power
    )

    return FWHM_in_model_pixels


def convolve_with_constant_FWHM_FFT(
    model_wavelengths: Float[np.ndarray, " wavelength"],
    model_spectral_quantity: Float[np.ndarray, "*batch wavelength"] | xr.DataArray,
    width_scale: float,
) -> Float[np.ndarray, "*batch wavelength"]:
    number_of_wavelengths: int = len(model_wavelengths)
    sigma_in_pixel_space: float = width_scale / FWHM_PER_STANDARD_DEVIATION

    DFT_frequencies: Float[np.ndarray, " wavelength"] = (
        np.fft.fftfreq(number_of_wavelengths, d=1.0) * number_of_wavelengths
    )

    unnormalized_kernel: Float[np.ndarray, " wavelength"] = np.exp(
        -(DFT_frequencies**2) / (2 * sigma_in_pixel_space**2)
    )
    kernel: Float[np.ndarray, " wavelength"] = unnormalized_kernel / np.sum(
        unnormalized_kernel
    )

    convolved_spectrum: Complex[np.ndarray, "*batch wavelength"] = np.fft.ifft(
        np.fft.fft(model_spectral_quantity) * np.fft.fft(kernel)
    )

    return np.real(convolved_spectrum)


def convolve_to_constant_R(
    model_wavelengths: Float[np.ndarray, " wavelength"],
    model_spectral_quantity: Float[np.ndarray, "*batch wavelength"],
    resolving_power: float,
) -> Float[np.ndarray, "*batch wavelength"]:
    FWHM_in_model_pixels: float = convert_resolving_power_to_FWHM_in_model_pixels(
        model_wavelengths, resolving_power
    )

    convolved_spectrum: Float[np.ndarray, "*batch wavelength"] = (
        convolve_with_constant_FWHM_FFT(
            model_wavelengths, model_spectral_quantity, FWHM_in_model_pixels
        )
    )

    return convolved_spectrum


def calculate_minimum_kernel_margin_in_standard_deviations(
    model_wavelengths: Float[np.ndarray, " wavelength"],
    data_wavelengths: Float[np.ndarray, " data_point"],
    resolving_power: float,
) -> float:
    log_model_wavelengths: Float[np.ndarray, " wavelength"] = np.log(model_wavelengths)
    log_wavelength_spacings: Float[np.ndarray, " wavelength-1"] = np.diff(
        log_model_wavelengths
    )

    is_finest_spacing: Bool[np.ndarray, " wavelength-1"] = np.isclose(
        log_wavelength_spacings, np.median(log_wavelength_spacings), rtol=1e-3
    )

    segment_boundary_indices: Int[np.ndarray, " segment_boundary"] = np.flatnonzero(
        np.diff(np.concatenate(([0], is_finest_spacing.astype(int), [0])))
    )
    segment_start_log_wavelengths: Float[np.ndarray, " segment"] = (
        log_model_wavelengths[segment_boundary_indices[::2]]
    )
    segment_end_log_wavelengths: Float[np.ndarray, " segment"] = log_model_wavelengths[
        segment_boundary_indices[1::2]
    ]

    log_data_wavelengths: Float[np.ndarray, " data_point"] = np.log(data_wavelengths)

    margins_by_segment: Float[np.ndarray, "data_point segment"] = np.minimum(
        log_data_wavelengths[:, None] - segment_start_log_wavelengths[None, :],
        segment_end_log_wavelengths[None, :] - log_data_wavelengths[:, None],
    )
    margins_by_data_wavelength: Float[np.ndarray, " data_point"] = np.clip(
        np.max(margins_by_segment, axis=1), 0.0, None
    )

    kernel_standard_deviation_in_log_wavelength: float = (
        1 / resolving_power / FWHM_PER_STANDARD_DEVIATION
    )

    minimum_kernel_margin_in_standard_deviations: float = (
        np.min(margins_by_data_wavelength) / kernel_standard_deviation_in_log_wavelength
    )

    return minimum_kernel_margin_in_standard_deviations
