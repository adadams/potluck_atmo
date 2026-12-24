from typing import Final

import numpy as np
from jax import Array
from jax import numpy as jnp
from jaxtyping import Complex, Float

FWHM_PER_STANDARD_DEVIATION: Final[float] = 2 * np.sqrt(2 * np.log(2))


# TODO: docstring (no description yet).
def calculate_model_resolving_power(
    model_wavelengths: Float[np.ndarray, " wavelength"],
) -> float:
    log_wavelength_spacings: Float[np.ndarray, " wavelength-1"] = np.diff(
        np.log(model_wavelengths)
    )

    model_resolving_power: float = 1 / np.median(log_wavelength_spacings)

    return model_resolving_power


# TODO: docstring (no description yet).
def convert_resolving_power_to_FWHM_in_model_pixels(
    model_wavelengths: Float[np.ndarray, " wavelength"], resolving_power: float
) -> float:
    FWHM_in_model_pixels: float = (
        calculate_model_resolving_power(model_wavelengths) / resolving_power
    )

    return FWHM_in_model_pixels


def make_convolution_kernel(
    model_wavelengths: Float[np.ndarray, " wavelength"], FWHM: float
) -> Complex[Array, " wavelength"]:
    """The FFT of a normalized Gaussian with a constant FWHM in model pixels."""
    number_of_model_wavelengths: int = len(model_wavelengths)
    sigma_in_pixels: float = FWHM / FWHM_PER_STANDARD_DEVIATION

    pixel_distances: Float[np.ndarray, " wavelength"] = (
        np.fft.fftfreq(number_of_model_wavelengths, d=1.0) * number_of_model_wavelengths
    )

    unnormalized_kernel: Float[np.ndarray, " wavelength"] = np.exp(
        -(pixel_distances**2) / (2 * sigma_in_pixels**2)
    )

    kernel: Float[np.ndarray, " wavelength"] = unnormalized_kernel / np.sum(
        unnormalized_kernel
    )

    kernel_fft: Complex[Array, " wavelength"] = jnp.array(np.fft.fft(kernel))

    return kernel_fft


def convolve_with_constant_FWHM_FFT(
    model_spectral_quantity: Float[Array, " wavelength"],
    kernel_fft: Complex[Array, " wavelength"],
) -> Float[Array, " wavelength"]:
    """Circular FFT convolution."""
    convolved_spectrum: Float[Array, " wavelength"] = jnp.real(
        jnp.fft.ifft(jnp.fft.fft(model_spectral_quantity) * kernel_fft)
    )

    return convolved_spectrum
